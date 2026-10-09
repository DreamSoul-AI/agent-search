from tests.conftest import write_experiment
import copy

import pytest
import yaml

from agentexp.config import ConfigurationError, load_manifest


def composed(tmp_path, make_manifest):
    path, config = make_manifest(repetitions=1)
    registry = tmp_path / "shared"
    registry.mkdir()
    models = {"profiles": {name: {"model": {"type": "openai_compatible", "model_name": name,
                                          "base_url": "http://localhost:8080/v1"}}
                            for name in ("m1", "m2")}}
    agents = {name: {"factory": "agentexp.agents.react:create_agent"} for name in ("a1", "a2")}
    benchmarks = {name: {"factory": "agentexp.benchmarks:json_task", "params": {"path": "../tasks.jsonl"},
                          "score": {"scorer": "exact", "metric": "mean"}} for name in ("b1", "b2")}
    for name, value in (("models", models), ("agents", agents), ("benchmarks", {"custom": benchmarks})):
        (registry / f"{name}.yaml").write_text(yaml.safe_dump(value), encoding="utf-8")
    config.update(registry={k: f"shared/{k}.yaml" for k in ("models", "agents", "benchmarks")},
                  matrix={"models": ["m1", "m2"], "agents": ["a1", "a2"], "benchmarks": ["b1", "b2"]},
                  compare_agents="a1", generation={"temperature": 0.25})
    write_experiment(path, config)
    return path, config


def test_matrix_expansion_paths_and_independence(tmp_path, make_manifest):
    path, config = composed(tmp_path, make_manifest)
    manifest = load_manifest(path)
    assert [v.id for v in manifest.variants] == ["a1--m1", "a2--m1", "a1--m2", "a2--m2"]
    assert len(manifest.comparisons) == 2
    assert manifest.benchmarks[0].params["path"] == str(tmp_path / "tasks.jsonl")
    manifest.variants[0].generation["temperature"] = 1
    assert manifest.variants[1].generation["temperature"] == .25


def test_agent_tool_override_does_not_mutate_shared_registry(tmp_path, make_manifest):
    path, config = composed(tmp_path, make_manifest)
    config.pop('compare_agents')  # Different tool sets are intentionally not controlled comparisons.
    agents_path = tmp_path / 'shared/agents.yaml'
    agents = yaml.safe_load(agents_path.read_text())
    agents['a1']['tools'] = {'factory':'agentexp.agents.lifelong_react:tools','params':{'source_path':'../../../python'}}
    agents_path.write_text(yaml.safe_dump(agents),encoding='utf-8')
    original = agents_path.read_bytes()
    config['agent_overrides'] = {'a1':{'tools':{'params':{'analyze_image':True}}}}
    write_experiment(path, config)
    manifest = load_manifest(path)
    assert manifest.variants[0].tools.params['analyze_image'] is True
    assert manifest.variants[0].tools.params['source_path'] == str((tmp_path / 'shared/../../../python').resolve())
    assert 'analyze_image' not in manifest.variants[1].tools.params
    assert agents_path.read_bytes() == original


def test_override_paths_keep_their_origin_and_input_is_unchanged(tmp_path, make_manifest):
    from agentexp.config import manifest_from_mapping
    path, config = composed(tmp_path, make_manifest)
    config.pop("compare_agents")
    config["agent_overrides"] = {"a1": {"params": {"source_path": "./override-agent"},
                                       "tools": {"params": {"data_path": "./override-tools"}}}}
    config["benchmark_overrides"] = {"b1": {"params": {"path": "./override-tasks.jsonl"}}}
    original = copy.deepcopy(config)
    manifest = manifest_from_mapping(config, path.parent)
    assert config == original
    assert manifest.variants[0].agent_params["source_path"] == str(tmp_path / "override-agent")
    assert manifest.variants[0].tools.params["data_path"] == str(tmp_path / "override-tools")
    assert manifest.benchmarks[0].params["path"] == str(tmp_path / "override-tasks.jsonl")
    assert manifest.benchmarks[1].params["path"] == str(tmp_path / "tasks.jsonl")
    manifest.variants[0].agent_params["source_path"] = "changed"
    assert manifest.variants[2].agent_params["source_path"] == str(tmp_path / "override-agent")


@pytest.mark.parametrize("change", [
    {"matrix": {"models": ["missing"], "agents": ["a1", "a2"], "benchmarks": ["b1"]}},
    {"matrix": {"models": ["m1", "m1"], "agents": ["a1", "a2"], "benchmarks": ["b1"]}},
    {"benchmark_overrides": {"missing": {"limit": 1}}},
    {"benchmark_overrides": {"b1": {"score": {"metric": "anything"}}}},
    {"variants": []},
])
def test_bad_matrix_fails_before_running(tmp_path, make_manifest, change):
    path, config = composed(tmp_path, make_manifest)
    config.update(copy.deepcopy(change))
    write_experiment(path, config)
    with pytest.raises(ConfigurationError):
        load_manifest(path)


def test_default_catalogs_and_model_alias(tmp_path, make_manifest, monkeypatch):
    path, config = composed(tmp_path, make_manifest)
    monkeypatch.setattr("agentexp.config.default_registry_directory", lambda: tmp_path / "shared")
    model_path = tmp_path / "shared/models.yaml"
    models = yaml.safe_load(model_path.read_text())
    models["aliases"] = {"local": "m1"}
    model_path.write_text(yaml.safe_dump(models), encoding="utf-8")
    config.pop("registry")
    config["matrix"]["models"] = ["local"]
    write_experiment(path, config)
    assert [v.id for v in load_manifest(path).variants] == ["a1--m1", "a2--m1"]
    config["matrix"]["models"] = ["m"]
    write_experiment(path, config)
    with pytest.raises(ConfigurationError, match="2 matches"):
        load_manifest(path)


def test_upstream_matrix_without_local_registration(tmp_path, make_manifest):
    pytest.importorskip("inspect_evals")
    path, config = composed(tmp_path, make_manifest)
    config.pop("compare_agents")
    config["matrix"]["benchmarks"] = ["ifeval"]
    config["benchmark_overrides"] = {"ifeval": {"limit": 2,
        "primary": {"scorer": "instruction_following", "metric": "if_metric", "path": ["final_acc"]}}}
    write_experiment(path, config)
    benchmark = load_manifest(path).benchmarks[0]
    assert benchmark.limit == 2 and benchmark.score.path == ["final_acc"]
    assert "/" not in benchmark.name and benchmark.params["source"] == "ifeval"


def test_cli_names_share_runner_and_keep_original_request(tmp_path, make_manifest, monkeypatch):
    pytest.importorskip("inspect_evals")
    from inspect_ai import Task
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.scorer import exact
    from inspect_ai.solver import generate
    from agentexp.cli import main
    from agentexp.storage import read_json
    composed(tmp_path, make_manifest)
    monkeypatch.setattr("agentexp.config.default_registry_directory", lambda: tmp_path / "shared")
    (tmp_path / "shared/agents.yaml").write_text("fixture:\n  factory: tests.plugins:create_agent\n", encoding="utf-8")
    monkeypatch.setattr("agentexp.benchmarks.inspect.load_task", lambda *a:
        Task(dataset=MemoryDataset([Sample(id="one", input="answer", target="42")]), solver=generate(), scorer=exact()))
    output = tmp_path / "named-results"
    assert main(["run", "--agents", "fixture", "--models", "m1", "--benchmarks", "gsm8k",
                 "--limit", "1", "--repetitions", "1", "--output-root", str(output), "--quiet"]) == 0
    run = next(output.iterdir())
    assert read_json(run / "run.json")["exit_code"] == 0
    assert read_json(run / "request.original.json")["request"]["matrix"]["benchmarks"] == ["gsm8k"]
    assert read_json(run / "manifest.lock.json")["manifest"]["variants"][0]["id"] == "fixture--m1"


def test_rejected_request_does_not_persist_inline_credentials(make_manifest):
    from agentexp.runner import run_request
    path, request = make_manifest(repetitions=1)
    secret = "inline-credential-must-not-be-persisted"
    request["agent_overrides"] = {"v0": {"params": {"api_key": secret}}}
    write_experiment(path, request)
    request = yaml.safe_load(path.read_text(encoding="utf-8"))
    with pytest.raises(ConfigurationError, match="Inline credentials"):
        run_request(request, base=path.parent)
    run = next((path.parent / "results").iterdir())
    assert (run / "preparation_error.json").is_file()
    assert not list(run.rglob("*.eval"))
    assert all(secret not in file.read_text(encoding="utf-8") for file in run.rglob("*.json"))
