import json
import subprocess
import sys
from pathlib import Path

import pytest

from agentexp.api import Framework
from agentexp.config import ExperimentConfig, load_config
from agentexp.native import _import_result
from agentexp.storage import Store


TASK_SOURCE = '''from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate
from inspect_ai.scorer import match

@task
def first(count: int = 2):
    return Task(dataset=[Sample(id=str(i), input="Reply with 4", target="4") for i in range(count)],
                solver=generate(), scorer=match())

@task
def second():
    return Task(dataset=[Sample(id="another", input="Reply with yes", target="yes")],
                solver=generate(), scorer=match())
'''


def configuration(tmp_path, task="first", **changes):
    source = tmp_path / "upstream_tasks.py"
    source.write_text(TASK_SOURCE, encoding="utf-8")
    config = {"name": "native-integration", "benchmark": {"backend": "inspect", "plugin": f"{source}@{task}"},
              "variants": [{"id": "native", "agent": {"plugin": "native"}}],
              "shared": {"model": {"id": "mockllm/model"}}, "execution": {"repetitions": 2, "concurrency": 1}}
    config.update(changes)
    return ExperimentConfig.model_validate(config)


def test_native_whole_task_import_resume_and_change_benchmark(tmp_path):
    framework = Framework(tmp_path / "ledger")
    config = configuration(tmp_path)
    checked = framework.validate(config)
    assert not checked["errors"], checked
    assert checked["task_count"] is None  # no model/data execution hidden in preflight
    result = framework.run(config)
    assert result["status"] == "completed", framework.status(result["id"])
    trials = framework.store.list("trial", result["id"])
    assert len(trials) == 4
    assert {t["repetition"] for t in trials} == {0, 1}
    report = framework.report(result["id"])
    native = report["variants"]["native"]
    assert native["official_aggregate"]["status"] == "available"
    assert report["native_results"]["native"]["artifacts"]
    assert any(a.get("sha256") and a["artifact_status"] == "available" for a in report["native_artifact_index"])
    assert native["metrics"]["token_usage"]["value"] > 0
    assert native["metrics"]["human_intervention"]["value"] is None
    assert native["performance"]["unassisted"]["scored_trials"] == 0
    assert native["performance"]["assistance_unknown"]["scored_trials"] == 4
    assert native["assisted_started_trial_rate"] is None
    before = framework.store.list("native_run", result["id"])
    finished_at = result["finished_at"]
    framework.resume(result["id"])
    assert framework.store.list("native_run", result["id"]) == before
    assert framework.store.get("experiment", result["id"])["finished_at"] == finished_at
    assert len(framework.store.list("trial", result["id"])) == 4
    # A different upstream task only changes configuration, not a plugin registry.
    second = framework.run(configuration(tmp_path, task="second"))
    assert second["status"] == "completed"
    assert len(framework.store.list("trial", second["id"])) == 2


def test_native_source_drift_is_rejected_before_execution(tmp_path):
    framework = Framework(tmp_path / "ledger")
    experiment = framework.plan(configuration(tmp_path))
    source = tmp_path / "upstream_tasks.py"
    source.write_text(TASK_SOURCE + "\n# source changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="implementation changed"):
        framework.resume(experiment["id"])
    assert framework.store.list("trial", experiment["id"]) == []


def test_lost_native_worker_is_not_replayed(tmp_path):
    framework = Framework(tmp_path / "ledger")
    experiment = framework.plan(configuration(tmp_path))
    run = framework.store.list("native_run", experiment["id"])[0]
    directory = tmp_path / "lost"
    directory.mkdir()
    framework.store.update("native_run", run["id"], status="running", directory=str(directory))
    result = framework.resume(experiment["id"])
    assert result["status"] == "needs_attention"
    assert framework.store.list("native_run", experiment["id"])[0]["status"] == "unknown"
    assert not (directory / "request.json").exists()


def test_native_import_preserves_structured_scores_and_is_idempotent(tmp_path):
    store = Store(tmp_path)
    experiment = {"id": "exp_test", "tasks": [], "native_results": {}, "capabilities": {}, "limitations": []}
    run = {"id": "native_test", "variant_id": "candidate"}
    store.put("experiment", experiment["id"], experiment)
    store.put("native_run", run["id"], run)
    raw = {"scorers": [{"name": "behavior", "metrics": {"pass_fraction": 0.5, "resolved": 0}}]}
    result = {"status": "completed", "official": raw, "samples": [
        {"task_id": "a", "repetition": 0, "status": "completed", "score": {"value": None, "details": raw},
         "events": [{"kind": "native_trace", "data": {"message": "kept"}}]}]}
    _import_result(store, experiment, run, result)
    _import_result(store, store.get("experiment", experiment["id"]), run, result)
    trial = store.list("trial", experiment["id"])[0]
    attempt = store.list("attempt", trial["id"])[0]
    assert len(store.events(attempt["id"])) == 1
    assert attempt["score"] == {"value": None, "details": raw}
    assert store.get("experiment", experiment["id"])["native_results"]["candidate"]["official"] == raw


def test_native_constraints_fail_before_loading_dependencies(tmp_path):
    framework = Framework(tmp_path / "ledger")
    checked = framework.validate(configuration(tmp_path, shared={"state_policy": "inherit_per_sequence"},
                            requirements={"hard_limits": ["timeout"]}))
    assert any("isolated_per_trial" in e for e in checked["errors"])
    assert any("hard_limits" in e for e in checked["errors"])
    config = configuration(tmp_path)
    config.benchmark.split = "test"
    assert any("benchmark.split" in e for e in framework.validate(config)["errors"])


def test_cli_list_does_not_create_a_database(tmp_path):
    result = subprocess.run([sys.executable, "-m", "agentexp", "--root", str(tmp_path / "unused"), "list", "agents"],
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert "react" in json.loads(result.stdout)
    assert not (tmp_path / "unused").exists()


def test_native_yaml_resolves_task_and_interpreter_relative_to_config(tmp_path):
    path = tmp_path / "experiment.yaml"
    path.write_text("name: path-test\nbenchmark:\n  backend: inspect\n  plugin: tasks.py@first\n  python: env/python\nvariants:\n  - id: custom\n    agent: {plugin: inspect, parameters: {solver: solver.py@custom}}\n", encoding="utf-8")
    config = load_config(path)
    assert config.benchmark.plugin == f"{tmp_path / 'tasks.py'}@first"
    assert config.benchmark.python == str((tmp_path / "env/python").resolve())
    assert config.variants[0].agent.parameters["solver"] == f"{tmp_path / 'solver.py'}@custom"


def test_native_task_manifest_is_independent_of_sample_arrival_order(tmp_path):
    store = Store(tmp_path)
    manifests = []
    samples = [{"task_id": name, "input": name, "status": "completed"} for name in ("a", "b")]
    for index, ordered in enumerate((samples, samples[::-1])):
        experiment = {"id": f"exp_{index}", "tasks": []}
        run = {"id": f"native_{index}", "variant_id": "candidate"}
        store.put("experiment", experiment["id"], experiment)
        store.put("native_run", run["id"], run)
        _import_result(store, experiment, run, {"status": "completed", "samples": ordered})
        manifests.append(store.get("experiment", experiment["id"])["task_digest"])
    assert manifests[0] == manifests[1]


def test_native_batch_conflict_leaves_no_partly_accepted_result(tmp_path):
    store = Store(tmp_path)
    experiment = {"id": "exp_batch", "tasks": [{"id": "existing", "snapshot": {"input": "original"}}]}
    run = {"id": "native_batch", "variant_id": "candidate", "status": "running"}
    store.put("experiment", experiment["id"], experiment)
    store.put("native_run", run["id"], run)
    result = {"status": "completed", "samples": [
        {"task_id": "new", "input": "new task", "status": "completed", "events": [{"kind": "native_trace"}]},
        {"task_id": "existing", "input": "changed task", "status": "completed"},
    ]}
    with pytest.raises(ValueError, match="changed between variants"):
        _import_result(store, experiment, run, result)
    assert store.list("trial", experiment["id"]) == []
    assert store.get("experiment", experiment["id"]) == experiment
    assert store.get("native_run", run["id"])["status"] == "running"


def test_unknown_assistance_is_separate_and_unknown_task_identity_is_not_paired():
    from agentexp.reporting import _paired
    row = {"task_id": "q1", "sequence": "default", "repetition": 0,
           "assisted": False, "assistance_status": "unavailable", "measurement_valid": True,
           "metrics": {"benchmark_score": {"value": 1}}}
    assert _paired([row], [row], False, False)["paired_units"] == 0
    assert _paired([row], [row], False, None)["paired_units"] == 1
    row["task_identity_available"] = False
    assert _paired([row], [row], False, None)["paired_units"] == 0


def test_native_report_does_not_invent_full_coverage_for_partial_logs(tmp_path):
    framework = Framework(tmp_path / "ledger")
    experiment = framework.plan(configuration(tmp_path))
    run = framework.store.list("native_run", experiment["id"])[0]
    result = {"status": "error", "error": "upstream interrupted", "planned_samples": None, "official": None,
              "samples": [{"task_id": "first:1", "status": "completed", "score": {"value": 1},
                           "input": "original", "native": {"log": "one-run.eval"}}]}
    _import_result(framework.store, experiment, run, result)
    report = framework.report(experiment["id"])
    assert report["counts"]["planned"] is None
    assert report["counts"]["score_coverage"] is None
    assert report["counts"]["observed"] == 1
    assert "upstream interrupted" in Path(report["paths"]["markdown"]).read_text(encoding="utf-8")
    # Changing only log identity is not a different task; changing input is.
    repeat = dict(result, samples=[dict(result["samples"][0], native={"log": "another-run.eval"})])
    _import_result(framework.store, framework.store.get("experiment", experiment["id"]), run, repeat)
    changed = dict(result, samples=[dict(result["samples"][0], input="different question")])
    with pytest.raises(ValueError, match="changed between variants"):
        _import_result(framework.store, framework.store.get("experiment", experiment["id"]), run, changed)


def test_evalscope_full_framework_runs_multiple_upstream_benchmarks(tmp_path):
    executable = Path(__file__).resolve().parents[1] / ".venv-evalscope-py312/Scripts/python.exe"
    if not executable.exists():
        pytest.skip("isolated EvalScope Python environment not installed")
    framework = Framework(tmp_path / "ledger")
    sources = {
        "general_mcq": {"question": "One plus one?", "A": "2", "B": "3", "answer": "A"},
        "general_qa": {"question": "Repeat the default fixture sentence.", "answer": "Default output from mockllm/model"},
    }
    for name, row in sources.items():
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        parameters = {"local_path": str(path)}
        if name == "general_qa":
            parameters["metric_list"] = ["Rouge"]
        config = {"name": name, "benchmark": {"backend": "evalscope", "plugin": name,
                      "python": str(executable), "parameters": parameters},
                  "variants": [{"id": "native", "agent": {"plugin": "native"}}],
                  "shared": {"model": {"id": "mockllm/model"}}, "execution": {"repetitions": 2}}
        result = framework.run(config)
        assert result["status"] == "completed", framework.status(result["id"])
        report = framework.report(result["id"])
        assert report["counts"]["planned"] == 2
        assert report["counts"]["observed"] == 2
        assert report["variants"]["native"]["official_aggregate"]["status"] == "available"
        assert report["variants"]["native"]["metrics"]["runtime"]["value"] is None
        assert report["variants"]["native"]["metrics"]["human_intervention"]["value"] is None
