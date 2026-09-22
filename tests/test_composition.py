import copy
from pathlib import Path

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
    for name, value in (("models", models), ("agents", agents), ("benchmarks", benchmarks)):
        (registry / f"{name}.yaml").write_text(yaml.safe_dump(value), encoding="utf-8")
    config.pop("variants")
    config.pop("benchmarks")
    config.update(registry={k: f"shared/{k}.yaml" for k in ("models", "agents", "benchmarks")},
                  matrix={"models": ["m1", "m2"], "agents": ["a1", "a2"], "benchmarks": ["b1", "b2"]},
                  compare_agents="a1", generation={"temperature": 0.25})
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, config


def test_matrix_expansion_paths_and_independence(tmp_path, make_manifest):
    path, config = composed(tmp_path, make_manifest)
    manifest = load_manifest(path)
    assert [v.id for v in manifest.variants] == ["a1--m1", "a2--m1", "a1--m2", "a2--m2"]
    assert len(manifest.comparisons) == 2
    assert manifest.benchmarks[0].params["path"] == str(tmp_path / "tasks.jsonl")
    manifest.variants[0].generation["temperature"] = 1
    assert manifest.variants[1].generation["temperature"] == .25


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
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_manifest(path)
