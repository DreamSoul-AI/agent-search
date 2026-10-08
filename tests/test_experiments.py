from tests.conftest import write_experiment, edit_registry
import subprocess
import sys
import time

import pytest

from agentexp.config import load_manifest
from agentexp.metrics import pass_estimates
from agentexp.reporter import build_report, generate_report
from agentexp.runner import prepare, resume_experiment, run_experiment
from agentexp.storage import manifest_lock, read_json


@pytest.mark.skipif(sys.platform != "win32", reason="Windows sharing violations")
@pytest.mark.parametrize("persistent", [False, True])
def test_atomic_manifest_survives_windows_readers(tmp_path, monkeypatch, persistent):
    from agentexp import storage
    path = tmp_path / "run.json"
    storage.atomic_json(path, {"old": True})
    replace = storage.os.replace
    attempts = []
    def locked(source, target):
        attempts.append(target)
        if persistent or len(attempts) < 3:
            error = PermissionError("File temporarily held by reader")
            error.winerror = 32
            raise error
        replace(source, target)
    monkeypatch.setattr(storage.os, "replace", locked)
    monkeypatch.setattr(storage.time, "sleep", lambda _: None)
    if persistent:
        with pytest.raises(PermissionError):
            storage.atomic_json(path, {"new": True})
        assert read_json(path) == {"old": True}
        assert len(attempts) == 7
    else:
        storage.atomic_json(path, {"new": True})
        assert read_json(path) == {"new": True}
        assert len(attempts) == 3
    assert not list(tmp_path.glob("*.tmp"))


def test_real_inspect_tool_loop_and_report(make_manifest, endpoint):
    url, requests = endpoint
    path, config = make_manifest(agent="agentexp.agents.react:create_agent", variants=2, base_url=url, tools="agentexp.tools:arithmetic")
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    report = build_report([run])
    assert len(requests) == 16
    assert all(r["temperature"] == 0 for r in requests)
    for table in report["tables"]:
        assert table["metrics"]["primary"]["value"] == 1
        assert table["metrics"]["pass^2"]["value"] == 1
        assert table["metrics"]["tokens"]["value"] == 104
        assert table["metrics"]["tokens"]["by_role"]["Agent"] == 104
        assert table["metrics"]["api_fees"]["value"] is None
        assert any(e["event"] == "tool" for e in table["rows"][0]["events"])
    before = len(requests)
    first = generate_report([run])
    second = generate_report([run])
    assert first != second and len(requests) == before
    assert resume_experiment(run)[1] == 0
    assert len(requests) == before


def test_instance_state_isolated_and_artifacts_retained(make_manifest):
    path, config = make_manifest(params={"counter": True, "artifact": True}, samples=[{"id": "a", "input": "hi", "target": "1"}], repetitions=3)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    report = build_report([run])
    assert report["tables"][0]["metrics"]["primary"]["value"] == 1
    assert len(list((run / "artifacts").rglob("result.txt"))) == 3
    assert not list((run / "workspaces").iterdir())


def test_sample_failure_does_not_skip_next_benchmark(make_manifest):
    path, config = make_manifest(params={"failure": True}, samples=[{"id": "a", "input": "fail", "target": "42"}, {"id": "b", "input": "ok", "target": "42"}])
    with edit_registry(path, "benchmarks") as registry:
        registry["custom"]["next"] = registry["custom"]["tiny"].copy()
    config["matrix"]["benchmarks"].append("next")
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 1, read_json(run / "run.json")
    index = read_json(run / "run.json")
    assert all(u["ended"] for u in index["units"])
    tables = build_report([run])["tables"]
    assert all(t["counts"]["error"] == 2 and t["counts"]["completed"] == 2 for t in tables)
    assert all(t["metrics"]["primary"]["value"] is None for t in tables)
    assert resume_experiment(run)[1] == 1


def test_cleanup_failure_stops_following_units(make_manifest):
    path, config = make_manifest(params={"close_error": True})
    with edit_registry(path, "benchmarks") as registry:
        registry["custom"]["next"] = registry["custom"]["tiny"].copy()
    config["matrix"]["benchmarks"].append("next")
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 2
    assert read_json(run / "run.json")["units"][1]["status"] == "not_started"


@pytest.mark.parametrize("callback,expected", [("automatic_help", 0), ("human_help", 1)])
def test_intervention_source_is_not_inferred(make_manifest, callback, expected):
    path, config = make_manifest(params={"intervention": True})
    config["intervention"] = {"policy": "callback", "function": f"tests.plugins:{callback}", "timeout_seconds": 2}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    table = build_report([run])["tables"][0]
    assert table["metrics"]["human_intervention_rate"]["value"] == expected


def test_timeout_keeps_terminal_outcomes_visible(make_manifest):
    path, config = make_manifest(params={"sleep": 3})
    config["execution"]["timeout_seconds_per_task"] = 1
    write_experiment(path, config)
    run, code = run_experiment(path)
    table = build_report([run])["tables"][0]
    assert table["counts"]["timeout"] == 4
    assert all(any(e["event"] == "info" and e.get("source") == "agentexp" and e["data"]["kind"] == "adapter_closed" for e in r["events"]) for r in table["rows"])
    assert table["metrics"]["primary"]["value"] is not None  # exact scorer evaluates the limit outcome


def test_reject_configuration_and_changed_plugins(make_manifest):
    path, config = make_manifest(variants=2)
    frozen = load_manifest(path).model_dump()
    frozen["variants"][1]["generation"] = {"temperature": 1}
    from agentexp.config import Manifest
    with pytest.raises(ValueError, match="Controlled variable"):
        Manifest.model_validate(frozen)
    config["execution"]["unexpected"] = True
    write_experiment(path, config)
    with pytest.raises(ValueError, match="Extra inputs"):
        load_manifest(path)


def test_cross_process_manifest_lock(make_manifest):
    path, _ = make_manifest()
    with manifest_lock(path):
        process = subprocess.run([sys.executable, "-m", "agentexp", "run", str(path)], capture_output=True, text=True)
        assert process.returncode == 3, process.stderr
    assert not (path.parent / "results").exists()


def test_pass_estimators_distinguish_reliability():
    at, every = pass_estimates(4, 2, 2)
    assert at == pytest.approx(5 / 6)
    assert every == pytest.approx(1 / 6)


def test_tools_may_vary_when_not_controlled(make_manifest):
    path, config = make_manifest(variants=2)
    config["agent_overrides"] = {"v1": {"tools": {"factory": "agentexp.tools:arithmetic"}}}
    config["comparisons"][0]["controlled"] = ["model", "generation", "benchmarks"]
    write_experiment(path, config)
    plan, _ = prepare(load_manifest(path))
    assert plan["variants"]["v0--model"]["benchmarks"]["tiny"]["protocol"]["tools"] == []
    assert len(plan["variants"]["v1--model"]["benchmarks"]["tiny"]["protocol"]["tools"]) == 1


def test_runtime_coverage_cannot_be_assumed_from_capabilities(make_manifest):
    path, config = make_manifest(variants=3)
    config["agent_overrides"] = {"v1": {"params": {"partial": True}}}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 2
    assert read_json(run / "run.json")["units"][2]["status"] == "not_started"
    report = build_report([run])
    assert report["tables"][1]["metrics"]["tokens"]["value"] is None
    comparison = report["comparisons"][0]
    assert comparison["descriptive_only"]
    assert "unverified_runtime_model" in comparison["condition_differences"]


@pytest.mark.parametrize("transport", ["openai_compatible", "litellm"])
def test_process_restart_reuses_completed_samples(make_manifest, endpoint, monkeypatch, transport):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("TEST_LITELLM_KEY", "fixture-key")
    url, requests = endpoint
    path, config = make_manifest(agent="agentexp.agents.react:create_agent", base_url=url, repetitions=1,
        samples=[{"id": "one", "input": "answer", "target": "42"}, {"id": "two", "input": "wait_once", "target": "42"}])
    # Cold SDK imports must not turn crash recovery into a task-timeout test.
    # The parent still bounds startup and resume waits below.
    config["execution"].update(concurrency=1, timeout_seconds_per_task=None)
    if transport == "litellm":
        with edit_registry(path, "models") as registry:
            registry["profiles"]["model"]["model"].update(type="litellm", model_name="openai/test-model", api_key_env="TEST_LITELLM_KEY")
    write_experiment(path, config)
    process = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "agentexp", "run", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 60
        while len(requests) < 2 and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(requests) == 2, process.communicate(timeout=10)
        process.kill()
        process.communicate(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=10)
    run = next((path.parent / "results").iterdir())
    assert not read_json(run / "run.json")["ended"]
    partial = build_report([run])["tables"][0]
    assert partial["counts"]["completed"] == 1
    resumed = subprocess.run([sys.executable, "-X", "utf8", "-m", "agentexp", "resume", str(run)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert resumed.returncode == 0, (resumed.stderr, read_json(run / "run.json"))
    assert len(requests) == 3  # one completed call copied, only interrupted sample rerun
    table = build_report([run])["tables"][0]
    assert table["counts"]["completed"] == 2
    assert len(table["calls"]) == 2  # native copied calls have stable IDs
    assert table["metrics"]["tokens"]["value"] is None  # killed request usage was lost
    assert table["metrics"]["tokens"]["known_value"] == 26
    assert table["metrics"]["pass@1"]["value"] is None
    assert not list((run / "workspaces").iterdir())


@pytest.mark.parametrize("limit", ["token", "turn"])
def test_engine_limits_stop_the_tool_loop(make_manifest, endpoint, limit):
    url, requests = endpoint
    path, config = make_manifest(agent="agentexp.agents.react:create_agent", base_url=url,
        tools="agentexp.tools:arithmetic", repetitions=1, samples=[{"id": "one", "input": "calculate", "target": "42"}])
    if limit == "token":
        config["execution"]["budget"]["max_tokens_per_task"] = 10
    else:
        config["execution"]["max_turns_per_task"] = 1
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert build_report([run])["tables"][0]["counts"]["limit"] == 1
    assert len(requests) == 1
