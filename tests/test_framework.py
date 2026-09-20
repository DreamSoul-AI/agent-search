import asyncio
import json
import time
from pathlib import Path

import pytest

from agentexp.api import Framework
from agentexp.config import ExperimentConfig
from agentexp.planning import plan, validate
from agentexp.scheduling import create_schedule, tick
from agentexp.storage import Store


def configuration(tmp_path, **changes):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text('\n'.join(json.dumps({"id": str(i), "input": f"Task {i}", "target": str(i + 1)}) for i in range(2)), encoding="utf-8")
    config = {"name": "integration", "benchmark": {"plugin": "jsonl", "parameters": {"path": str(dataset)}}, "variants": [{"id": name, "agent": {"plugin": "fixture_agent"}} for name in ("a", "b")], "shared": {"state_policy": "inherit_per_sequence"}, "execution": {"repetitions": 2, "concurrency": 2, "timeout_seconds": 60}}
    config.update(changes)
    return ExperimentConfig.model_validate(config)


def test_state_sequences_isolate_variants_repetitions_and_resume(tmp_path):
    framework = Framework(tmp_path / "ledger")
    result = framework.run(configuration(tmp_path))
    assert result["status"] == "completed", framework.status(result["id"])
    trials = framework.store.list("trial", result["id"])
    assert len(trials) == 8
    for trial in trials:
        assert trial["output_state"]["count"] == trial["position"] + 1
        attempts = framework.store.list("attempt", trial["id"])
        assert len(attempts) == 1 and attempts[0]["score"]["value"] == 1
    framework.resume(result["id"])
    assert all(len(framework.store.list("attempt", t["id"])) == 1 for t in trials)
    original_reports = framework.store.list("report", result["id"])
    framework.report(result["id"], [{"plugin": "output_words"}])
    assert len(framework.store.list("report", result["id"])) == len(original_reports) + 1


def test_inspect_direct_static_and_environment_terminal_scoring(tmp_path):
    framework = Framework(tmp_path / "ledger")
    direct = configuration(tmp_path, variants=[{"id": "direct", "agent": {"plugin": "direct"}}], shared={}, execution={"concurrency": 2})
    result = framework.run(direct)
    assert result["status"] == "completed"
    trials = framework.store.list("trial", result["id"])
    attempt = framework.store.list("attempt", trials[0]["id"])[0]
    assert attempt["inspect_runs"] and attempt["score"]["value"] == 0
    assert any(e["kind"] == "model_call" for e in framework.store.events(attempt["id"]))
    interactive = configuration(tmp_path, benchmark={"plugin": "counter", "parameters": {"targets": [2]}}, shared={"tools": {"allowed": ["add"]}}, execution={}, variants=[{"id": "actor", "agent": {"plugin": "fixture_agent", "parameters": {"mode": "counter"}}}])
    result = framework.run(interactive)
    trial = framework.store.list("trial", result["id"])[0]
    attempt = framework.store.list("attempt", trial["id"])[0]
    assert attempt["score"]["value"] == 1 and attempt["final_environment"] == {"value": 2}


def test_scoring_resume_preserves_single_execution(tmp_path):
    framework = Framework(tmp_path / "ledger")
    flag = tmp_path / "scorer-down"
    flag.touch()
    config = configuration(tmp_path, benchmark={"plugin": "fixture_score", "parameters": {"path": str(tmp_path / "tasks.jsonl"), "fail_flag": str(flag)}}, variants=[{"id": "a", "agent": {"plugin": "fixture_agent"}}], execution={})
    result = framework.run(config)
    trials = framework.store.list("trial", result["id"])
    assert result["status"] == "needs_attention"
    assert any(t["status"] == "scoring_error" for t in trials)
    flag.unlink()
    result = framework.resume(result["id"])
    assert result["status"] == "completed"
    for trial in framework.store.list("trial", result["id"]):
        attempts = framework.store.list("attempt", trial["id"])
        assert len(attempts) == 1
        assert len([e for e in framework.store.events(attempts[0]["id"]) if e["kind"] == "fixture_execution"]) == 1


def test_retry_keeps_failed_consumption(tmp_path):
    framework = Framework(tmp_path / "ledger")
    config = configuration(tmp_path, variants=[{"id": "a", "agent": {"plugin": "fixture_agent", "parameters": {"mode": "infra"}}}], shared={}, execution={"max_infra_retries": 1, "retry_backoff_seconds": 0})
    result = framework.run(config)
    assert result["status"] == "finished_with_errors"
    for trial in framework.store.list("trial", result["id"]):
        attempts = framework.store.list("attempt", trial["id"])
        assert len(attempts) == 2
        assert all(a["status"] == "infra_error" for a in attempts)
        assert all(any(e["kind"] == "model_call" for e in framework.store.events(a["id"])) for a in attempts)


def test_timeout_and_orphan_are_not_silently_replayed(tmp_path):
    framework = Framework(tmp_path / "ledger")
    config = configuration(tmp_path, variants=[{"id": "a", "agent": {"plugin": "fixture_agent", "parameters": {"delay": 30}}}], shared={}, execution={"timeout_seconds": 2, "concurrency": 2})
    result = framework.run(config)
    assert all(t["status"] == "timeout" for t in framework.store.list("trial", result["id"]))
    another = framework.plan(configuration(tmp_path))
    trial = framework.store.list("trial", another["id"])[0]
    framework.store.update("trial", trial["id"], status="running")
    framework.store.put("attempt", "lost", {"id": "lost", "experiment_id": another["id"], "trial_id": trial["id"], "status": "running", "started_at": time.time()}, trial["id"])
    framework.resume(another["id"])
    assert framework.store.get("trial", trial["id"])["status"] == "unknown"
    assert len(framework.store.list("attempt", trial["id"])) == 1


def test_validation_rejects_hard_unenforceable_constraints_and_unknown_fields(tmp_path):
    config = configuration(tmp_path, requirements={"hard_limits": ["timeout", "budget"]})
    checked = asyncio.run(validate(config))
    assert checked["status"] == "not_runnable"
    assert any("strict total-token" in e for e in checked["errors"])
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(config.model_dump() | {"typo": True})


def test_periodic_overlap_queue_skip_and_failure_pause(tmp_path):
    store = Store(tmp_path / "ledger")
    config = configuration(tmp_path, schedule={"interval_seconds": 10, "overlap": "skip", "pause_after_consecutive_infra_failures": 1})
    schedule = asyncio.run(create_schedule(store, config))
    start = schedule["next_at"]
    tick(store, now=start, launch=False)
    running = store.get("schedule", schedule["id"])
    expid = running["current_experiment"]
    tick(store, now=start + 30, launch=False)
    assert store.get("schedule", schedule["id"])["queued"] == 0
    assert any(e["status"] == "skipped" and e["count"] == 3 for e in store.list("schedule_event", schedule["id"]))
    trial = store.list("trial", expid)[0]
    store.put("attempt", "infra", {"id": "infra", "trial_id": trial["id"], "experiment_id": expid, "status": "infra_error"}, trial["id"])
    store.update("experiment", expid, status="finished_with_errors")
    tick(store, now=start + 40, launch=False)
    assert store.get("schedule", schedule["id"])["status"] == "paused"
    queued = asyncio.run(create_schedule(store, configuration(tmp_path, schedule={"interval_seconds": 10, "overlap": "queue"})))
    tick(store, now=queued["next_at"], launch=False)
    tick(store, now=queued["next_at"] + 30, launch=False)
    assert store.get("schedule", queued["id"])["queued"] == 3
