from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import pytest

from agentexp.api import Framework
from agentexp.config import ExperimentConfig
from agentexp.metrics import TokenUsage
from agentexp.runner import _close_interrupted, live_process, respond, terminate_tree
from agentexp.storage import Store


def configuration(tmp_path, *, variants, task_count=1, **execution):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text("\n".join(
        json.dumps({"id": f"task-{index}", "input": "A deterministic test task", "target": "approved"})
        for index in range(task_count)
    ), encoding="utf-8")
    return ExperimentConfig.model_validate({
        "name": "runner-controls",
        "benchmark": {"plugin": "jsonl", "parameters": {"path": str(dataset)}},
        "variants": variants,
        "execution": {"seed": 0, "concurrency": 1, "timeout_seconds": 60, **execution},
    })


@contextmanager
def running_experiment(framework, experiment_id, tmp_path):
    log_path = tmp_path / "runner.log"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    environment["PYTHONUTF8"] = "1"
    with log_path.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "agentexp", "--root", str(framework.store.root), "resume", experiment_id],
            cwd=tmp_path, env=environment, stdout=output, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
        try:
            yield process, log_path
        finally:
            if process.poll() is None:
                assert terminate_tree(psutil.Process(process.pid)), "test-owned runner did not stop"
            process.wait(timeout=10)


def wait_until(predicate, process, log_path, *, timeout=40):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        if process.poll() is not None:
            pytest.fail(f"runner exited before the expected state: {log_path.read_text(encoding='utf-8')}")
        time.sleep(0.05)
    pytest.fail(f"runner did not reach expected state: {log_path.read_text(encoding='utf-8')}")


def test_external_cancel_stops_worker_without_dispatching_pending_trial(tmp_path):
    framework = Framework(tmp_path / "ledger")
    experiment = framework.plan(configuration(
        tmp_path, task_count=2,
        variants=[{"id": "slow", "agent": {"plugin": "fixture_agent", "parameters": {"delay": 30}}}],
    ))
    trials = framework.store.list("trial", experiment["id"])
    first, pending = trials

    def active_attempt():
        attempts = framework.store.list("attempt", first["id"])
        return attempts[0] if attempts and attempts[0]["status"] == "running" else None

    with running_experiment(framework, experiment["id"], tmp_path) as (process, log_path):
        attempt = wait_until(active_attempt, process, log_path)
        assert live_process(attempt) is not None
        framework.cancel(experiment["id"])
        assert process.wait(timeout=20) == 0, log_path.read_text(encoding="utf-8")

    stopped = framework.store.get("attempt", attempt["id"])
    assert stopped["status"] == "cancelled"
    assert stopped["local_stop_confirmed"]
    assert live_process(stopped) is None
    assert framework.store.list("attempt", pending["id"]) == []
    assert framework.store.get("trial", pending["id"])["status"] == "cancelled"
    assert framework.store.get("experiment", experiment["id"])["status"] == "cancelled"


def test_human_wait_releases_slot_and_continuation_consumes_one_response(tmp_path):
    framework = Framework(tmp_path / "ledger")
    experiment = framework.plan(configuration(
        tmp_path,
        variants=[
            {"id": "human", "agent": {"plugin": "fixture_agent", "parameters": {"mode": "human"}}},
            {"id": "independent", "agent": {"plugin": "fixture_agent"}},
        ],
        human_intervention="block_and_continue", human_timeout_seconds=60,
    ))
    trials = framework.store.list("trial", experiment["id"])
    assert trials[0]["variant_id"] == "human"
    human, independent = trials

    def independent_finished_during_wait():
        human_trial = framework.store.get("trial", human["id"])
        other_trial = framework.store.get("trial", independent["id"])
        return human_trial["status"] == "waiting_human" and other_trial["status"] == "completed"

    with running_experiment(framework, experiment["id"], tmp_path) as (process, log_path):
        wait_until(independent_finished_during_wait, process, log_path)
        paused_attempt = framework.store.list("attempt", human["id"])[0]
        assert live_process(paused_attempt) is None
        request = framework.store.list("human", human["id"])[0]
        framework.respond(request["id"], "approved")
        with pytest.raises(ValueError, match="not awaiting an allowed response"):
            framework.respond(request["id"], "a second answer")
        assert process.wait(timeout=25) == 0, log_path.read_text(encoding="utf-8")

    attempts = framework.store.list("attempt", human["id"])
    assert [a["status"] for a in attempts] == ["waiting_human", "completed"]
    assert attempts[1]["previous_attempt"] == attempts[0]["id"]
    assert attempts[1]["result"]["output"] == "approved"
    assert len(framework.store.list("attempt", independent["id"])) == 1
    events = [event for attempt in attempts for event in framework.store.events(attempt["id"])]
    assert sum(e["kind"] == "human_request" for e in events) == 1
    assert sum(e["kind"] == "human_response" for e in events) == 1
    measurement = framework.report(experiment["id"])
    row = next(r for r in measurement["trial_metrics"] if r["trial_id"] == human["id"])
    assert row["metrics"]["human_intervention"]["value"] == 1
    assert row["metrics"]["human_intervention"]["requests"] == 1
    assert row["assisted"]


def test_forbidden_human_request_cannot_receive_response(tmp_path):
    store = Store(tmp_path)
    store.put("experiment", "exp", {
        "id": "exp", "cancel_requested": False,
        "config": {"execution": {"human_intervention": "forbid", "human_timeout_seconds": 60}},
    })
    store.put("trial", "trial", {"id": "trial", "status": "forbidden_human"}, "exp")
    store.put("human", "request", {
        "id": "request", "experiment_id": "exp", "trial_id": "trial",
        "status": "forbidden", "requested_at": time.time(),
    }, "trial")
    with pytest.raises(ValueError, match="not awaiting an allowed response"):
        respond(store, "request", "yes")
    assert "response" not in store.get("human", "request")


def test_stopped_process_with_unfinished_model_call_has_unknown_usage(tmp_path):
    store = Store(tmp_path)
    experiment = {"capabilities": {"agent": {"external_side_effects": False}}, "environment_external_side_effects": False}
    store.put("trial", "trial", {"id": "trial", "variant_id": "agent"})
    attempt = {"id": "attempt", "trial_id": "trial", "status": "running", "started_at": time.time()}
    store.put("attempt", "attempt", attempt, "trial")
    store.emit("attempt", "model_call_started", {"call_id": "in-flight", "owner": "agent"})
    _close_interrupted(store, experiment, attempt, "cancelled", stopped=True)

    stopped = store.get("attempt", "attempt")
    assert stopped["status"] == "unknown" and stopped["local_stop_confirmed"]
    events = store.events("attempt")
    assert events[-1]["data"]["remote_outcome_confirmed"] is False
    measured = TokenUsage().compute({
        "capabilities": {"evidence": ["token_usage"]},
        "attempts": [stopped | {"events": events}],
    })
    assert measured["status"] == "unavailable"
    assert measured["value"] is None and measured["unmeasured_calls"] == 1
