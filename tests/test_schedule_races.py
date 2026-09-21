from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time

import psutil
import pytest

from agentexp.config import ExperimentConfig
from agentexp import scheduling
from agentexp.reporting import report
from agentexp.storage import Store


def make_schedule(store):
    config = ExperimentConfig.model_validate({
        "name": "scheduler-test",
        "benchmark": {"plugin": "counter", "parameters": {"targets": [1]}},
        "variants": [{"id": "agent", "agent": {"plugin": "direct"}}],
        "schedule": {"interval_seconds": 60},
    })
    return asyncio.run(scheduling.create_schedule(store, config))


def test_stale_inventory_cannot_overwrite_pause(tmp_path, monkeypatch):
    store = Store(tmp_path)
    schedule = make_schedule(store)
    original_list = store.list

    def list_then_pause(kind, parent=None):
        records = original_list(kind, parent)
        if kind == "schedule":
            scheduling.set_schedule_status(store, schedule["id"], "paused")
        return records

    monkeypatch.setattr(store, "list", list_then_pause)
    scheduling.tick(store, now=schedule["next_at"], launch=False)
    assert store.get("schedule", schedule["id"])["status"] == "paused"
    assert original_list("experiment") == []


def test_pause_serializes_with_inflight_tick_and_concurrent_tick_skips(tmp_path, monkeypatch):
    store = Store(tmp_path)
    schedule = make_schedule(store)
    original_plan = scheduling.plan
    planning = threading.Event()
    release = threading.Event()
    pausing = threading.Event()

    async def delayed_plan(*args, **kwargs):
        planning.set()
        assert release.wait(timeout=10)
        return await original_plan(*args, **kwargs)

    def pause():
        pausing.set()
        return scheduling.set_schedule_status(store, schedule["id"], "paused")

    monkeypatch.setattr(scheduling, "plan", delayed_plan)
    with ThreadPoolExecutor(max_workers=3) as executor:
        first = executor.submit(scheduling.tick, store, now=schedule["next_at"], launch=False)
        try:
            assert planning.wait(timeout=10)
            second = executor.submit(scheduling.tick, store, now=schedule["next_at"], launch=False)
            second.result(timeout=5)
            paused = executor.submit(pause)
            assert pausing.wait(timeout=5)
            assert not paused.done()
        finally:
            release.set()
        first.result(timeout=10)
        paused.result(timeout=10)
    assert len(store.list("experiment")) == 1
    assert store.get("schedule", schedule["id"])["status"] == "paused"


def test_progress_snapshot_does_not_replace_final_report(tmp_path):
    store = Store(tmp_path)
    schedule = make_schedule(store)
    scheduling.tick(store, now=schedule["next_at"], launch=False)
    experiment_id = store.get("schedule", schedule["id"])["current_experiment"]
    progress = report(store, experiment_id)
    assert progress["experiment_status"] == "planned"
    store.update("experiment", experiment_id, status="finished_with_errors", finished_at=time.time())

    scheduling.tick(store, now=schedule["next_at"] + 1, launch=False)
    records = store.list("report", experiment_id)
    assert len(records) == 2
    assert records[-1]["experiment_status"] == "finished_with_errors"
    assert store.get("experiment", experiment_id)["latest_report"] == records[-1]["id"]
    scheduling.tick(store, now=schedule["next_at"] + 2, launch=False)
    assert len(store.list("report", experiment_id)) == 2


def test_runner_startup_is_not_duplicated_before_its_lock_is_acquired(tmp_path, monkeypatch):
    store = Store(tmp_path)
    schedule = make_schedule(store)
    calls = []

    def start(_store, experiment_id):
        calls.append(experiment_id)
        return {"pid": os.getpid(), "created_at": psutil.Process().create_time()}

    monkeypatch.setattr(scheduling, "_start", start)
    scheduling.tick(store, now=schedule["next_at"])
    scheduling.tick(store, now=schedule["next_at"] + 1)
    assert len(calls) == 1


def test_final_report_failure_keeps_experiment_attached_for_recovery(tmp_path, monkeypatch):
    store = Store(tmp_path)
    schedule = make_schedule(store)
    scheduling.tick(store, now=schedule["next_at"], launch=False)
    experiment_id = store.get("schedule", schedule["id"])["current_experiment"]
    store.update("experiment", experiment_id, status="finished_with_errors", finished_at=time.time())

    def unavailable_report(*args, **kwargs):
        raise OSError("test report destination unavailable")

    monkeypatch.setattr("agentexp.reporting.report", unavailable_report)
    scheduling.tick(store, now=schedule["next_at"] + 1, launch=False)
    failed = store.get("schedule", schedule["id"])
    assert failed["status"] == "paused" and failed["current_experiment"] == experiment_id
    monkeypatch.setattr("agentexp.reporting.report", report)
    scheduling.tick(store, now=schedule["next_at"] + 2, launch=False)
    assert store.get("schedule", schedule["id"])["current_experiment"] is None
    assert store.list("report", experiment_id)[-1]["experiment_status"] == "finished_with_errors"


def test_launch_failure_pauses_only_its_schedule_and_requires_resume(tmp_path, monkeypatch):
    store = Store(tmp_path)
    first, second = make_schedule(store), make_schedule(store)
    calls = []

    def start(_store, experiment_id):
        calls.append(experiment_id)
        if len(calls) == 1:
            raise OSError("test process creation failure")
        return {"pid": os.getpid(), "created_at": psutil.Process().create_time()}

    monkeypatch.setattr(scheduling, "_start", start)
    now = max(first["next_at"], second["next_at"])
    scheduling.tick(store, now=now)
    failed = store.get("schedule", first["id"])
    assert failed["status"] == "paused" and failed["launch_failed"]
    assert store.get("schedule", second["id"])["status"] == "active"
    assert len(calls) == 2
    scheduling.tick(store, now=now + 1)
    assert len(calls) == 2
    scheduling.set_schedule_status(store, first["id"], "active")
    scheduling.tick(store, now=time.time())
    assert len(calls) == 3
    assert calls[0] == calls[2]
    assert store.get("schedule", first["id"])["status"] == "active"


@pytest.mark.parametrize(("run_status", "observed_samples", "trial_status", "should_pause"), [
    ("error", 0, None, True),
    ("error", 1, "error", False),
    ("completed", 0, None, False),
    ("error", 0, "completed", False),
])
def test_native_failure_before_samples_counts_toward_pause(
    tmp_path, run_status, observed_samples, trial_status, should_pause,
):
    store = Store(tmp_path)
    schedule = make_schedule(store)
    threshold = schedule["config"]["schedule"]["pause_after_consecutive_infra_failures"]
    # Keep the next trigger in the future: this tests final-outcome handling,
    # independent of provider discovery or another native evaluation launch.
    for index in range(threshold):
        experiment_id = f"exp_native_{index}"
        finished_at = time.time()
        store.put("experiment", experiment_id, {
            "id": experiment_id, "status": "finished_with_errors", "finished_at": finished_at,
        })
        store.put("native_run", f"run_{index}", {
            "id": f"run_{index}", "status": run_status, "observed_samples": observed_samples,
        }, experiment_id)
        if trial_status is not None:
            store.put("trial", f"trial_{index}", {
                "id": f"trial_{index}", "status": trial_status,
            }, experiment_id)
        store.put("report", f"report_{index}", {
            "id": f"report_{index}", "experiment_status": "finished_with_errors",
            "created_at": finished_at + 1,
        }, experiment_id)
        store.update("schedule", schedule["id"], current_experiment=experiment_id)
        scheduling.tick(store, now=schedule["next_at"] - 1, launch=False)
        updated = store.get("schedule", schedule["id"])
        assert updated["consecutive_infra_failures"] == (index + 1 if should_pause else 0)
        assert updated["current_experiment"] is None
        assert updated["status"] == ("paused" if should_pause and index + 1 == threshold else "active")
    if should_pause:
        assert updated["pause_reason"] == "consecutive infrastructure failures"
