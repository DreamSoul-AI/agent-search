from __future__ import annotations

import asyncio
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
from filelock import FileLock, Timeout

from .config import ExperimentConfig
from .planning import plan, validate
from .storage import Store, digest, identity


async def create_schedule(store: Store, config: ExperimentConfig) -> dict:
    if config.schedule is None:
        raise ValueError("configuration requires schedule.interval_seconds")
    checked = await validate(config)
    if checked["errors"]:
        raise ValueError("\n".join(checked["errors"]))
    id = identity("schedule")
    record = {"id": id, "config": config.model_dump(mode="json"), "status": "active", "created_at": time.time(), "next_at": time.time(), "queued": 0, "consecutive_infra_failures": 0, "current_experiment": None}
    store.put("schedule", id, record)
    return record


def _schedule_lock(store: Store, schedule_id: str, *, timeout: float):
    directory = store.root / "schedule-locks"
    directory.mkdir(exist_ok=True)
    # Schedule IDs are also accepted from the CLI; hashing keeps lock paths local.
    return FileLock(str(directory / f"{digest(schedule_id)}.lock"), timeout=timeout)


def set_schedule_status(store, schedule_id, status):
    if status not in {"active", "paused"}:
        raise ValueError("schedule status must be active or paused")
    with _schedule_lock(store, schedule_id, timeout=30):
        changes = {"status": status}
        if status == "active":
            changes.update(next_at=time.time(), consecutive_infra_failures=0,
                           launch_failed=False, pause_reason=None)
        return store.update("schedule", schedule_id, **changes)


def _start(store, experiment_id):
    directory = store.directory(experiment_id)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    with (directory / "scheduler-worker.log").open("ab") as output:
        process = subprocess.Popen([sys.executable, "-m", "agentexp", "--root", str(store.root), "resume", experiment_id], cwd=directory, env=env, stdout=output, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, start_new_session=os.name != "nt")
    try:
        created = psutil.Process(process.pid).create_time()
    except psutil.NoSuchProcess:
        created = 0
    return {"pid": process.pid, "created_at": created}


def _ensure_runner(store, schedule, now):
    """Avoid duplicate startup while the runner is still importing its modules."""
    if schedule.get("launch_failed"):
        return
    runner = schedule.get("runner")
    if runner:
        try:
            process = psutil.Process(runner["pid"])
            if abs(process.create_time() - runner["created_at"]) < 0.1 and process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                return
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    current = schedule["current_experiment"]
    try:
        with FileLock(str(store.directory(current) / "runner.lock"), timeout=0):
            pass
    except Timeout:
        return
    # Do not hold the runner's lock while spawning it. A concurrent manual
    # resume can win this race; the runner itself still guarantees one owner.
    try:
        schedule["runner"] = _start(store, current)
    except OSError as exc:
        schedule.update(status="paused", launch_failed=True,
                        pause_reason=f"runner launch failed: {exc}")
        store.put("schedule_event", identity("trigger"), {
            "schedule_id": schedule["id"], "time": now, "status": "launch_failed",
            "experiment_id": current, "reason": str(exc),
        }, schedule["id"])


def _tick_schedule(store, schedule, now, launch):
    setting = schedule["config"]["schedule"]
    current = schedule.get("current_experiment")
    busy = False
    if current:
        experiment = store.get("experiment", current)
        status = experiment["status"]
        if status in {"completed", "finished_with_errors", "cancelled"}:
            trials = store.list("trial", current)
            attempts = [a for t in trials for a in store.list("attempt", t["id"])]
            # Native startup/provider failures can finish before any sample
            # exists, so no Attempt is available to carry infra_error.
            native_failure = any(r["status"] == "error" and r.get("observed_samples") == 0
                                 for r in store.list("native_run", current))
            infra = (native_failure or any(a["status"] == "infra_error" for a in attempts)) and not any(t["status"] == "completed" for t in trials)
            count = schedule["consecutive_infra_failures"] + 1 if infra else 0
            # A progress snapshot, or a terminal snapshot from an earlier
            # resume, does not replace the current execution's final report.
            reports = store.list("report", current)
            if not any(r.get("experiment_status") == status and
                       r["created_at"] >= (experiment.get("finished_at") or 0)
                       for r in reports):
                from .reporting import report
                snapshot = report(store, current)
                store.update("experiment", current, latest_report=snapshot["id"])
            # Keep the current experiment attached until final reporting has
            # succeeded, so a report failure remains recoverable next tick.
            schedule.update(current_experiment=None, runner=None, consecutive_infra_failures=count)
            if count >= setting["pause_after_consecutive_infra_failures"]:
                schedule.update(status="paused", pause_reason="consecutive infrastructure failures")
        elif status == "needs_attention":
            schedule.update(status="paused", pause_reason="experiment requires reconciliation")
            busy = True
        else:
            busy = True
            if launch:
                _ensure_runner(store, schedule, now)
    if schedule["status"] == "active" and now >= schedule["next_at"]:
        due = math.floor((now - schedule["next_at"]) / setting["interval_seconds"]) + 1
        schedule["next_at"] += due * setting["interval_seconds"]
        if busy and setting["overlap"] == "skip":
            store.put("schedule_event", identity("trigger"), {"schedule_id": schedule["id"], "time": now, "status": "skipped", "count": due, "reason": "previous experiment unfinished"}, schedule["id"])
        else:
            schedule["queued"] += due if setting["overlap"] == "queue" else 1
            if not busy and due > 1 and setting["overlap"] == "skip":
                store.put("schedule_event", identity("trigger"), {"schedule_id": schedule["id"], "time": now, "status": "skipped", "count": due - 1, "reason": "missed triggers coalesced"}, schedule["id"])
    if schedule["status"] == "active" and not busy and schedule["queued"]:
        try:
            experiment = asyncio.run(plan(store, ExperimentConfig.model_validate(schedule["config"])))
            schedule["queued"] -= 1
            schedule["current_experiment"] = experiment["id"]
            schedule["runner"] = None
            store.put("schedule", schedule["id"], schedule)
            store.put("schedule_event", identity("trigger"), {"schedule_id": schedule["id"], "time": now, "status": "started", "experiment_id": experiment["id"]}, schedule["id"])
            if launch:
                _ensure_runner(store, schedule, now)
        except Exception as exc:
            schedule.update(status="paused", pause_reason=f"planning failed: {exc}")
    store.put("schedule", schedule["id"], schedule)


def tick(store: Store, *, now: float | None = None, launch=True):
    """One durable scheduling tick. Caller owns daemon.lock.

    Queue catch-up stores a count instead of spawning overlapping experiments.
    Skipped ticks have explicit history entries. Pausing never cancels a run.
    """
    now = time.time() if now is None else now
    for record in store.list("schedule"):
        try:
            with _schedule_lock(store, record["id"], timeout=0):
                # Inventory may predate a concurrent pause/resume. Read the
                # authoritative record only after acquiring its mutation lock.
                schedule = store.get("schedule", record["id"])
                try:
                    _tick_schedule(store, schedule, now, launch)
                except Exception as exc:
                    # A broken plugin or report destination affects its own
                    # schedule, not unrelated periodic experiments.
                    schedule.update(status="paused", pause_reason=f"schedule processing failed: {exc}")
                    store.put("schedule", schedule["id"], schedule)
        except Timeout:
            continue


def serve(store: Store, *, once=False):
    with FileLock(str(store.root / "daemon.lock"), timeout=0):
        while True:
            tick(store)
            if once:
                return
            time.sleep(1)
