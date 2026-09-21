from __future__ import annotations

import os
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil
from filelock import FileLock

from .planning import check_versions
from .storage import Store, identity, canonical, redact

ACTIVE = {"pending", "preparing", "preparation", "running", "scoring"}
TERMINAL = {"completed", "error", "infra_error", "timeout", "cancelled", "forbidden_human", "budget_exceeded", "unknown", "scoring_error"}


def live_process(attempt):
    try:
        process = psutil.Process(attempt["pid"])
        if abs(process.create_time() - attempt["pid_created_at"]) < 0.1 and process.is_running():
            return process
    except (KeyError, psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return None


def terminate_tree(process) -> bool:
    """Stop owned local execution and verify it exited; never infer remote cleanup."""
    try:
        children = process.children(recursive=True)
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        process.kill()
        _, alive = psutil.wait_procs([process, *children], timeout=3)
        return not alive
    except psutil.NoSuchProcess:
        return True
    except psutil.AccessDenied:
        return False


def unconfirmed_calls(store, attempt_id):
    events = store.events(attempt_id)
    started = {e["data"].get("call_id") for e in events if e["kind"] == "model_call_started"}
    completed = {e["data"].get("call_id") for e in events if e["kind"] == "model_call"}
    return bool(started - completed)


def _close_interrupted(store, experiment, attempt, requested_status, stopped):
    variant = store.get("trial", attempt["trial_id"])["variant_id"]
    external = experiment["capabilities"][variant]["external_side_effects"] or experiment.get("environment_external_side_effects", True)
    unknown = not stopped or external or unconfirmed_calls(store, attempt["id"])
    status = "unknown" if unknown else requested_status
    store.update("attempt", attempt["id"], status=status, finished_at=time.time(), stop_requested=requested_status, local_stop_confirmed=stopped, error="Execution interrupted; remote outcome or usage requires reconciliation" if unknown else requested_status)
    store.emit(attempt["id"], "execution_stopped", {"requested": requested_status, "local_stop_confirmed": stopped, "remote_outcome_confirmed": not unknown})


def _adopt(store, trial, attempt):
    status = attempt["status"]
    if status == "completed":
        store.update("trial", trial["id"], status="completed", selected_attempt=attempt["id"], output_state=attempt.get("output_state", attempt.get("result", {}).get("state", {})), finished_at=attempt.get("finished_at", time.time()))
    elif status not in ACTIVE:
        store.update("trial", trial["id"], status=status, selected_attempt=attempt["id"] if status in {"executed", "scoring_error"} else None)


def _input_state(experiment, trial, trials):
    variant = next(v for v in experiment["config"]["variants"] if v["id"] == trial["variant_id"])
    previous = sorted([t for t in trials if t["sequence"] == trial["sequence"] and t["position"] < trial["position"]], key=lambda t: t["position"])
    if previous:
        return previous[-1].get("output_state", {})
    return variant["initial_state"]


def _new_attempt(store, experiment, trial, trials, previous=None):
    id = identity("attempt")
    attempts = store.list("attempt", trial["id"])
    input_state = previous["checkpoint_state"] if previous and previous["status"] == "waiting_human" else _input_state(experiment, trial, trials)
    attempt = {"id": id, "experiment_id": experiment["id"], "trial_id": trial["id"], "status": "pending", "number": len(attempts) + 1, "input_state": input_state, "created_at": time.time(), "started_at": time.time(), "previous_attempt": previous["id"] if previous else None}
    store.put("attempt", id, attempt, trial["id"])
    store.update("trial", trial["id"], status="running", started_at=trial.get("started_at", time.time()))
    return attempt


def _spawn(store, attempt):
    path = store.directory(attempt["experiment_id"]) / "attempts" / attempt["id"]
    path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    # Propagate an explicitly supplied plugin path, useful for development plugins.
    package_src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = package_src + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    with (path / "worker.log").open("ab") as output:
        process = subprocess.Popen([sys.executable, "-m", "agentexp.worker", "--root", str(store.root), "--attempt", attempt["id"]], cwd=path, env=env, stdout=output, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, start_new_session=os.name != "nt")
    try:
        created_at = psutil.Process(process.pid).create_time()
    except psutil.NoSuchProcess:
        created_at = 0
    store.update("attempt", attempt["id"], pid=process.pid, pid_created_at=created_at, worker_started_at=time.time())
    return process


def cancel(store: Store, experiment_id: str):
    store.update("experiment", experiment_id, cancel_requested=True, cancel_requested_at=time.time())


def respond(store: Store, human_id: str, response: str):
    with store.connection() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT payload FROM records WHERE kind='human' AND id=?", (human_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown human request: {human_id}")
        human = json.loads(row[0])
        experiment = json.loads(c.execute("SELECT payload FROM records WHERE kind='experiment' AND id=?", (human["experiment_id"],)).fetchone()[0])
        trial = json.loads(c.execute("SELECT payload FROM records WHERE kind='trial' AND id=?", (human["trial_id"],)).fetchone()[0])
        config = experiment["config"]
        if config["execution"]["human_intervention"] == "forbid" or human["status"] != "waiting" or human.get("responded_at"):
            raise ValueError("human request is not awaiting an allowed response")
        if experiment.get("cancel_requested") or trial["status"] not in {"running", "waiting_human"}:
            raise ValueError("trial is no longer awaiting human input")
        if time.time() > human["requested_at"] + config["execution"]["human_timeout_seconds"]:
            raise ValueError("human response deadline expired")
        human.update(response=response, responded_at=time.time(), status="answered")
        c.execute("UPDATE records SET payload=? WHERE kind='human' AND id=?", (canonical(redact(human)), human_id))


def resume(store: Store, experiment_id: str) -> dict:
    """Own one scheduler per experiment; workers persist independent progress.

    A lost worker is never silently replayed. Confirmed execution can be rescored.
    State advances only after a selected completed attempt is committed.
    """
    if store.get("experiment", experiment_id)["config"]["benchmark"].get("backend", "plugin") != "plugin":
        from .native import resume as resume_native
        return resume_native(store, experiment_id)
    with FileLock(str(store.directory(experiment_id) / "runner.lock"), timeout=0):
        experiment = store.get("experiment", experiment_id)
        check_versions(experiment)
        execution = experiment["config"]["execution"]
        store.update("experiment", experiment_id, status="running", finished_at=None, started_at=experiment.get("started_at", time.time()))
        processes = {}
        # Reconcile orphan processes. A still-running owned worker is observed,
        # not duplicated. Its PID creation time prevents reuse by another process.
        for trial in store.list("trial", experiment_id):
            attempts = store.list("attempt", trial["id"])
            if not attempts:
                continue
            last = attempts[-1]
            process = live_process(last)
            if process:
                processes[last["id"]] = process
                store.update("trial", trial["id"], status="running")
            elif last["status"] in ACTIVE or (last["status"] == "completed" and not last.get("finalized")):
                store.update("attempt", last["id"], status="unknown", finished_at=time.time(), error="Worker disappeared without execution/cleanup confirmation; inspect evidence before replay")
                store.update("trial", trial["id"], status="unknown")
            elif last["status"] in {"executed", "scoring_error"}:
                # Reuse the same attempt: the worker must load confirmed outputs.
                store.update("trial", trial["id"], status="executed", selected_attempt=last["id"])
            else:
                _adopt(store, trial, last)
        try:
            while True:
                experiment = store.get("experiment", experiment_id)
                for attempt_id, process in list(processes.items()):
                    attempt = store.get("attempt", attempt_id)
                    active = process.poll() is None if isinstance(process, subprocess.Popen) else process.is_running()
                    stop = "cancelled" if experiment["cancel_requested"] else "timeout" if time.time() - attempt.get("worker_started_at", attempt["started_at"]) > execution["timeout_seconds"] else None
                    if active and stop:
                        stopped = terminate_tree(psutil.Process(process.pid))
                        # A durable execution outcome wins a racing stop request.
                        latest = store.get("attempt", attempt_id)
                        if latest["status"] in ACTIVE:
                            _close_interrupted(store, experiment, latest, stop, stopped)
                        elif latest["status"] in {"executed", "completed"} and not (latest.get("finalized") and latest.get("cleanup_confirmed")):
                            store.update("attempt", attempt_id, status="unknown", cleanup_error="Worker stopped before confirming cleanup", local_stop_confirmed=stopped)
                        active = not stopped
                    if not active:
                        if isinstance(process, subprocess.Popen):
                            process.wait()
                        last = store.get("attempt", attempt_id)
                        if last["status"] in ACTIVE or (last["status"] == "completed" and not last.get("finalized")):
                            store.update("attempt", attempt_id, status="unknown", finished_at=time.time(), error="Worker exited before confirming execution")
                            last = store.get("attempt", attempt_id)
                        _adopt(store, store.get("trial", last["trial_id"]), last)
                        del processes[attempt_id]
                trials = store.list("trial", experiment_id)
                total_limit = execution["budget"]["max_tokens_total"]
                known_tokens, unknown_usage = 0, False
                if total_limit:
                    for t in trials:
                        for a in store.list("attempt", t["id"]):
                            for event in store.events(a["id"]):
                                if event["kind"] == "model_call":
                                    usage = event["data"].get("usage")
                                    if usage and usage.get("total_tokens") is not None:
                                        known_tokens += usage["total_tokens"]
                                    else:
                                        unknown_usage = True
                            if a["status"] not in ACTIVE and unconfirmed_calls(store, a["id"]):
                                unknown_usage = True
                exhausted = bool(total_limit and (known_tokens >= total_limit or unknown_usage))
                for trial in trials:
                    if len(processes) >= execution["concurrency"]:
                        break
                    if trial["status"] == "running" or trial["status"] == "completed":
                        continue
                    if experiment["cancel_requested"] or exhausted:
                        if trial["status"] in {"pending", "waiting_human"}:
                            store.update("trial", trial["id"], status="cancelled" if experiment["cancel_requested"] else "budget_exceeded")
                        continue
                    predecessors = [t for t in trials if t["sequence"] == trial["sequence"] and t["position"] < trial["position"]]
                    if any(t["status"] != "completed" for t in predecessors):
                        continue
                    previous = None
                    attempts = store.list("attempt", trial["id"])
                    if trial["status"] == "waiting_human":
                        human = [h for h in store.list("human", trial["id"]) if not h.get("consumed_at")]
                        if any(time.time() - h["requested_at"] >= execution["human_timeout_seconds"] for h in human if not h.get("responded_at")):
                            store.update("trial", trial["id"], status="timeout")
                            store.update("attempt", attempts[-1]["id"], status="timeout", finished_at=time.time(), error="Human response deadline expired")
                            continue
                        if not human or not all(h.get("responded_at") for h in human):
                            continue
                        previous = attempts[-1]
                        if "checkpoint_state" not in previous:
                            store.update("trial", trial["id"], status="unknown")
                            continue
                    elif trial["status"] == "infra_error":
                        failures = [a for a in attempts if a["status"] == "infra_error"]
                        if len(failures) > execution["max_infra_retries"]:
                            continue
                        previous = attempts[-1]
                        if time.time() - previous.get("finished_at", time.time()) < execution["retry_backoff_seconds"] * 2 ** (len(failures) - 1):
                            continue
                    elif trial["status"] == "executed":
                        previous = attempts[-1]
                        store.update("attempt", previous["id"], status="executed")
                        store.update("trial", trial["id"], status="running")
                        processes[previous["id"]] = _spawn(store, previous)
                        continue
                    elif trial["status"] != "pending":
                        continue
                    attempt = _new_attempt(store, experiment, trial, trials, previous)
                    processes[attempt["id"]] = _spawn(store, attempt)
                if not processes:
                    fresh = store.list("trial", experiment_id)
                    waiting = any(t["status"] == "waiting_human" for t in fresh)
                    retrying = any(t["status"] == "infra_error" and len([a for a in store.list("attempt", t["id"]) if a["status"] == "infra_error"]) <= execution["max_infra_retries"] for t in fresh)
                    ready = any(t["status"] == "pending" and all(p["status"] == "completed" for p in fresh if p["sequence"] == t["sequence"] and p["position"] < t["position"]) for t in fresh)
                    if not (waiting or retrying or ready) or experiment["cancel_requested"] or exhausted:
                        break
                time.sleep(0.05)
        except BaseException:
            # KeyboardInterrupt intentionally leaves a durable, recoverable ledger.
            for attempt_id, process in processes.items():
                attempt = store.get("attempt", attempt_id)
                live = live_process(attempt)
                stopped = terminate_tree(live) if live else True
                if attempt["status"] in ACTIVE:
                    _close_interrupted(store, experiment, attempt, "cancelled", stopped)
            store.update("experiment", experiment_id, status="interrupted")
            from .reporting import report
            report(store, experiment_id)
            raise
        fresh = store.list("trial", experiment_id)
        statuses = {t["status"] for t in fresh}
        final = "completed" if statuses == {"completed"} else "cancelled" if experiment["cancel_requested"] else "needs_attention" if statuses & {"unknown", "waiting_human", "pending", "executed", "scoring_error"} else "finished_with_errors"
        store.update("experiment", experiment_id, status=final, finished_at=time.time(), budget_exhausted=exhausted)
        from .reporting import report
        snapshot = report(store, experiment_id)
        store.update("experiment", experiment_id, latest_report=snapshot["id"])
        return store.get("experiment", experiment_id)
