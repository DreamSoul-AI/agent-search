"""Run complete upstream evaluations without decomposing their task protocol.

The upstream evaluator owns samples, sandboxes, scoring and aggregation. A
durable native run owns one variant, and its completed evidence is imported
idempotently into the same Trial/Attempt ledger used by custom benchmarks.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
from filelock import FileLock

from . import __version__
from .config import ExperimentConfig
from .storage import Store, canonical, digest, identity, redact


def _environment():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    env["PYTHON_DOTENV_DISABLED"] = "1"
    return env


def _command(config, operation, request, output):
    executable = config["benchmark"].get("python") or sys.executable
    return [executable, "-m", "agentexp.native_worker", operation, str(request), str(output)]


def _write_private(path, value):
    # Execution inputs must not be redacted: changed task text is changed science.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(canonical(value), encoding="utf-8")
    temporary.replace(path)


def probe(config: dict, operation="check") -> dict:
    with tempfile.TemporaryDirectory(prefix="agentexp-check-") as temporary:
        directory = Path(temporary)
        request, output = directory / "request.json", directory / "response.json"
        _write_private(request, {"config": config})
        result = subprocess.run(_command(config, operation, request, output), env=_environment(),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", errors="replace", timeout=120,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if output.exists():
            response = json.loads(output.read_text(encoding="utf-8"))
            if response.get("error"):
                raise ValueError(response["error"])
            return response
        raise ValueError(f"Native backend could not start (exit {result.returncode}): {result.stderr[-3000:]}")


def validate(config: ExperimentConfig) -> dict:
    errors, warnings = [], []
    if config.benchmark.split != "evaluation":
        errors.append("For native benchmarks configure the split through the upstream benchmark.parameters/options; benchmark.split is only used by custom plugins.")
    if config.shared.state_policy != "isolated_per_trial":
        errors.append("Native benchmark protocols currently require isolated_per_trial; cross-task state must not silently change their evaluation protocol.")
    if config.execution.human_intervention != "forbid":
        errors.append("Native evaluators do not implement the framework's human-wait checkpoints; use forbid.")
    if config.execution.max_infra_retries:
        errors.append("Native evaluation retries must follow the upstream protocol; framework max_infra_retries must be 0.")
    if config.requirements.hard_limits:
        errors.append("Native sandbox termination cannot be guaranteed by killing a local worker; hard_limits must be empty. Native time limits remain configurable.")
    if "tools" in config.requirements.controlled_variables:
        errors.append("Native tasks own their tools; identical native task/solver settings are recorded, but shared.tools cannot override every upstream agent.")
    if config.shared.tools.allowed:
        errors.append("For native evaluations select tools through the native task/solver configuration, not shared.tools.allowed.")
    if config.execution.budget.max_tokens_total is not None:
        errors.append("A total framework token budget cannot be enforced inside an upstream batch. Configure upstream limits or omit max_tokens_total.")
    if config.benchmark.backend == "evalscope" and config.execution.budget.max_tokens_per_trial is not None:
        errors.append("Use EvalScope's native agent/generation limits; max_tokens_per_trial is not a portable EvalScope control.")
    from .planning import plugin_identity
    from .plugins import create
    versions = {"metrics": {}}
    for setting in config.metrics:
        try:
            versions["metrics"][setting.plugin] = plugin_identity(create("metrics", setting))
        except (ValueError, ImportError) as exc:
            errors.append(str(exc))
    description = {}
    if not errors:
        try:
            description = probe(config.model_dump(mode="json"))
            errors.extend(description.get("errors", []))
            warnings.extend(description.get("warnings", []))
            for variant in config.variants:
                caps = description.get("capabilities", {}).get(variant.id, {})
                missing = set(config.requirements.controlled_variables) - set(caps.get("controls", []))
                if missing:
                    errors.append(f"{variant.id}: native backend cannot guarantee required controls {sorted(missing)}")
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            errors.append(str(exc))
    versions["backend"] = description.get("versions", {})
    warnings.extend([
        "The upstream evaluator owns task preparation, sample concurrency, scoring and official aggregates.",
        "Sample counts and task snapshots are recorded from actual upstream logs; validation does not run a model or pre-download every dataset.",
        "Interrupted external environments may require reconciliation; resume never silently reruns a started native job.",
    ])
    if not config.shared.model.prices:
        warnings.append("Model cost is unavailable without configured prices; environment/tool invoices are not automatically measured.")
    return {"status": "not_runnable" if errors else "runnable_with_limits", "errors": errors,
            "warnings": warnings, "tasks": [], "task_count": None, "versions": versions,
            "protocol": f"{config.benchmark.backend}:{config.benchmark.plugin}",
            "capabilities": description.get("capabilities", {})}


def plan(store: Store, config: ExperimentConfig) -> dict:
    from .planning import framework_source
    checked = validate(config)
    if checked["errors"]:
        raise ValueError("Experiment cannot run:\n" + "\n".join(checked["errors"]))
    experiment_id = identity("exp")
    experiment = {"id": experiment_id, "name": config.name, "status": "planned", "created_at": time.time(),
                  "config": config.model_dump(mode="json"), "tasks": [], "task_digest": None,
                  "protocol": checked["protocol"], "versions": checked["versions"],
                  "capabilities": checked["capabilities"], "limitations": checked["warnings"],
                  "framework_version": __version__, "framework_source_sha256": framework_source(),
                  "engine_version": checked["versions"]["backend"], "python": sys.version,
                  "host": {"system": platform.platform(), "machine": platform.machine()},
                  "cancel_requested": False, "native_results": {},
                  "planning_scope": "Complete native evaluations; samples are discovered by the upstream evaluator."}
    records = [("experiment", experiment_id, None, canonical(experiment))]
    for variant in config.variants:
        run_id = identity("native")
        record = {"id": run_id, "experiment_id": experiment_id,
                  "variant_id": variant.id, "status": "pending", "created_at": time.time()}
        records.append(("native_run", run_id, experiment_id, canonical(record)))
    with store.connection() as connection:
        connection.executemany("INSERT INTO records VALUES(?,?,?,?)", records)
    return experiment


def _launch(store, experiment, run):
    directory = store.directory(experiment["id"]) / "native" / run["id"]
    directory.mkdir(parents=True, exist_ok=True)
    variant = next(v for v in experiment["config"]["variants"] if v["id"] == run["variant_id"])
    request, output = directory / "request.json", directory / "result.json"
    _write_private(request, {"config": experiment["config"], "variant": variant,
                            "experiment_id": experiment["id"], "native_run_id": run["id"]})
    # Persist intent before spawning. A crash in this gap is intentionally
    # ambiguous and cannot trigger an automatic duplicate external execution.
    store.update("native_run", run["id"], status="starting", directory=str(directory), started_at=time.time())
    with (directory / "worker.log").open("ab") as log:
        process = subprocess.Popen(_command(experiment["config"], "run", request, output),
                    cwd=directory, env=_environment(), stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    start_new_session=os.name != "nt")
    try:
        created = psutil.Process(process.pid).create_time()
    except psutil.NoSuchProcess:
        created = 0
    store.update("native_run", run["id"], status="running", pid=process.pid, pid_created_at=created)
    return process


def _import_result(store, experiment, run, result):
    samples = result.get("samples", [])
    keys = [(str(s["task_id"]), int(s.get("repetition", 0))) for s in samples]
    if len(keys) != len(set(keys)):
        raise ValueError("Native backend returned duplicate task/epoch identities; evidence cannot be paired safely.")
    tasks = {t["id"]: t for t in experiment.get("tasks", [])}
    records, events = [], []
    for position, sample in enumerate(samples):
        task_id, repetition = str(sample["task_id"]), int(sample.get("repetition", 0))
        trial_id = "trial_" + digest([experiment["id"], run["variant_id"], task_id, repetition])[:20]
        attempt_id = "attempt_" + digest([run["id"], task_id, repetition])[:20]
        status = sample.get("status", "error")
        if status not in {"completed", "error", "timeout", "cancelled", "unknown", "scoring_error", "budget_exceeded"}:
            status = "error"
        snapshot = sample.get("task_snapshot", {"input": sample.get("input", "")})
        task = {"id": task_id, "snapshot": snapshot, "sequence": "default", "position": position}
        if task_id in tasks and tasks[task_id].get("snapshot") != snapshot:
            raise ValueError(f"Native task {task_id!r} changed between variants; results cannot be paired.")
        tasks.setdefault(task_id, task)
        trial = {"id": trial_id, "experiment_id": experiment["id"], "task_id": task_id,
                 "variant_id": run["variant_id"], "repetition": repetition, "position": position,
                 "sequence": trial_id, "status": status, "selected_attempt": attempt_id,
                 "started_at": sample.get("started_at"), "finished_at": sample.get("finished_at")}
        attempt = {"id": attempt_id, "experiment_id": experiment["id"], "trial_id": trial_id,
                   "number": 1, "status": status, "started_at": sample.get("started_at"),
                   "finished_at": sample.get("finished_at"), "result": {"output": sample.get("output", ""), "state": sample.get("state", {})},
                   "score": sample.get("score"), "native": sample.get("native", {}),
                   "native_run_id": run["id"], "error": sample.get("error"), "finalized": True,
                   "native_result_confirmed": status != "unknown", "runtime_seconds": sample.get("runtime_seconds"),
                   "cleanup_confirmed": result.get("status") == "completed",
                   "conditions_valid": sample.get("conditions_valid", True),
                   "control_errors": sample.get("control_errors", []),
                   "inspect_runs": [sample["native"]] if sample.get("native", {}).get("log") else []}
        if "model" in experiment.get("config", {}).get("requirements", {}).get("controlled_variables", []):
            fallbacks = [event["data"] for event in sample.get("events", [])
                         if event["kind"] == "model_call" and event.get("data", {}).get("fallback")]
            if fallbacks:
                attempt["conditions_valid"] = False
                attempt["control_errors"] += [{"control": "model", "reason": "Native evaluator reported a model fallback",
                                               "call_id": call.get("call_id"), "fallback": call["fallback"]} for call in fallbacks]
        records.extend([("trial", trial_id, experiment["id"], canonical(trial)),
                        ("attempt", attempt_id, trial_id, canonical(attempt))])
        for index, event in enumerate(sample.get("events", [])):
            events.append((attempt_id, time.time(), event["kind"], event.get("source", "native"),
                           canonical(redact(event.get("data", {}))), "event_" + digest([attempt_id, index, event])))
    native_results = dict(experiment.get("native_results", {}))
    native_results[run["variant_id"]] = {"official": result.get("official"), "artifacts": result.get("artifacts", []),
             "provenance": result.get("provenance", {}), "status": result.get("status"), "error": result.get("error"),
             "planned_samples": result.get("planned_samples")}
    limitations = list(dict.fromkeys(experiment.get("limitations", []) + result.get("limitations", [])))
    capabilities = dict(experiment.get("capabilities", {}))
    if result.get("capabilities"):
        caps = result["capabilities"]
        capabilities[run["variant_id"]] = caps.get(run["variant_id"], caps)
    # Native execution is sample-isolated. Arrival order (concurrency, epochs,
    # variant completion) must not make identical task sets incomparable.
    manifest = [dict(tasks[key], position=index) for index, key in enumerate(sorted(tasks))]
    # A rejected or interrupted import must not leave a partly accepted batch.
    # Read mutable headers under the write lock to preserve a concurrent cancel.
    with store.connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        for kind, record_id, changes in [
            ("experiment", experiment["id"], dict(tasks=manifest, task_digest=digest(manifest),
                native_results=native_results, limitations=limitations, capabilities=capabilities)),
            ("native_run", run["id"], dict(status="completed" if result.get("status") == "completed" else "error",
                finished_at=time.time(), imported=True, result_digest=digest(result), error=result.get("error"),
                planned_samples=result.get("planned_samples"), observed_samples=len(samples))),
        ]:
            row = connection.execute("SELECT parent,payload FROM records WHERE kind=? AND id=?", (kind, record_id)).fetchone()
            value = json.loads(row["payload"])
            value.update(changes)
            records.append((kind, record_id, row["parent"], canonical(value)))
        connection.executemany("INSERT INTO records VALUES(?,?,?,?) ON CONFLICT(kind,id) DO UPDATE SET payload=excluded.payload, parent=excluded.parent", records)
        connection.executemany("INSERT OR IGNORE INTO events(attempt_id,time,kind,source,data,event_id) VALUES(?,?,?,?,?,?)", events)


def resume(store: Store, experiment_id: str):
    from .planning import framework_source
    from .runner import live_process, terminate_tree
    from .reporting import report
    with FileLock(str(store.directory(experiment_id) / "runner.lock"), timeout=0):
        experiment = store.get("experiment", experiment_id)
        runs = store.list("native_run", experiment_id)
        if experiment.get("finished_at") and all(r["status"] in {"completed", "error", "cancelled", "unknown"} for r in runs):
            result = report(store, experiment_id)
            return store.update("experiment", experiment_id, latest_report=result["id"])
        # A finished evaluation may always be reported again without loading
        # its provider or dataset. This also recovers a failed final export.
        if any(r["status"] == "pending" for r in runs) and not experiment.get("cancel_requested"):
            if experiment.get("framework_source_sha256") != framework_source():
                raise ValueError("Framework implementation changed since planning; create a new experiment.")
            checked = probe(experiment["config"])
            if checked.get("errors"):
                raise ValueError("\n".join(checked["errors"]))
            if checked.get("versions", {}) != experiment["versions"]["backend"]:
                raise ValueError("Native backend or task implementation changed since planning; create a new experiment.")
        store.update("experiment", experiment_id, status="running", started_at=experiment.get("started_at", time.time()))
        owned = {}
        try:
            while True:
                experiment = store.get("experiment", experiment_id)
                active = False
                for run in store.list("native_run", experiment_id):
                    if run["status"] in {"completed", "error", "cancelled", "unknown"}:
                        continue
                    if run["status"] == "pending":
                        if experiment.get("cancel_requested"):
                            store.update("native_run", run["id"], status="cancelled", finished_at=time.time())
                            continue
                        # Each provider owns sample concurrency. Running variants
                        # serially avoids accidentally multiplying that setting.
                        if any(r["status"] in {"starting", "running"} for r in store.list("native_run", experiment_id)):
                            continue
                        owned[run["id"]] = _launch(store, experiment, run)
                        active = True
                        continue
                    child = owned.get(run["id"])
                    process = None if child is not None and child.poll() is not None else live_process(run)
                    if process is not None:
                        try:
                            if process.status() == psutil.STATUS_ZOMBIE:
                                process = None
                        except psutil.NoSuchProcess:
                            process = None
                    if process is not None:
                        active = True
                        if experiment.get("cancel_requested"):
                            stopped = terminate_tree(process)
                            store.update("native_run", run["id"], status="unknown", local_stop_confirmed=stopped,
                                finished_at=time.time(), error="Cancelled local worker; upstream environment outcome requires reconciliation.")
                        continue
                    if run["id"] in owned:
                        owned.pop(run["id"]).wait()
                    result_path = Path(run["directory"]) / "result.json"
                    if result_path.exists():
                        _import_result(store, store.get("experiment", experiment_id), run,
                                       json.loads(result_path.read_text(encoding="utf-8")))
                    else:
                        store.update("native_run", run["id"], status="unknown", finished_at=time.time(),
                                     error="Worker exited without a durable result; inspect the native logs before rerunning.")
                runs = store.list("native_run", experiment_id)
                if not any(r["status"] in {"pending", "starting", "running"} for r in runs):
                    break
                time.sleep(0.1 if active else 0.02)
        except BaseException:
            # Never orphan a worker silently. Native logs remain in its directory.
            for run in store.list("native_run", experiment_id):
                if run["status"] in {"starting", "running"}:
                    process = live_process(run)
                    stopped = terminate_tree(process) if process else True
                    store.update("native_run", run["id"], status="unknown", local_stop_confirmed=stopped,
                                 error="Scheduler interrupted; upstream execution requires reconciliation.")
            store.update("experiment", experiment_id, status="needs_attention")
            raise
        statuses = {r["status"] for r in runs}
        status = "needs_attention" if "unknown" in statuses else "cancelled" if "cancelled" in statuses else "finished_with_errors" if "error" in statuses else "completed"
        store.update("experiment", experiment_id, status=status, finished_at=time.time())
        result = report(store, experiment_id)
        return store.update("experiment", experiment_id, latest_report=result["id"])
