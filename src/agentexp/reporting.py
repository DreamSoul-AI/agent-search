"""Immutable evidence snapshots and descriptive, condition-aware comparisons."""
from __future__ import annotations

import itertools
import hashlib
import json
import random
import statistics
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from .contracts import MetricSpec
from .metrics import HumanIntervention, _number
from .planning import plugin_identity
from .plugins import create
from .storage import Store, canonical, digest, identity, redact


def _snapshot(store: Store, experiment_id: str) -> dict:
    # A single SQLite read transaction prevents mixing before/after commit data.
    with store.connection() as c:
        c.execute("BEGIN")
        row = c.execute("SELECT payload FROM records WHERE kind='experiment' AND id=?", (experiment_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown experiment: {experiment_id}")
        experiment = json.loads(row[0])
        trials = [json.loads(r[0]) for r in c.execute("SELECT payload FROM records WHERE kind='trial' AND parent=? ORDER BY rowid", (experiment_id,))]
        attempts = [json.loads(r[0]) for r in c.execute("SELECT payload FROM records WHERE kind='attempt' AND parent IN (SELECT id FROM records WHERE kind='trial' AND parent=?) ORDER BY rowid", (experiment_id,))]
        by_id = {a["id"]: a for a in attempts}
        for attempt in attempts:
            attempt["events"] = []
        for row in c.execute("SELECT * FROM events WHERE attempt_id IN (SELECT id FROM records WHERE kind='attempt' AND parent IN (SELECT id FROM records WHERE kind='trial' AND parent=?)) ORDER BY seq", (experiment_id,)):
            if row["attempt_id"] in by_id:
                by_id[row["attempt_id"]]["events"].append(dict(row) | {"data": json.loads(row["data"])})
        humans = [json.loads(r[0]) for r in c.execute("SELECT payload FROM records WHERE kind='human' AND parent IN (SELECT id FROM records WHERE kind='trial' AND parent=?) ORDER BY rowid", (experiment_id,))]
        native_runs = [json.loads(r[0]) for r in c.execute("SELECT payload FROM records WHERE kind='native_run' AND parent=? ORDER BY rowid", (experiment_id,))]
        return {"experiment": experiment, "trials": trials, "attempts": attempts, "humans": humans,
                "native_runs": native_runs, "as_of": time.time()}


def _metric_configs(config: dict, metrics) -> list[dict]:
    source = list(config.get("metrics", [])) + list(metrics or [])
    merged = {}
    for item in source:
        definition = item.model_dump() if hasattr(item, "model_dump") else dict(item)
        merged[definition["plugin"]] = merged.get(definition["plugin"], {}) | definition
    return list(merged.values())


def _implementation(plugin) -> dict:
    try:
        return plugin_identity(plugin)
    except (OSError, TypeError):
        return {"class": f"{type(plugin).__module__}:{type(plugin).__qualname__}", "source_sha256": None}


class _UnavailableMetric:
    """Retain failed metric requests without losing an otherwise valid report."""
    def __init__(self, definition: dict, reason: str):
        self.reason = reason
        self.spec = MetricSpec(definition["plugin"], definition.get("version") or "unavailable", frozenset(), "unknown", aggregation="none", output_type="unknown")

    def compute(self, evidence: dict) -> dict:
        return {"value": None, "status": "unavailable", "reason": self.reason}


def _counts(trials: list[dict], attempts: list[dict]) -> dict:
    started = {a["trial_id"] for a in attempts}
    by_id = {a["id"]: a for a in attempts}
    retries, continuations = 0, 0
    preceding: dict[str, dict] = {}
    for attempt in attempts:
        previous = by_id.get(attempt.get("previous_attempt")) or preceding.get(attempt["trial_id"])
        if previous:
            retries += previous.get("status") == "infra_error"
            continuations += previous.get("status") == "waiting_human"
        preceding[attempt["trial_id"]] = attempt
    scored = sum(_number(((by_id.get(t.get("selected_attempt")) or {}).get("score") or {}).get("value")) for t in trials)
    statuses = [t.get("status", "pending") for t in trials]
    return {"planned": len(trials), "started": len(started), "scored": scored,
            "score_coverage": scored / len(trials) if trials else None,
            "failed": sum(s in {"error", "infra_error", "scoring_error", "forbidden_human", "budget_exceeded"} for s in statuses),
            "timed_out": statuses.count("timeout"), "cancelled": statuses.count("cancelled"),
            "unknown": statuses.count("unknown"), "waiting_human": statuses.count("waiting_human"),
            "pending": sum(s in {"pending", "waiting", "preparing", "running", "executed", "scoring", "blocked"} for s in statuses),
            "attempts": len(attempts), "retries": retries, "human_continuations": continuations,
            "additional_attempts": max(0, len(attempts) - len(started))}


def _native_counts(counts: dict, runs: list[dict]) -> dict:
    planned = [r.get("planned_samples") for r in runs]
    total = sum(planned) if planned and all(type(n) is int and n >= 0 for n in planned) else None
    return {**counts, "observed": counts["planned"], "planned": total,
            "score_coverage": counts["scored"] / total if total else None,
            "planning_status": "known" if total is not None else "unavailable",
            "native_runs": {status: sum(r["status"] == status for r in runs)
                            for status in sorted({r["status"] for r in runs})}}


def _aggregate(values: list[dict], spec) -> dict:
    numbers = [v["value"] for v in values if _number(v.get("value"))]
    available = sum(v.get("status") == "available" for v in values)
    value = None
    if numbers:
        if spec.aggregation == "sum":
            value = sum(numbers)
        elif spec.aggregation == "mean":
            value = statistics.mean(numbers)
        elif spec.aggregation == "min":
            value = min(numbers)
        elif spec.aggregation == "max":
            value = max(numbers)
    return {"value": value, "aggregation": spec.aggregation,
            "status": "available" if available == len(values) and values else "partial" if numbers else "unavailable",
            "available_trials": available, "total_trials": len(values), "unit": spec.unit,
            "scope": "observed values only; missing values are excluded, never imputed as zero",
            **({"reason": "No scalar aggregate; consult the per-trial metric outputs."} if not numbers or spec.aggregation not in {"sum", "mean", "min", "max"} else {})}


def _assistance(row: dict) -> bool | None:
    return row["assisted"] if row.get("assistance_status", "available") == "available" else None


def _performance(rows: list[dict], assisted: bool | None) -> dict:
    group = [r for r in rows if _assistance(r) == assisted and r["measurement_valid"]]
    scores = [r["metrics"]["benchmark_score"]["value"] for r in group if _number(r["metrics"].get("benchmark_score", {}).get("value"))]
    return {"scored_trials": len(scores), "mean_of_available_scores": statistics.mean(scores) if scores else None}


def _unit_scores(rows: list[dict], stateful: bool, assisted: bool | None) -> dict[str, float]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        # Repeats of the same static task do not count as new independent tasks.
        # Inherited state is clustered by the entire sequence and its replicate.
        key = canonical([row["sequence"], row["repetition"]]) if stateful else row["task_id"]
        grouped.setdefault(key, []).append(row)
    result = {}
    for key, group in grouped.items():
        assistance = {_assistance(row) for row in group}
        group_assisted = True if True in assistance else None if None in assistance else False
        if group_assisted != assisted or any(not r["measurement_valid"] or not r.get("task_identity_available", True) or not _number(r["metrics"].get("benchmark_score", {}).get("value")) for r in group):
            continue
        result[key] = statistics.mean(row["metrics"]["benchmark_score"]["value"] for row in group)
    return result


def _paired(left: list[dict], right: list[dict], stateful: bool, assisted: bool | None) -> dict:
    a, b = _unit_scores(left, stateful, assisted), _unit_scores(right, stateful, assisted)
    keys = sorted(a.keys() & b.keys())
    differences = [b[key] - a[key] for key in keys]
    interval = None
    if len(differences) >= 2:
        rng = random.Random(42)
        means = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(2000))
        interval = [means[int(0.025 * (len(means) - 1))], means[int(0.975 * (len(means) - 1))]]
    return {"assisted": assisted, "paired_units": len(keys), "left_units": len(a), "right_units": len(b),
            "unit": "sequence replicate" if stateful else "task (repetitions averaged)",
            "difference_right_minus_left": statistics.mean(differences) if differences else None,
            "paired_bootstrap_95_interval": interval,
            "bootstrap_seed": 42, "bootstrap_resamples": 2000 if interval else 0,
            "limitations": ["Descriptive paired mean of observed scores; not a replacement for the benchmark's official aggregate.",
                            "Only matched, sufficiently observed units in the same assistance group are included; missing outcomes can bias comparisons.",
                            "Bootstrap assumes independent units; the interval does not establish a causal or stable benefit."] + (["Human intervention is unobserved in this group; these scores cannot establish unassisted performance."] if assisted is None else []) + (["Fewer than two paired units: insufficient evidence for an uncertainty interval."] if interval is None else [])}


def _variant_conditions(config: dict, variant_id: str) -> dict:
    return next((v for v in config.get("variants", []) if v["id"] == variant_id), {})


def _comparisons(variants: dict, rows: list[dict], config: dict) -> list[dict]:
    result = []
    stateful = config.get("shared", {}).get("state_policy") == "inherit_per_sequence"
    for left, right in itertools.combinations(variants, 2):
        conditions_a, conditions_b = _variant_conditions(config, left), _variant_conditions(config, right)
        varying = [field for field in ("agent", "initial_state", "state_provenance") if conditions_a.get(field) != conditions_b.get(field)]
        result.append({"left": left, "right": right, "varying_conditions": varying,
                       "groups": [_paired([r for r in rows if r["variant_id"] == left], [r for r in rows if r["variant_id"] == right], stateful, assisted) for assisted in (False, True, None)]})
    return result


def _file_evidence(location: str) -> dict:
    try:
        path = Path(location)
        before = path.stat()
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            return {"sha256": hasher.hexdigest(), "bytes": after.st_size, "artifact_status": "available"}
        return {"artifact_status": "changed_during_snapshot"}
    except OSError:
        return {"artifact_status": "unavailable"}


def _artifact_index(attempts: list[dict], files: dict | None = None) -> list[dict]:
    files = {} if files is None else files
    result = []
    for attempt in attempts:
        logs = []
        for mapping in attempt.get("inspect_runs", []):
            entry = dict(mapping)
            location = mapping.get("log")
            if location:
                if location not in files:
                    files[location] = _file_evidence(location)
                entry.update(files[location])
            logs.append(entry)
        result.append({"trial_id": attempt["trial_id"], "attempt_id": attempt["id"], "status": attempt.get("status"),
                       "event_ids": [e.get("event_id", e.get("seq")) for e in attempt.get("events", [])],
                       "inspect_runs": logs, "native_run_id": attempt.get("native_run_id"),
                       "native": attempt.get("native"), "error": attempt.get("error")})
    return result


def _native_artifacts(results: dict, files: dict) -> list[dict]:
    index = []
    for variant, result in results.items():
        for artifact in result.get("artifacts", []):
            entry = {"variant_id": variant, **artifact}
            location = artifact.get("path")
            if location:
                if location not in files:
                    files[location] = _file_evidence(location)
                entry.update(files[location])
            index.append(entry)
    return index


def _build(snapshot: dict, metrics=None) -> dict:
    experiment = snapshot["experiment"]
    config = experiment["config"]
    metrics = list(metrics or [])
    explicit_metrics = {m.plugin if hasattr(m, "plugin") else m["plugin"] for m in metrics}
    metric_configs = _metric_configs(config, metrics)
    if not any(m["plugin"] == "benchmark_score" for m in metric_configs):
        metric_configs.insert(0, {"plugin": "benchmark_score", "required": True})
    plugins = []
    expected_metrics = experiment.get("versions", {}).get("metrics", {})
    for definition in metric_configs:
        name = definition["plugin"]
        try:
            plugin = create("metrics", definition)
        except Exception as error:
            plugin = _UnavailableMetric(definition, f"{type(error).__name__}: {error}")
        if not isinstance(plugin, _UnavailableMetric) and name not in explicit_metrics and name in expected_metrics and plugin_identity(plugin) != expected_metrics[name]:
            reason = f"Metric implementation changed since planning: {name}. Request an explicit post-hoc metric override to create a new, versioned report."
            if definition.get("required", True):
                raise ValueError(reason)
            plugin = _UnavailableMetric(definition, reason)
        plugins.append((definition, plugin))
    by_id = {a["id"]: a for a in snapshot["attempts"]}
    task_by_id = {task["id"]: task for task in experiment.get("tasks", [])}
    rows = []
    trial_evidence = {}
    for trial in snapshot["trials"]:
        attempts = [a for a in snapshot["attempts"] if a["trial_id"] == trial["id"]]
        selected = by_id.get(trial.get("selected_attempt"))
        evidence = {"trial": trial, "attempts": attempts, "selected_attempt": selected, "config": config,
                    "score": (selected or {}).get("score"), "as_of": snapshot["as_of"],
                    "humans": [h for h in snapshot.get("humans", []) if h["trial_id"] == trial["id"]],
                    "capabilities": experiment.get("capabilities", {}).get(trial["variant_id"], {})}
        trial_evidence[trial["id"]] = evidence
        values = {}
        invalid = []
        control_errors = [error for a in attempts if a.get("conditions_valid") is False for error in a.get("control_errors", ["Required model control was not maintained."])]
        if any(a.get("conditions_valid") is False for a in attempts):
            invalid.append("controlled:model")
        for definition, plugin in plugins:
            try:
                value = plugin.compute(deepcopy(evidence))
                if not isinstance(value, dict) or value.get("status") not in {"available", "partial", "unavailable"} or "value" not in value:
                    raise ValueError("metric must return value and status (available, partial, unavailable)")
                canonical(value)  # rejects non-JSON output and NaN before storage
            except Exception as exc:
                value = {"value": None, "status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
            values[definition["plugin"]] = value
            if definition.get("required", True) and value["status"] != "available":
                invalid.append(definition["plugin"])
        human = HumanIntervention().compute(evidence)
        task_snapshot = task_by_id.get(trial["task_id"], {}).get("snapshot", {})
        local_data = experiment.get("versions", {}).get("backend", {}).get("benchmark", {}).get("local_data")
        task_identity_available = not task_snapshot.get("input_status") or bool(local_data)
        rows.append({"trial_id": trial["id"], "task_id": trial["task_id"], "variant_id": trial["variant_id"],
                     "repetition": trial.get("repetition", 0), "sequence": task_by_id.get(trial["task_id"], {}).get("sequence", "default"),
                     "execution_sequence": trial.get("sequence"),
                     "position": trial.get("position", 0), "status": trial.get("status"), "selected_attempt": trial.get("selected_attempt"),
                     "assisted": human.get("assisted", False), "assistance_status": human.get("status", "unavailable"), "metrics": values, "measurement_valid": not invalid,
                     "task_identity_available": task_identity_available,
                     "missing_required_metrics": invalid, "control_errors": control_errors})
    if config.get("shared", {}).get("state_policy") == "inherit_per_sequence":
        chains: dict[tuple, list[dict]] = {}
        for row in rows:
            chains.setdefault((row["variant_id"], row["sequence"], row["repetition"]), []).append(row)
        for chain in chains.values():
            inherited_assistance = False
            inherited_control_failure = False
            for row in sorted(chain, key=lambda r: r["position"]):
                inherited_assistance = inherited_assistance or row["assisted"]
                row["assisted"] = inherited_assistance and bool(trial_evidence[row["trial_id"]]["attempts"])
                if inherited_control_failure and trial_evidence[row["trial_id"]]["attempts"]:
                    row["measurement_valid"] = False
                    row["missing_required_metrics"].append("inherited_control")
                inherited_control_failure = inherited_control_failure or any(a.get("conditions_valid") is False for a in trial_evidence[row["trial_id"]]["attempts"])
    native_backend = config["benchmark"].get("backend", "plugin") != "plugin"
    try:
        if native_backend:
            raise ValueError("Official aggregates are imported unchanged from the native evaluator.")
        benchmark = create("benchmarks", config["benchmark"])
        expected_benchmark = experiment.get("versions", {}).get("benchmark")
        if expected_benchmark and plugin_identity(benchmark) != expected_benchmark:
            raise ValueError("Benchmark implementation changed since planning; original per-trial scores are retained but the current aggregate cannot represent the frozen protocol.")
        aggregate = getattr(benchmark, "aggregate", None)
        aggregate_error = None
    except Exception as error:
        aggregate = None
        aggregate_error = f"{type(error).__name__}: {error}"
    variants = {}
    for variant in config.get("variants", []):
        variant_rows = [r for r in rows if r["variant_id"] == variant["id"]]
        trials = [t for t in snapshot["trials"] if t["variant_id"] == variant["id"]]
        trial_ids = {t["id"] for t in trials}
        counts = _counts(trials, [a for a in snapshot["attempts"] if a["trial_id"] in trial_ids])
        if native_backend:
            counts = _native_counts(counts, [r for r in snapshot.get("native_runs", []) if r["variant_id"] == variant["id"]])
        assisted = sum(r["assisted"] and bool(trial_evidence[r["trial_id"]]["attempts"]) for r in variant_rows)
        official = {"value": None, "status": "unavailable", "reason": aggregate_error or "Benchmark does not declare an aggregate function."}
        native_result = experiment.get("native_results", {}).get(variant["id"], {})
        if native_backend and native_result.get("official") is not None:
            official = {"status": "available", "result": native_result["official"],
                        "source": config["benchmark"]["backend"]}
        if aggregate is not None:
            try:
                result = aggregate(deepcopy([trial_evidence[t["id"]] for t in trials]))
                if not isinstance(result, dict):
                    raise TypeError("benchmark.aggregate must return a JSON dictionary")
                canonical(result)
                official = {"status": "available", "result": result}
            except Exception as error:
                official = {"value": None, "status": "unavailable", "reason": f"{type(error).__name__}: {error}"}
        official["comparison_valid"] = bool(variant_rows) and all(row["measurement_valid"] and row["task_identity_available"] for row in variant_rows)
        variants[variant["id"]] = {"conditions": variant, "counts": counts, "official_aggregate": official,
                                  "metrics": {definition["plugin"]: _aggregate([r["metrics"][definition["plugin"]] for r in variant_rows], plugin.spec) for definition, plugin in plugins},
                                  "performance": {"unassisted": _performance(variant_rows, False), "assisted": _performance(variant_rows, True), "assistance_unknown": _performance(variant_rows, None)},
                                  "assisted_started_trial_rate": assisted / counts["started"] if counts["started"] and all(r.get("assistance_status") == "available" for r in variant_rows if trial_evidence[r["trial_id"]]["attempts"]) else None,
                                  "invalid_measurement_trials": sum(not r["measurement_valid"] for r in variant_rows)}
    starts = [a["started_at"] for a in snapshot["attempts"] if _number(a.get("started_at"))]
    if native_backend and _number(experiment.get("started_at")):
        starts = [experiment["started_at"]]
    finished = experiment.get("finished_at")
    counts = _counts(snapshot["trials"], snapshot["attempts"])
    if native_backend:
        counts = _native_counts(counts, snapshot.get("native_runs", []))
    files = {}
    evidence_index = _artifact_index(snapshot["attempts"], files)
    native_artifacts = _native_artifacts(experiment.get("native_results", {}), files)
    return {"schema_version": 1, "experiment_id": experiment["id"], "experiment_status": experiment.get("status"),
            "created_at": snapshot["as_of"], "config": config, "config_hash": digest(config),
            "versions": experiment.get("versions", {}), "framework_version": experiment.get("framework_version"),
            "engine_version": experiment.get("engine_version"), "protocol": experiment.get("protocol"),
            "host": experiment.get("host"), "python": experiment.get("python"),
            "task_digest": digest(experiment.get("tasks", [])), "evidence_hash": digest(snapshot),
            "metric_definitions": [{"plugin": m["plugin"], "required": m.get("required", True), "parameters": m.get("parameters", {}), "requested_version": m.get("version"), "requested_implementation": expected_metrics.get(m["plugin"]), "implementation": None if isinstance(p, _UnavailableMetric) else _implementation(p), **({"load_error": p.reason} if isinstance(p, _UnavailableMetric) else {}), **(asdict(p.spec) | {"requires": sorted(p.spec.requires)})} for m, p in plugins],
            "counts": counts, "variants": variants, "trial_metrics": rows,
            "native_runs": snapshot.get("native_runs", []), "native_results": experiment.get("native_results", {}),
            "planning_scope": experiment.get("planning_scope", "Frozen task manifest"),
            "comparisons": _comparisons(variants, rows, config), "evidence_index": evidence_index,
            "native_artifact_index": native_artifacts,
            "experiment_wall_seconds": max(0, (finished or snapshot["as_of"]) - min(starts)) if starts else None,
            "limitations": list(experiment.get("limitations", [])) + ["Score averages describe available per-trial scores; no missing score is silently replaced by zero.",
                            "Model cost is an estimate from configured prices; whole-experiment cost is not measured completely.",
                            "Trace completeness depends on adapter-declared observability; external services can be nondeterministic.",
                            "Recorded structured secret fields are redacted; free-form plugin output may require plugin-specific redaction."],
            "evidence": snapshot}


def _cell(value) -> str:
    if value is None:
        return "unavailable"
    return str(round(value, 6)) if isinstance(value, float) else str(value).replace("|", "\\|").replace("\n", " ")


def _markdown(data: dict) -> str:
    counts = data["counts"]
    lines = [f"# Agent evaluation report: {data['config']['name']}", "", f"Experiment: `{data['experiment_id']}` · Report: `{data['id']}` · Status: `{data['experiment_status']}`", "",
             f"Evidence snapshot: `{data['evidence_hash']}`", "",
             f"Planned: {_cell(counts['planned'])}; started: {counts['started']}; scored: {counts['scored']}; score coverage: {_cell(counts['score_coverage'])}.",
             f"Failed: {counts['failed']}; timed out: {counts['timed_out']}; cancelled: {counts['cancelled']}; unknown: {counts['unknown']}; waiting for human: {counts['waiting_human']}; pending: {counts['pending']}; infrastructure retries: {counts['retries']}; human continuations: {counts['human_continuations']}; all additional attempts: {counts['additional_attempts']}.", "",
             f"Experiment wall time: {_cell(data['experiment_wall_seconds'])} seconds. Trial runtimes are not summed to derive this value.", "",
             "## Results", "", "| Variant | Unassisted scored / mean | Assisted scored / mean | Assistance unknown scored / mean | Tokens (all attempts) | Model cost (estimated) | Measurement-invalid trials |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, variant in data["variants"].items():
        unassisted, assisted = variant["performance"]["unassisted"], variant["performance"]["assisted"]
        unknown = variant["performance"]["assistance_unknown"]
        token, cost = variant["metrics"].get("token_usage", {}), variant["metrics"].get("cost", {})
        lines.append(f"| {_cell(name)} | {unassisted['scored_trials']} / {_cell(unassisted['mean_of_available_scores'])} | {assisted['scored_trials']} / {_cell(assisted['mean_of_available_scores'])} | {unknown['scored_trials']} / {_cell(unknown['mean_of_available_scores'])} | {_cell(token.get('value'))} ({token.get('status', 'not requested')}) | {_cell(cost.get('value'))} ({cost.get('status', 'not requested')}) | {variant['invalid_measurement_trials']} |")
    lines.extend(["", "Official aggregates are supplied by the benchmark plugin and keep its declared denominator:", ""])
    for name, variant in data["variants"].items():
        aggregate = variant["official_aggregate"]
        lines.append(f"- `{name}`: `{_cell(canonical(aggregate['result']))}`; all measurements eligible for comparison: {aggregate['comparison_valid']}." if aggregate["status"] == "available" else f"- `{name}`: unavailable ({_cell(aggregate['reason'])}).")
    lines.extend(["", "Means use available scores only. Official per-task scores and their explanations are retained in the JSON evidence; the framework does not redefine the benchmark's official denominator.", "", "## Metrics", "", "| Variant | Metric | Aggregate | Unit | Observation status | Complete trials / planned |", "| --- | --- | --- | --- | --- | --- |"])
    for name, variant in data["variants"].items():
        for metric, value in variant["metrics"].items():
            unit = data["config"].get("shared", {}).get("model", {}).get("currency", "USD") if metric == "cost" else value["unit"]
            lines.append(f"| {_cell(name)} | {_cell(metric)} | {_cell(value['value'])} ({_cell(value['aggregation'])}) | {_cell(unit)} | {value['status']} | {value['available_trials']} / {value['total_trials']} |")
    lines.extend(["", "Non-scalar outputs and metric details are preserved per trial in the JSON snapshot. Cost denotes estimated model calls only.", "", "## Comparisons", ""])
    for comparison in data["comparisons"]:
        lines.append(f"- `{comparison['right']}` minus `{comparison['left']}`; varying conditions: {', '.join(comparison['varying_conditions']) or 'none'}.")
        for group in comparison["groups"]:
            label = "Assistance unknown" if group["assisted"] is None else "Assisted" if group["assisted"] else "Unassisted"
            lines.append(f"  - {label}: {group['paired_units']} paired {group['unit']} units; mean difference {_cell(group['difference_right_minus_left'])}; bootstrap 95% interval {_cell(group['paired_bootstrap_95_interval'])}.")
    if not data["comparisons"]:
        lines.append("No variant pair is available.")
    lines.extend(["", "Intervals are descriptive and assume independent units. They exclude unmatched and insufficiently observed outcomes and do not establish a stable benefit.", "", "## Evidence and reproduction", "", f"- Configuration hash: `{data['config_hash']}`.", f"- Task snapshot hash: `{data['task_digest']}`.", f"- Protocol: `{_cell(data['protocol'])}`.", f"- Frozen configuration, versions, metric definitions, all trial/attempt records and events: `{data['id']}.json`.", f"- Resume recorded work with `agentexp resume {data['experiment_id']}`; start a new experiment from the frozen configuration to repeat the experiment.", ""])
    for item in data["evidence_index"]:
        if item["status"] not in {"completed", "executed"} or item["error"]:
            lines.append(f"- Trial `{item['trial_id']}`, attempt `{item['attempt_id']}`: `{item['status']}`; {_cell(item['error'])}.")
    if data.get("native_runs"):
        lines.extend(["", "## Native evaluations", "",
            "Counts cover imported samples. An unavailable planned count means full-dataset coverage has not been established.",
            "Unobserved human intervention is kept in a separate assistance-unknown group. Paired scores require confirmed task identity; unavailable original inputs without a frozen dataset do not establish matching tasks.", ""])
        for run in data["native_runs"]:
            lines.append(f"- `{run['variant_id']}` / `{run['id']}`: {run['status']}; planned {_cell(run.get('planned_samples'))}, observed {_cell(run.get('observed_samples'))}.")
            if run.get("error"):
                lines.append(f"  Error: {_cell(run['error'])}")
        for variant, result in data.get("native_results", {}).items():
            for artifact in result.get("artifacts", []):
                lines.append(f"- `{variant}` / `{artifact.get('kind', 'artifact')}`: `{artifact.get('path', '')}`.")
    lines.extend(["", "## Limitations", ""] + [f"- {value}" for value in data["limitations"]])
    return "\n".join(lines) + "\n"


def report(store: Store, experiment_id: str, metrics=None) -> dict:
    """Recompute only metrics from a consistent snapshot; never execute an agent."""
    data = _build(_snapshot(store, experiment_id), metrics)
    data["id"] = identity("report")
    directory = store.directory(experiment_id) / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    data["paths"] = {"json": str(directory / f"{data['id']}.json"), "markdown": str(directory / f"{data['id']}.md")}
    data = redact(data)
    # Exclusive creation and fresh identities keep historical reports intact.
    with Path(data["paths"]["json"]).open("x", encoding="utf-8") as stream:
        stream.write(canonical(data))
    with Path(data["paths"]["markdown"]).open("x", encoding="utf-8") as stream:
        stream.write(_markdown(data))
    store.put("report", data["id"], {key: data[key] for key in ("id", "experiment_id", "experiment_status", "created_at", "evidence_hash", "paths")}, experiment_id)
    return data


def _conditions(report_data: dict) -> dict:
    config = report_data["config"]
    execution = config.get("execution", {})
    engine = report_data.get("engine_version")
    if isinstance(engine, dict):
        # Agent implementations are the declared variable being compared.
        # Keep the evaluator/task identity as the controlled condition.
        engine = {k: v for k, v in engine.items() if k not in {"agents", "solvers", "variants", "validation"}}
    return {"benchmark": config.get("benchmark"), "task_digest": report_data["task_digest"],
            "protocol": report_data.get("protocol"), "shared": config.get("shared"),
            "execution": {k: execution.get(k) for k in ("repetitions", "seed", "concurrency", "timeout_seconds", "budget", "max_infra_retries", "human_intervention")},
            "versions": {"benchmark": report_data.get("versions", {}).get("benchmark"), "framework": report_data.get("framework_version"), "engine": engine},
            "host": report_data.get("host"), "python": report_data.get("python"),
            "score_metric": next((m for m in report_data["metric_definitions"] if m["plugin"] == "benchmark_score"), None)}


def compare(store: Store, experiment_id_a: str, experiment_id_b: str) -> dict:
    left, right = report(store, experiment_id_a), report(store, experiment_id_b)
    a, b = _conditions(left), _conditions(right)
    differences = {key: {"left": a[key], "right": b[key]} for key in a if a[key] != b[key]}
    pairs = []
    if not differences:
        stateful = left["config"].get("shared", {}).get("state_policy") == "inherit_per_sequence"
        for variant_a, variant_b in itertools.product(left["variants"], right["variants"]):
            pairs.append({"left_variant": variant_a, "right_variant": variant_b,
                          "left_conditions": left["variants"][variant_a]["conditions"], "right_conditions": right["variants"][variant_b]["conditions"],
                          "groups": [_paired([r for r in left["trial_metrics"] if r["variant_id"] == variant_a], [r for r in right["trial_metrics"] if r["variant_id"] == variant_b], stateful, assisted) for assisted in (False, True, None)]})
    return {"compatible": not differences, "condition_differences": differences,
            "left_report": {"id": left["id"], "paths": left["paths"]}, "right_report": {"id": right["id"], "paths": right["paths"]},
            "comparisons": pairs, "limitations": ["Incompatible conditions suppress numerical ranking; reports remain available separately.", "Initial state and agent differences are declared conditions, not automatically isolated causal effects."]}
