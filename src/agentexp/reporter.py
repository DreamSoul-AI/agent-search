"""Read native logs without running Agent code; reports never overwrite evidence."""
from __future__ import annotations

import copy
import time
from datetime import datetime
from collections import defaultdict
from pathlib import Path

from inspect_ai.log import read_eval_log

from .metrics import difference, pareto, primary_metric, summarize, unavailable
from .storage import atomic_json, canonical, digest, read_json, unique_directory


def _status(sample):
    if sample.limit:
        return "timeout" if sample.limit.type in {"time", "working"} else "cancelled" if sample.limit.type == "operator" else "limit"
    if sample.error:
        return "error"
    return "completed" if sample.scores else "error"


def read_unit(run_dir, plan, unit):
    selected = {}
    calls = {}
    attempts = {}
    issues = []
    spec = plan["variants"][unit["variant"]]["benchmarks"][unit["benchmark"]]
    paths = sorted((run_dir / "logs" / unit["variant"] / unit["benchmark"]).glob("*.eval"), key=lambda p: p.stat().st_mtime_ns)
    for path in paths:
        try:
            log = read_eval_log(str(path))
        except Exception as exc:
            issues.append({"log": str(path), "reason": str(exc)})
            continue
        for sample in log.samples or []:
            metadata = sample.metadata.get("agentexp", {})
            identity = metadata.get("attempt_id", sample.uuid or digest([str(path), sample.id, sample.epoch]))
            events = [e.model_dump(mode="json") for e in sample.events]
            notes = [e["data"] for e in events if e["event"] == "info" and e.get("source") == "agentexp"]
            starts = [e["time"] for e in notes if e["kind"] == "attempt_started"]
            ends = [e["time"] for e in notes if e["kind"] == "attempt_finished"]
            start = min(starts) if starts else None
            end = max(ends) if ends else None
            scoring_starts = {e.id: e.timestamp.timestamp() for e in sample.events if e.event == "span_begin" and e.type == "scorers"}
            scoring_durations = [e.timestamp.timestamp() - scoring_starts[e.id] for e in sample.events if e.event == "span_end" and e.id in scoring_starts]
            setup_seconds = max(0, start - datetime.fromisoformat(sample.started_at.replace("Z", "+00:00")).timestamp()) if start and sample.started_at else None
            sample_calls = []
            for event in sample.events:
                if event.event != "model":
                    continue
                role = "Agent" if start is not None and end is not None and start <= event.timestamp.timestamp() <= end else "Evaluator"
                call = {"id": event.uuid or digest(event.model_dump(mode="json")), "model": event.model, "role": role,
                        "usage": event.output.usage.model_dump() if event.output.usage else None,
                        "usage_source": "provider normalized by Inspect", "retries": event.retries or 0,
                        "sample_id": sample.id, "epoch": sample.epoch, "attempt_id": identity,
                        "error": event.error, "log": str(path.relative_to(run_dir))}
                if event.call and isinstance(event.call.response, dict):
                    call["raw_usage"] = event.call.response.get("usage")
                    call["usage_source"] = event.call.response.get("_agentexp_usage_source", "provider_response")
                    call["usage_kind"] = event.call.response.get("_agentexp_usage_kind", "reported")
                    if call["usage_kind"] == "estimated":
                        call["estimated_usage"] = call["usage"]
                        call["usage"] = None
                calls[call["id"]] = call
                sample_calls.append(call["id"])
            names = [n for n in sample.scores or {} if n == spec["scorer"] or n.rsplit("/", 1)[-1] == spec["scorer"].rsplit("/", 1)[-1]]
            score = sample.scores[names[0]].model_dump(mode="json") if len(names) == 1 else None
            value = score["value"] if score else None
            success = True if score and value in spec["protocol"]["success_values"] else False if score and value in spec["protocol"]["failure_values"] else None
            interventions = metadata.get("interventions", [])
            coverage = metadata.get("coverage", {})
            assistance = "unknown"
            if coverage.get("intervention", {}).get("status") == "complete" and all(i["source"] != "unknown" for i in interventions):
                assistance = "human_assisted" if any(i["source"] == "human" and i["status"] == "answered" for i in interventions) else "autonomous"
            row = {"sample_id": sample.id, "epoch": sample.epoch, "sample_uuid": sample.uuid, "attempt_id": identity,
                   "status": _status(sample), "score": score, "success": success,
                   "total_seconds": sample.total_time, "agent_seconds": metadata.get("agent_seconds"),
                   "setup_seconds": setup_seconds, "scoring_seconds": sum(scoring_durations) if scoring_durations else None,
                   "coverage": coverage, "interventions": interventions, "assistance": assistance,
                   "artifacts": [e["payload"] for e in notes if e["kind"] == "artifact"], "events": events,
                   "call_ids": sample_calls, "log": str(path.relative_to(run_dir)), "recovered": False}
            attempts[identity] = row
            key = canonical([sample.id, sample.epoch])
            prior = selected.get(key)
            row["recovered"] = bool(prior and (prior["attempt_id"] != identity or prior.get("recovered")))
            selected[key] = row
    # Native retry copies successes, so actual attempts and calls are deduplicated
    # by immutable IDs. Started-but-unlogged rounds remain visible as interrupted.
    started = defaultdict(list)
    for item in unit.get("started_attempts", []):
        started[canonical([item["sample_id"], item["epoch"]])].append(item)
    observed = {a["sample_uuid"] for a in attempts.values()}
    for item in unit.get("started_attempts", []):
        if item["uuid"] not in observed:
            attempts[item["uuid"]] = {"sample_id": item["sample_id"], "epoch": item["epoch"],
                "sample_uuid": item["uuid"], "status": "interrupted", "unlogged": True,
                "reason": "Started attempt has no persisted sample; model usage may be lost"}
    rows = []
    for sid in plan["benchmarks"][unit["benchmark"]]["sample_ids"]:
        for epoch in range(1, plan["manifest"]["execution"]["repetitions"] + 1):
            key = canonical([sid, epoch])
            if key in selected:
                row = selected[key]
                if len({s["uuid"] for s in started[key]}) > 1:
                    row["recovered"] = True
                rows.append(row)
            else:
                rows.append({"sample_id": sid, "epoch": epoch, "status": "interrupted" if started[key] else "not_started",
                             "score": None, "success": None, "coverage": {}, "interventions": [], "assistance": "unknown",
                             "events": [], "artifacts": [], "call_ids": []})
    return rows, list(calls.values()), list(attempts.values()), issues


def build_report(run_paths):
    from .runner import framework_hash, versions
    report = {"schema_version": 1, "created_at": time.time(), "reporter": {"framework_sha256": framework_hash(), "versions": versions()},
              "runs": [], "tables": [], "comparisons": []}
    for run_dir in run_paths:
        run_dir = Path(run_dir).resolve()
        plan = read_json(run_dir / "manifest.lock.json")
        index = read_json(run_dir / "run.json")
        if any(r["run_id"] == run_dir.name for r in report["runs"]):
            raise ValueError("Each input run must have a unique run_id")
        services = [read_json(p) for p in (run_dir / "services").glob("*.json")]
        report["runs"].append({"run_id": run_dir.name, "path": str(run_dir), "plan": plan, "execution": index, "model_services": services,
                               "wall_seconds": index["ended_at"] - index["created_at"] if index.get("ended") and not index.get("resume_count") else None})
        for unit in index["units"]:
            rows, calls, attempts, issues = read_unit(run_dir, plan, unit)
            spec = plan["variants"][unit["variant"]]["benchmarks"][unit["benchmark"]]
            wall = sum(s["ended_at"] - s["started_at"] for s in unit["segments"] if s.get("ended_at") is not None)
            incomplete_wall = any(s.get("ended_at") is None for s in unit["segments"])
            variant = next(v for v in plan["manifest"]["variants"] if v["id"] == unit["variant"])
            local = f"openai-api/agentexp/{variant['model']['model_name']}" if variant["model"]["type"] == "llama_cpp" else None
            blocked = {}
            for custom in plan["manifest"]["metrics"]["custom"]:
                from .storage import entry_fingerprint
                try:
                    if entry_fingerprint(custom["function"]) != plan["entries"][custom["function"]]:
                        blocked[custom["name"]] = "Metric implementation changed since the run"
                except Exception as exc:
                    blocked[custom["name"]] = f"Metric implementation unavailable: {exc}"
            summary = summarize(rows, calls, spec, plan["manifest"], wall_seconds=wall if not incomplete_wall else None,
                                local_model=local, billing=plan["billing"], extra_attempts=attempts, blocked_metrics=blocked)
            if incomplete_wall:
                summary["metrics"]["throughput"] = unavailable("Wall time missing for an interrupted segment")
            report["tables"].append({"run_id": run_dir.name, "variant": unit["variant"], "benchmark": unit["benchmark"],
                                     "dataset_sha256": plan["benchmarks"][unit["benchmark"]]["sha256"],
                                     "score_spec": spec, "wall_seconds": wall if not incomplete_wall else None,
                                     **summary, "rows": rows, "calls": calls, "attempts": attempts, "log_issues": issues,
                                     "attempt_counts": {"observed": len(attempts), "historical_errors": sum(a["status"] == "error" for a in attempts),
                                                        "unlogged": sum(a.get("unlogged", False) for a in attempts), "recovered_rounds": sum(r.get("recovered", False) for r in rows)},
                                     "assistance_groups": {g: {"rounds": sum(r["assistance"] == g for r in rows),
                                         "primary": primary_metric([r for r in rows if r["assistance"] == g], spec, plan["manifest"]["execution"]["repetitions"])}
                                         for g in ("autonomous", "human_assisted", "unknown")}})
    for run in report["runs"]:
        plan = run["plan"]
        for group in plan["manifest"]["comparisons"]:
            for benchmark in plan["benchmarks"]:
                baselines = [t for t in report["tables"] if t["run_id"] == run["run_id"] and t["variant"] == group["baseline"] and t["benchmark"] == benchmark]
                for base in baselines:
                    for candidate in report["tables"]:
                        if candidate["variant"] == base["variant"] and candidate["run_id"] == base["run_id"]:
                            continue
                        if candidate["variant"] not in group["variants"] or candidate["benchmark"] != benchmark or candidate["dataset_sha256"] != base["dataset_sha256"]:
                            continue
                        candidate_plan = next(r["plan"] for r in report["runs"] if r["run_id"] == candidate["run_id"])
                        differences = condition_differences(plan, base["variant"], candidate_plan, candidate["variant"], group["controlled"], benchmark)
                        differences.extend(runtime_gaps([base, candidate], group["controlled"]))
                        report["comparisons"].append({"baseline": [base["run_id"], base["variant"]],
                                                      "candidate": [candidate["run_id"], candidate["variant"]], "benchmark": benchmark,
                                                      "condition_differences": differences, "descriptive_only": bool(differences),
                                                      "deltas": paired_differences(base, candidate, plan["manifest"], candidate_plan["manifest"])})
    return report


def condition_differences(a, av, b, bv, controlled, benchmark):
    left = next(v for v in a["manifest"]["variants"] if v["id"] == av)
    right = next(v for v in b["manifest"]["variants"] if v["id"] == bv)
    differences = []
    # Report all condition differences; the controlled list additionally records intent.
    for field in ("model", "generation", "tools"):
        if left[field] != right[field]:
            differences.append(field)
    for field in ("execution", "state_policy", "intervention", "cost"):
        if a["manifest"][field] != b["manifest"][field]:
            differences.append(field)
    if a["variants"][av]["benchmarks"][benchmark] != b["variants"][bv]["benchmarks"][benchmark]:
        differences.append("benchmark_protocol")
    if a["versions"] != b["versions"]:
        differences.append("dependencies")
    for field in ("model_sha256", "server_sha256", "generation"):
        if a["variants"][av].get(field) != b["variants"][bv].get(field):
            differences.append(field)
    for field in ("initial_snapshot_sha256", "billing", "framework_sha256"):
        if a.get(field) != b.get(field):
            differences.append(field)
    return differences


def runtime_gaps(tables, controlled):
    return [f"unverified_runtime_{control}" for control, category in
            (("model", "model_calls"), ("generation", "model_calls"), ("tools", "tool_events"), ("intervention", "intervention"))
            if control in controlled and any(r["status"] != "not_started" and r.get("coverage", {}).get(category, {}).get("status") != "complete"
                                            for table in tables for r in table["rows"])]


def paired_differences(base, candidate, base_manifest, candidate_manifest):
    deltas = {}
    total_ids = {canonical(r["sample_id"]) for r in base["rows"]}
    for name, value in candidate["metrics"].items():
        previous = base["metrics"].get(name, {})
        if "sample_ids" in value and "sample_ids" in previous:
            common = {canonical(s) for s in value["sample_ids"]} & {canonical(s) for s in previous["sample_ids"]}
            if not common:
                deltas[name] = unavailable("No common computable samples")
                continue
            metrics = []
            for table, manifest in ((base, base_manifest), (candidate, candidate_manifest)):
                rows = [r for r in table["rows"] if canonical(r["sample_id"]) in common]
                # Custom functions are not rerun on an inferred subset. These
                # sample_ids belong to the built-in primary/reliability metrics.
                if name != "primary" and not name.startswith(("pass@", "pass^")):
                    break
                settings = copy.deepcopy(manifest)
                settings["metrics"]["custom"] = []
                metrics.append(summarize(rows, [], table["score_spec"], settings, wall_seconds=None)["metrics"][name])
            if len(metrics) == 2:
                deltas[name] = {**difference(metrics[1], metrics[0]), "sample_ids": [r["sample_id"] for r in base["rows"] if r["epoch"] == 1 and canonical(r["sample_id"]) in common],
                    "coverage": len(common) / len(total_ids), "subset": common != total_ids,
                    "baseline_value": metrics[0].get("value"), "candidate_value": metrics[1].get("value")}
                continue
        if value.get("coverage", 1) < 1 or previous.get("coverage", 1) < 1:
            deltas[name] = unavailable("Partial observation; no common metric sample set available")
        else:
            deltas[name] = difference(value, previous)
    return deltas


def generate_report(run_paths, output=None, pareto_metrics=None):
    run_paths = [Path(p).resolve() for p in run_paths]
    report = build_report(run_paths)
    if pareto_metrics:
        report["pareto"] = []
        for run in report["runs"]:
            for group in run["plan"]["manifest"]["comparisons"]:
                for benchmark in run["plan"]["benchmarks"]:
                    tables = [t for t in report["tables"] if t["run_id"] == run["run_id"] and t["benchmark"] == benchmark and t["variant"] in group["variants"]]
                    baseline = next((t for t in tables if t["variant"] == group["baseline"]), None)
                    selected = [t for t in tables if baseline and not condition_differences(run["plan"], baseline["variant"], run["plan"], t["variant"], group["controlled"], benchmark)
                                and not runtime_gaps([t], group["controlled"])
                                and all(t["metrics"].get(m, {}).get("value") is not None and t["metrics"][m].get("coverage", 1) == 1 for m in pareto_metrics)]
                    points = {t["variant"]: [t["metrics"][m]["value"] for m in pareto_metrics] for t in selected}
                    directions = [selected[0]["metrics"][m]["direction"] for m in pareto_metrics] if selected else []
                    report["pareto"].append({"run_id": run["run_id"], "benchmark": benchmark, "metrics": pareto_metrics,
                                             "frontier": pareto(points, directions) if points else [], "points": points,
                                             "excluded": [t["variant"] for t in tables if t not in selected]})
    if output:
        destination = Path(output).resolve()
        destination.mkdir(parents=True, exist_ok=False)
    else:
        destination = unique_directory(run_paths[0] / "reports")
    lines = ["# Agent experiment report", "", "Scores, missing evidence and execution failures are reported separately.", ""]
    groups = defaultdict(list)
    for table in report["tables"]:
        groups[(table["benchmark"], table["dataset_sha256"])].append(table)
    for (benchmark, fingerprint), tables in groups.items():
        names = list(dict.fromkeys(name for t in tables for name in t["metrics"]))
        lines += [f"## {benchmark} · dataset {fingerprint[:12]}", "", "| Run / variant | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        for table in tables:
            cells = []
            for name in names:
                metric = table["metrics"].get(name, {})
                value = metric.get("value")
                cells.append(f"{value:.6g}" if isinstance(value, (int, float)) else str(value) if value is not None else str(metric.get("status", "N/A")))
            lines.append(f"| {table['run_id']} / {table['variant']} | " + " | ".join(cells) + " |")
        lines.append("")
    for table in report["tables"]:
        lines += [f"## {table['benchmark']} · {table['run_id']} / {table['variant']}", "",
                  f"Planned rounds: {table['planned']}; started: {table['started']}; statuses: {table['counts']}", "",
                  f"Attempts and recovery: {table['attempt_counts']}", "",
                  "| Metric | Value | Unit | Coverage / reason |", "|---|---:|---|---|"]
        for name, metric in table["metrics"].items():
            value = metric.get("value")
            display = f"{value:.6g}" if isinstance(value, (float, int)) else str(value) if value is not None else metric.get("status", "N/A")
            reason = metric.get("reason", "")
            if "subset_value" in metric:
                reason += f"; subset={metric['subset_value']}, coverage={metric.get('coverage')}"
            lines.append(f"| {name} | {display} | {metric.get('unit', '')} | {str(reason).replace('|', '/')} |")
        lines.append("")
    lines += ["## Comparisons", "", "| Benchmark | Baseline | Candidate | Metric | Absolute delta | Conditions |", "|---|---|---|---|---:|---|"]
    for comparison in report["comparisons"]:
        for metric, delta in comparison["deltas"].items():
            conditions = ', '.join(comparison['condition_differences']) or 'aligned'
            if delta.get("subset"):
                conditions += f"; common subset coverage={delta['coverage']:.1%} (descriptive only)"
            lines.append(f"| {comparison['benchmark']} | {' / '.join(comparison['baseline'])} | {' / '.join(comparison['candidate'])} | {metric} | {delta.get('absolute', 'N/A')} | {conditions} |")
    lines += ["", "## Evidence", "", "[Machine-readable report](report.json) contains frozen conditions, per-round evidence and metric denominators.", ""]
    if report.get("pareto"):
        lines += ["## Pareto analysis", "", "Only aligned conditions with complete comparable metrics are eligible.", ""]
        for item in report["pareto"]:
            lines.append(f"- {item['benchmark']} / {item['run_id']}: frontier={item['frontier']}; excluded (conditions, coverage or metric unavailable)={item['excluded']}")
        lines.append("")
    import os
    for run in report["runs"]:
        root = Path(run["path"])
        paths = {"manifest.lock.json", "run.json"}
        for table in report["tables"]:
            if table["run_id"] == run["run_id"]:
                paths.update(r["log"] for r in table["rows"] if r.get("log"))
                paths.update(a["path"] for r in table["rows"] for a in r["artifacts"])
        for path in sorted(paths):
            try:
                target = Path(os.path.relpath(root / path, destination)).as_posix()
            except ValueError:
                target = (root / path).as_uri()
            lines.append(f"- [{run['run_id']}/{path}](<{target}>)")
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    atomic_json(destination / "report.json", json_evidence(report))
    return destination


def json_evidence(value):
    """Native logs retain original NaN score values; JSON uses explicit nulls."""
    import math
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_evidence(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_evidence(v) for v in value]
    return value
