"""Evidence-first statistics. Missing observations are never filled with zeros."""
from __future__ import annotations

import math
import copy
import json
from collections import Counter, defaultdict
from types import MappingProxyType

from inspect_ai.scorer import SampleScore, Score
from inspect_ai.scorer._reducer.registry import create_reducers
from inspect_ai._util.registry import registry_create

from agentexp.config import load_entry
from agentexp.storage import canonical


def unavailable(reason, status="N/A", **kwargs):
    return {"value": None, "status": status, "reason": reason, **kwargs}


def scalar(value, unit, direction="none", **kwargs):
    if not math.isfinite(value):
        return unavailable("Non-finite metric result", unit=unit, direction=direction, **kwargs)
    return {"value": value, "unit": unit, "direction": direction, "status": "available", **kwargs}


def immutable(value):
    if isinstance(value, dict):
        return MappingProxyType({k: immutable(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(immutable(v) for v in value)
    return value


def pass_estimates(n, c, k):
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("Require 0 <= c <= n and 1 <= k <= n")
    comb = lambda a: math.comb(a, k) if a >= k else 0
    return 1 - comb(n - c) / math.comb(n, k), comb(c) / math.comb(n, k)


def primary_metric(rows, spec, repetitions, *, allow_structured=False, aggregate_cache=None):
    if not spec.get("metric"):
        return unavailable("No unambiguous primary metric selected", sample_ids=[])
    if spec.get("scorer") and any("scores" in row for row in rows):
        rows = [{**row, "score": row.get("scores", {}).get(spec["scorer_log_name"]) if spec.get("scorer_log_name") else next((v for k, v in row.get("scores", {}).items()
                 if k == spec["scorer"] or k.rsplit("/", 1)[-1] == spec["scorer"].rsplit("/", 1)[-1]), None)} for row in rows]
    grouped = defaultdict(list)
    for row in rows:
        grouped[canonical(row["sample_id"])].append(row)
    complete_ids = [sid for sid, items in grouped.items() if len(items) == repetitions and all(r["score"] is not None for r in items)]
    reduced = []
    reducer = create_reducers([spec["reducer"]])[0]
    for sid in complete_ids:
        scores = [Score.model_validate(row["score"]) for row in grouped[sid]]
        if spec.get("input_key") is not None:
            key = spec["input_key"]
            if any(not isinstance(s.value, dict) or key not in s.value for s in scores):
                return unavailable(f"Official score component missing: {key}", sample_ids=[])
            scores = [s.model_copy(update={"value": s.value[key]}) for s in scores]
        try:
            reduced.append(SampleScore(sample_id=grouped[sid][0]["sample_id"],
                                       sample_metadata=grouped[sid][0].get("sample_metadata"),
                                       scorer=spec.get("scorer_log_name", spec.get("scorer")),
                                       score=scores[0] if len(scores) == 1 else reducer(scores)))
        except Exception as exc:
            return unavailable(f"Cannot reduce official scores: {exc}", sample_ids=[])
    complete_ids = [grouped[sid][0]["sample_id"] for sid in complete_ids]
    if not reduced:
        return unavailable("No fully scored sample", sample_ids=[])
    try:
        import importlib
        if spec.get("metric_module"):
            importlib.import_module(spec["metric_module"])
        # Cache only within this report, before display-path selection. Include
        # all scorer inputs (including metadata), order and reduction semantics.
        key = json.dumps({"metric": spec["metric"], "module": spec.get("metric_module"),
                          "params": spec.get("metric_params", {}), "reducer": spec["reducer"],
                          "repetitions": repetitions, "input_key": spec.get("input_key"),
                          "scores": [s.model_dump(mode="json") for s in reduced]}, sort_keys=True) if aggregate_cache is not None else None
        if aggregate_cache is not None and key in aggregate_cache:
            result = copy.deepcopy(aggregate_cache[key])
        else:
            metric = registry_create("metric", spec["metric"], **spec.get("metric_params", {}))
            result = metric(reduced)
            if aggregate_cache is not None:
                aggregate_cache[key] = copy.deepcopy(result)
        for key in spec.get("path", []):
            if not isinstance(result, dict) or key not in result:
                return unavailable(f"Metric output path missing: {spec['path']}", sample_ids=complete_ids)
            result = result[key]
        if not isinstance(result, (int, float)):
            if not allow_structured:
                return unavailable("Selected metric is not scalar", sample_ids=complete_ids, raw_value=result)
            value = {"value": result, "status": "available", "sample_ids": complete_ids}
        else:
            value = scalar(result, spec.get("unit", "score"), spec.get("direction", "none"), sample_ids=complete_ids)
    except Exception as exc:
        return unavailable(f"Cannot compute registered metric: {exc}", sample_ids=complete_ids)
    if len(complete_ids) != len(grouped):
        return unavailable("Experiment has unscored rounds", status="incomplete", sample_ids=complete_ids,
                           subset_value=value.get("value"), coverage=len(complete_ids) / len(grouped))
    return value


def usage_and_cost(calls, billing, local_model=None):
    tokens = {"Agent": 0, "Evaluator": 0, "unknown": 0}
    fees = {"Agent": 0.0, "Evaluator": 0.0, "unknown": 0.0}
    token_gaps, fee_gaps = [], []
    for call in calls:
        role = call["role"] if call["role"] in tokens else "unknown"
        usage = call.get("usage")
        if usage is None:
            token_gaps.append(call["id"])
            if call["model"] != local_model:
                fee_gaps.append(call["id"])
            continue
        tokens[role] += usage["total_tokens"]
        if call.get("retries", 0):
            token_gaps.append(call["id"] + ":retry_usage_unknown")
            fee_gaps.append(call["id"] + ":retry_fee_unknown")
        if call["model"] == local_model:
            continue
        rates = (billing or {}).get("models", {}).get(call["model"])
        if rates is None:
            fee_gaps.append(call["id"])
            continue
        read = usage.get("input_tokens_cache_read") or 0
        write = usage.get("input_tokens_cache_write") or 0
        required = ["input", "output"] + (["cache_read"] if read else []) + (["cache_write"] if write else [])
        if any(k not in rates for k in required) or read + write > usage["input_tokens"]:
            fee_gaps.append(call["id"])
            continue
        fees[role] += ((usage["input_tokens"] - read - write) * rates["input"] +
                       usage["output_tokens"] * rates["output"] + read * rates.get("cache_read", 0) +
                       write * rates.get("cache_write", 0)) / 1_000_000
    token_value = scalar(sum(tokens.values()), "tokens", "minimize", by_role=tokens)
    cost_value = scalar(sum(fees.values()), (billing or {}).get("currency", "API fee"), "minimize", by_role=fees)
    if token_gaps:
        token_value = unavailable("Some model attempts have no measured usage", "Unknown", known_value=sum(tokens.values()), by_role=tokens, missing=token_gaps)
    if fee_gaps:
        cost_value = unavailable("Missing usage or billing rates", known_value=sum(fees.values()), by_role=fees, missing=fee_gaps)
    return token_value, cost_value


def summarize(rows, calls, spec, manifest, *, wall_seconds, local_model=None, billing=None, extra_attempts=None, blocked_metrics=None, aggregate_cache=None):
    planned = len(rows)
    counts = Counter(r["status"] for r in rows)
    started = planned - counts["not_started"]
    completed = counts["completed"]
    metrics = {"primary": primary_metric(rows, spec, manifest["execution"]["repetitions"], aggregate_cache=aggregate_cache),
               "completion_rate": scalar(completed / planned, "ratio", "maximize", numerator=completed, denominator=planned),
               "throughput": scalar(completed / wall_seconds, "rounds/s", "maximize") if wall_seconds else unavailable("No measured wall time")}
    for state in ("error", "timeout", "limit", "cancelled", "interrupted"):
        metrics[state + "_rate"] = scalar(counts[state] / started, "ratio", "minimize", numerator=counts[state], denominator=started) if started else unavailable("No started rounds")
    grouped = defaultdict(list)
    for row in rows:
        grouped[canonical(row["sample_id"])].append(row)
    n = manifest["execution"]["repetitions"]
    eligible = {sid: group for sid, group in grouped.items() if len(group) == n and all(r["success"] is not None and not r.get("recovered") for r in group)}
    for k in manifest["metrics"]["pass_k"]:
        values = [pass_estimates(n, sum(r["success"] for r in group), k) for group in eligible.values()]
        for offset, name in enumerate((f"pass@{k}", f"pass^{k}")):
            average = sum(v[offset] for v in values) / len(values) if values else None
            if len(eligible) == len(grouped) and average is not None:
                metrics[name] = scalar(average, "ratio", "maximize", sample_ids=[group[0]["sample_id"] for group in eligible.values()])
            else:
                metrics[name] = unavailable("Missing rounds or recovery changed independence", "incomplete", subset_value=average, sample_ids=[group[0]["sample_id"] for group in eligible.values()], coverage=len(eligible) / len(grouped) if grouped else 0)
    metrics["tokens"], metrics["api_fees"] = usage_and_cost(calls, billing, local_model)
    unobserved = [r for r in rows if r["status"] != "not_started" and (r.get("coverage", {}).get("model_calls", {}).get("status") != "complete" or r["status"] == "interrupted")]
    if unobserved or any(a.get("unlogged") for a in extra_attempts or []):
        for name in ("tokens", "api_fees"):
            previous = metrics[name]
            metrics[name] = unavailable("Model observation is incomplete", "Unknown", known_value=previous.get("known_value", previous.get("value")), by_role=previous.get("by_role"))
    for key in ("agent_seconds", "total_seconds", "setup_seconds", "scoring_seconds"):
        observed = [r[key] for r in rows if r.get(key) is not None]
        metrics[key] = scalar(sum(observed) / len(observed), "seconds", "minimize", sample_count=len(observed), coverage=len(observed) / started if started else 0) if observed else unavailable("Timing not observed")
    intervention_observed = [r for r in rows if r["status"] != "not_started" and r.get("coverage", {}).get("intervention", {}).get("status") == "complete" and all(i["source"] != "unknown" for i in r.get("interventions", []))]
    helped = sum(any(i["source"] == "human" and i["status"] == "answered" for i in r.get("interventions", [])) for r in intervention_observed)
    metrics["human_intervention_rate"] = scalar(helped / len(intervention_observed), "ratio", "minimize", numerator=helped, denominator=len(intervention_observed), coverage=len(intervention_observed) / started) if intervention_observed else unavailable("No fully observed intervention rounds")
    interventions = [i for r in rows for i in r.get("interventions", [])]
    metrics["intervention_requests"] = scalar(len(interventions), "requests", "minimize")
    metrics["intervention_wait_seconds"] = scalar(sum(i["wait_seconds"] for i in interventions), "seconds", "minimize")
    metrics["intervention_refused"] = scalar(sum(i["status"] == "forbidden" for i in interventions), "requests", "minimize")
    metrics["intervention_timeouts"] = scalar(sum(i["status"] == "timeout" for i in interventions), "requests", "minimize")
    if len(intervention_observed) != started:
        for name in ("intervention_requests", "intervention_wait_seconds", "intervention_refused", "intervention_timeouts"):
            metrics[name] = unavailable("Incomplete intervention observation", "Unknown", known_value=metrics[name]["value"])
    custom_evidence = {"plan": manifest, "results": rows, "attempts": extra_attempts or [], "model_calls": calls,
                       "artifacts": [a for r in rows for a in r.get("artifacts", [])]}
    for custom in manifest["metrics"]["custom"]:
        if custom["name"] in (blocked_metrics or {}):
            metrics[custom["name"]] = unavailable(blocked_metrics[custom["name"]])
            continue
        if any(r.get("coverage", {}).get(category, {}).get("status") != "complete" for r in rows for category in custom["required_evidence"]):
            metrics[custom["name"]] = unavailable("Required evidence not fully observed")
            continue
        try:
            output = load_entry(custom["function"])(evidence=immutable(custom_evidence), params=copy.deepcopy(custom["params"]))
            if not isinstance(output, dict) or "value" not in output:
                raise ValueError("Metric must return a dict containing value")
            if output["value"] is None and not output.get("reason"):
                raise ValueError("Unavailable metric must explain reason")
            if output["value"] is not None and ("unit" not in output or output.get("direction") not in {"maximize", "minimize", "none"}):
                raise ValueError("Available metric must declare unit and direction")
            if isinstance(output["value"], (int, float)) and not math.isfinite(output["value"]):
                raise ValueError("Metric must return a finite value")
            if output["value"] is not None and not any(k in output for k in ("sample_count", "denominator")):
                raise ValueError("Metric must report sample_count or denominator")
            canonical(output)
            metrics[custom["name"]] = output
        except Exception as exc:
            metrics[custom["name"]] = unavailable(f"Custom metric failed: {type(exc).__name__}: {exc}")
    return {"counts": {k: counts[k] for k in ("completed", "error", "timeout", "limit", "cancelled", "interrupted", "not_started")},
            "planned": planned, "started": started, "metrics": metrics}


def difference(candidate, baseline):
    if candidate.get("value") is None or baseline.get("value") is None:
        return unavailable("No comparable full value")
    if candidate.get("unit") != baseline.get("unit") or candidate.get("direction") != baseline.get("direction") or candidate.get("direction") == "none":
        return unavailable("Incompatible units or non-comparable metric")
    a, b = candidate["value"], baseline["value"]
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return unavailable("Non-numeric metric")
    scale = 100 if candidate["unit"] == "ratio" else 1
    return {"absolute": (a - b) * scale, "unit": "percentage points" if scale == 100 else candidate["unit"],
            "relative_percent": (a - b) / b * 100 if b > 0 else None, "direction": candidate["direction"]}


def pareto(points, directions):
    """Return non-dominated identifiers; caller validates comparable conditions."""
    names = list(points)
    signs = [1 if direction == "maximize" else -1 for direction in directions]
    if any(d not in {"maximize", "minimize"} for d in directions):
        raise ValueError("Pareto requires explicit optimization directions")
    return [name for name in names if not any(other != name and
            all(s * a >= s * b for s, a, b in zip(signs, points[other], points[name])) and
            any(s * a > s * b for s, a, b in zip(signs, points[other], points[name])) for other in names)]
