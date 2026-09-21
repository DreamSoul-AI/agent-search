"""Evidence-only metrics. Missing measurements never become a measured zero."""
from __future__ import annotations

from math import isfinite
from typing import Any

from .contracts import MetricSpec


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _events(evidence: dict) -> list[dict]:
    return [event for attempt in evidence.get("attempts", []) for event in attempt.get("events", [])]


def _calls(evidence: dict) -> tuple[list[dict], int]:
    """Keep one terminal measurement per attempt/call, not repeated log exports."""
    calls: dict[tuple[str, str], dict] = {}
    started: set[tuple[str, str]] = set()
    for attempt in evidence.get("attempts", []):
        for index, event in enumerate(attempt.get("events", [])):
            data = event.get("data", {})
            key = (attempt["id"], str(data.get("call_id", event.get("event_id", index))))
            if event.get("kind") == "model_call_started":
                started.add(key)
            elif event.get("kind") == "model_call":
                calls[key] = data
    return list(calls.values()), len(started - calls.keys())


def _complete_execution(evidence: dict) -> bool:
    return bool(evidence.get("attempts")) and all(
        (attempt.get("finished_at") is not None or attempt.get("native_result_confirmed")) and attempt.get("status") != "unknown"
        for attempt in evidence.get("attempts", [])
    )


def _observable(evidence: dict) -> bool:
    return "token_usage" in evidence.get("capabilities", {}).get("evidence", [])


class BenchmarkScore:
    spec = MetricSpec("benchmark_score", "1.0", frozenset({"score"}), "benchmark-defined", "higher", "mean")

    def compute(self, evidence: dict) -> dict:
        score = evidence.get("score")
        if score is None:
            score = (evidence.get("selected_attempt") or {}).get("score")
        if not isinstance(score, dict) or not _number(score.get("value")):
            return {"value": None, "status": "unavailable", "reason": "No confirmed official score."}
        return {"value": score["value"], "status": "available", "official": score}


class TokenUsage:
    spec = MetricSpec("token_usage", "1.0", frozenset({"token_usage"}), "tokens")

    def compute(self, evidence: dict) -> dict:
        calls, unfinished = _calls(evidence)
        totals = {name: 0 for name in ("input_tokens", "output_tokens", "total_tokens", "input_tokens_cache_read", "input_tokens_cache_write")}
        owners: dict[str, dict] = {}
        cache_known = {name: 0 for name in ("input_tokens_cache_read", "input_tokens_cache_write")}
        owner_cache_known: dict[str, dict] = {}
        measured = 0
        missing = unfinished
        for call in calls:
            usage = call.get("usage") or {}
            if call.get("usage_status") == "unavailable" or not all(_number(usage.get(k)) and usage[k] >= 0 for k in ("input_tokens", "output_tokens")):
                missing += 1
                continue
            normalized = {name: usage.get(name) for name in totals}
            normalized["total_tokens"] = usage.get("total_tokens", usage["input_tokens"] + usage["output_tokens"])
            if not all(_number(normalized[name]) and normalized[name] >= 0 for name in ("input_tokens", "output_tokens", "total_tokens")):
                missing += 1
                continue
            measured += 1
            owner_name = call.get("owner", "agent")
            owner = owners.setdefault(owner_name, dict.fromkeys(totals, 0))
            owner_observed = owner_cache_known.setdefault(owner_name, {"calls": 0, **dict.fromkeys(cache_known, 0)})
            owner_observed["calls"] += 1
            for name, value in normalized.items():
                if name in cache_known:
                    if not _number(value) or value < 0:
                        continue
                    cache_known[name] += 1
                    owner_observed[name] += 1
                totals[name] += value
                owner[name] += value
        known_cache_totals = {name: totals[name] for name in cache_known}
        for name, observed in cache_known.items():
            if measured and observed < measured:
                totals[name] = None
        for owner_name, owner in owners.items():
            for name in cache_known:
                if owner_cache_known[owner_name][name] < owner_cache_known[owner_name]["calls"]:
                    owner[name] = None
        # A terminated run with no calls is a measured zero; a never-started or
        # still-running run is not. Opaque adapters must emit unavailable calls.
        known_zero = not calls and not unfinished and _complete_execution(evidence) and _observable(evidence)
        complete = _observable(evidence) and _complete_execution(evidence)
        status = "available" if missing == 0 and complete and (measured or known_zero) else "partial" if measured else "unavailable"
        return {"value": totals["total_tokens"] if measured or known_zero else None, "status": status,
                "usage": totals if measured or known_zero else None, "by_owner": owners,
                "measured_calls": measured, "unmeasured_calls": missing,
                "cache_breakdown": {name: {"status": "available" if observed == measured and measured else "partial" if observed else "unavailable", "measured_calls": observed, "known_tokens": known_cache_totals[name] if observed else None} for name, observed in cache_known.items()},
                "scope": "all attempts, including unsuccessful attempts; cached tokens are input subsets",
                **({"reason": "One or more model calls have no confirmed usage."} if missing else {})}


class Cost:
    spec = MetricSpec("cost", "1.0", frozenset({"token_usage"}), "currency")

    def compute(self, evidence: dict) -> dict:
        model = evidence.get("config", {}).get("shared", {}).get("model", {})
        prices = model.get("prices") or {}
        calls, unfinished = _calls(evidence)
        measured = 0
        partially_priced = 0
        known_components = 0
        missing = unfinished
        total = 0.0
        owners: dict[str, float] = {}
        for call in calls:
            usage = call.get("usage") or {}
            if (call.get("model") and model.get("id") and call["model"] != model["id"]) or call.get("usage_status") == "unavailable" or not all(_number(usage.get(k)) and usage[k] >= 0 for k in ("input_tokens", "output_tokens")):
                missing += 1
                continue
            caches = {"cache_read": usage.get("input_tokens_cache_read"), "cache_write": usage.get("input_tokens_cache_write")}
            known_caches = {name: count for name, count in caches.items() if _number(count) and count >= 0}
            remaining_input = usage["input_tokens"] - sum(known_caches.values())
            if remaining_input < 0:
                missing += 1
                continue
            components = [(count, [name]) for name, count in known_caches.items()]
            # With an unknown cache breakdown, only identical prices across all
            # possible input categories permit pricing the remaining input.
            components.extend([(remaining_input, ["input"] + [name for name in caches if name not in known_caches]), (usage["output_tokens"], ["output"])])
            cost, observed_parts, missing_parts = 0.0, 0, 0
            for count, categories in components:
                if count == 0:
                    continue
                rates = [prices.get(f"{name}_per_million") for name in categories]
                if all(_number(rate) and rate >= 0 for rate in rates) and len(set(rates)) == 1:
                    cost += count * rates[0] / 1_000_000
                    observed_parts += 1
                else:
                    missing_parts += 1
            known_components += observed_parts
            total += cost
            owner = call.get("owner", "agent")
            if observed_parts or not missing_parts:
                owners[owner] = owners.get(owner, 0.0) + cost
            if missing_parts:
                missing += 1
                partially_priced += bool(observed_parts)
            else:
                measured += 1
        known_zero = not calls and not unfinished and _complete_execution(evidence) and _observable(evidence)
        complete = _observable(evidence) and _complete_execution(evidence)
        has_known_cost = bool(measured or known_components or known_zero)
        status = "available" if missing == 0 and complete and has_known_cost else "partial" if has_known_cost else "unavailable"
        if known_components and not model.get("price_version"):
            status = "partial"
        return {"value": total if has_known_cost else None, "status": status,
                "currency": model.get("currency", "USD"), "price_version": model.get("price_version"),
                "prices": prices, "basis": "estimated", "scope": "model calls in all attempts",
                "by_owner": owners, "measured_calls": measured, "unpriced_calls": missing,
                "partially_priced_calls": partially_priced,
                "whole_experiment_cost_status": "unavailable",
                "limitations": ["Tool, environment, human labor and pre-existing state construction costs are not included in model cost."],
                **({"reason": "Usage, cache allocation or applicable versioned prices are missing for one or more calls."} if missing or (known_components and not model.get("price_version")) else {})}


class Runtime:
    spec = MetricSpec("runtime", "1.0", frozenset({"runtime"}), "seconds", aggregation="mean")

    def compute(self, evidence: dict) -> dict:
        native = [a for a in evidence.get("attempts", []) if a.get("native_run_id")]
        if native and all(_number(a.get("runtime_seconds")) for a in native):
            duration = sum(a["runtime_seconds"] for a in native)
            return {"value": duration, "status": "available" if _complete_execution(evidence) else "partial",
                    "attempt_seconds": duration, "scope": "upstream-reported sample durations; excludes queue and unreported phases"}
        attempts = [a for a in evidence.get("attempts", []) if _number(a.get("started_at"))]
        if not attempts:
            return {"value": None, "status": "unavailable", "reason": "Trial has not started."}
        now = evidence.get("as_of")
        ended = [a.get("finished_at") or now for a in attempts]
        if any(t is None for t in ended):
            return {"value": None, "status": "unavailable", "reason": "No observation time for an unfinished attempt."}
        phases = {name: sum(a[name] for a in attempts if _number(a.get(name))) if any(_number(a.get(name)) for a in attempts) else None for name in ("prepare_seconds", "agent_seconds", "scoring_seconds", "cleanup_seconds")}
        return {"value": max(0.0, max(ended) - min(a["started_at"] for a in attempts)),
                "status": "available" if _complete_execution(evidence) else "partial",
                "attempt_seconds": sum(max(0.0, end - a["started_at"]) for a, end in zip(attempts, ended)),
                "phases": phases, "scope": "first attempt start to last attempt finish; excludes pre-dispatch queue time"}


class HumanIntervention:
    spec = MetricSpec("human_intervention", "1.0", frozenset({"human_intervention"}), "interventions")

    def compute(self, evidence: dict) -> dict:
        if not evidence.get("attempts"):
            return {"value": None, "status": "unavailable", "reason": "Trial has not started."}
        if (evidence.get("config", {}).get("benchmark", {}).get("backend", "plugin") != "plugin"
                and "human_intervention" not in evidence.get("capabilities", {}).get("evidence", [])):
            return {"value": None, "status": "unavailable", "assisted": False,
                    "reason": "The native evaluator did not expose human-intervention evidence; absence of events is not a measured zero."}
        requests: dict[str, dict] = {}
        responses: dict[str, dict] = {}
        request_statuses: dict[str, str] = {}
        for event in _events(evidence):
            key = str(event.get("data", {}).get("request_id", event.get("event_id", event.get("seq"))))
            if event.get("kind") == "human_request":
                requests.setdefault(key, event)
            elif event.get("kind") == "human_response":
                responses.setdefault(key, event)
        # Ledger responses count at the time the person responds, even if a
        # paused worker has not yet consumed them. Event copies are deduplicated.
        for record in evidence.get("humans", []):
            key = str(record["request_id"])
            request_statuses[key] = record.get("status", "waiting")
            requests.setdefault(key, {"data": record, "time": record.get("requested_at")})
            if "response" in record:
                responses[key] = {"data": record, "time": record.get("responded_at")}
        wait = 0.0
        actual = []
        categories: dict[str, int] = {}
        for key, response in responses.items():
            request = requests.get(key)
            requested_at = response.get("data", {}).get("requested_at", (request or {}).get("time"))
            responded_at = response.get("data", {}).get("responded_at") or response.get("time")
            if _number(requested_at) and _number(responded_at):
                wait += max(0.0, responded_at - requested_at)
            category = (request or response).get("data", {}).get("category", "unspecified")
            categories[category] = categories.get(category, 0) + 1
            duration = response.get("data", {}).get("actual_seconds")
            if _number(duration) and duration >= 0:
                actual.append(duration)
        unanswered = requests.keys() - responses.keys()
        closed = evidence.get("trial", {}).get("status") in {"timeout", "cancelled", "forbidden_human", "error", "infra_error", "budget_exceeded", "completed"}
        waiting = [] if closed else [key for key in unanswered if request_statuses.get(key, "waiting") == "waiting"]
        as_of = evidence.get("as_of")
        pending_wait = sum(max(0.0, as_of - requests[key]["time"]) for key in waiting) if _number(as_of) and all(_number(requests[key].get("time")) for key in waiting) else None
        return {"value": len(responses), "status": "available", "requests": len(requests),
                "assisted": bool(responses), "waiting_requests": len(waiting), "unanswered_requests": len(unanswered),
                "pending_wait_seconds": pending_wait,
                "completed_wait_seconds": wait, "actual_seconds": sum(actual) if len(actual) == len(responses) else None,
                "by_category": categories}
