from pathlib import Path

import pytest

from agentexp.contracts import MetricSpec
from agentexp.metrics import Cost, HumanIntervention, Runtime, TokenUsage
from agentexp.reporting import _paired, compare, report
from agentexp.storage import Store


def event(kind, data, at=1):
    return {"kind": kind, "data": data, "time": at}


def call(call_id, tokens=100, owner="agent"):
    return event("model_call", {"call_id": call_id, "owner": owner, "model": "mockllm/model", "usage_status": "available", "usage": {"input_tokens": tokens, "output_tokens": 20, "total_tokens": tokens + 20, "input_tokens_cache_read": 10, "input_tokens_cache_write": 5}})


def evidence(attempts, prices=None):
    return {"attempts": attempts, "capabilities": {"evidence": ["token_usage"]},
            "config": {"shared": {"model": {"id": "mockllm/model", "prices": prices, "currency": "USD", "price_version": "test-prices-v1"}}}, "as_of": 50}


def attempt(id, events, status="completed", start=1, finish=2):
    return {"id": id, "events": events, "status": status, "started_at": start, "finished_at": finish}


def test_usage_includes_failed_attempts_and_deduplicates_calls():
    failed = attempt("a", [call("one"), call("one")], "infra_error")
    retry = attempt("b", [call("two", 200, "scorer")])
    value = TokenUsage().compute(evidence([failed, retry]))
    assert value["value"] == 340
    assert value["status"] == "available"
    assert value["usage"]["input_tokens_cache_read"] == 20
    assert value["by_owner"]["scorer"]["total_tokens"] == 220


def test_unknown_calls_and_opaque_zero_are_not_complete_measurements():
    pending = attempt("a", [call("one"), event("model_call_started", {"call_id": "two"})], "unknown", finish=None)
    value = TokenUsage().compute(evidence([pending]))
    assert value["value"] == 120
    assert value["status"] == "partial"
    assert value["unmeasured_calls"] == 1
    opaque = evidence([attempt("a", [])])
    opaque["capabilities"] = {"evidence": []}
    assert TokenUsage().compute(opaque)["value"] is None
    assert TokenUsage().compute(evidence([attempt("a", [])]))["value"] == 0


def test_cache_is_not_double_charged_and_prices_are_versioned():
    prices = {"input_per_million": 2, "output_per_million": 4, "cache_read_per_million": 0.5, "cache_write_per_million": 3}
    value = Cost().compute(evidence([attempt("a", [call("one")])], prices))
    assert value["value"] == pytest.approx(270 / 1_000_000)
    assert value["price_version"] == "test-prices-v1"
    assert value["whole_experiment_cost_status"] == "unavailable"
    del prices["cache_read_per_million"]
    partial = Cost().compute(evidence([attempt("a", [call("one")])], prices))
    assert partial["value"] == pytest.approx(265 / 1_000_000)
    assert partial["status"] == "partial"


def test_inspect_optional_cache_counters_preserve_total_usage():
    model_call = call("one")
    model_call["data"]["usage"].update(input_tokens_cache_read=None, input_tokens_cache_write=None)
    source = evidence([attempt("a", [model_call])], {"input_per_million": 2, "output_per_million": 4, "cache_read_per_million": 1, "cache_write_per_million": 3})
    tokens = TokenUsage().compute(source)
    assert tokens["status"] == "available"
    assert tokens["value"] == 120
    assert tokens["usage"]["input_tokens_cache_read"] is None
    assert tokens["cache_breakdown"]["input_tokens_cache_read"]["status"] == "unavailable"
    cost = Cost().compute(source)
    assert cost["status"] == "partial"
    assert cost["value"] == pytest.approx(20 * 4 / 1_000_000)
    # Uniform input rates make the unknown allocation irrelevant to cost.
    source["config"]["shared"]["model"]["prices"].update(cache_read_per_million=2, cache_write_per_million=2)
    cost = Cost().compute(source)
    assert cost["status"] == "available"
    assert cost["value"] == pytest.approx(280 / 1_000_000)


def test_missing_call_prices_keep_known_partial_cost():
    priced = call("one")
    unpriced = event("model_call", {"call_id": "two", "usage_status": "unavailable"})
    value = Cost().compute(evidence([attempt("a", [priced, unpriced])], {"input_per_million": 1, "output_per_million": 1, "cache_read_per_million": 1, "cache_write_per_million": 1}))
    assert value["value"] == pytest.approx(0.00012)
    assert value["status"] == "partial"


def test_human_wait_spans_attempts_and_requests_are_not_interventions():
    a = attempt("a", [event("human_request", {"request_id": "r1", "category": "approval"}, 5), event("human_request", {"request_id": "r2"}, 7)])
    b = attempt("b", [event("human_request", {"request_id": "r1"}, 10), event("human_response", {"request_id": "r1"}, 20)])
    value = HumanIntervention().compute(evidence([a, b]))
    assert value["value"] == 1
    assert value["requests"] == 2
    assert value["waiting_requests"] == 1
    assert value["completed_wait_seconds"] == 15
    assert value["actual_seconds"] is None


def test_human_response_is_counted_before_worker_consumption():
    source = evidence([attempt("a", [event("human_request", {"request_id": "r"}, 5)], "waiting_human")])
    source["humans"] = [{"request_id": "r", "requested_at": 5, "response": "approved", "responded_at": 20, "status": "answered"}]
    value = HumanIntervention().compute(source)
    assert value["value"] == 1
    assert value["completed_wait_seconds"] == 15
    assert value["waiting_requests"] == 0


def test_runtime_uses_wall_boundaries_instead_of_sum():
    a, b = attempt("a", [], start=1, finish=5), attempt("b", [], start=10, finish=12)
    value = Runtime().compute(evidence([a, b]))
    assert value["value"] == 11
    assert value["attempt_seconds"] == 6
    assert value["phases"]["scoring_seconds"] is None
    assert Runtime().compute(evidence([attempt("a", [], "unknown", finish=None)]))["status"] == "partial"


def populate(store, id="e1", model="mockllm/model"):
    config = {"name": "comparison", "benchmark": {"plugin": "jsonl", "version": "1.0", "split": "evaluation"},
              "variants": [{"id": "a", "agent": {"plugin": "direct"}}, {"id": "b", "agent": {"plugin": "react"}}],
              "shared": {"model": {"id": model}, "state_policy": "isolated_per_trial", "tools": {}},
              "execution": {"repetitions": 2, "seed": 42},
              "metrics": [{"plugin": "benchmark_score"}, {"plugin": "token_usage"}, {"plugin": "cost", "required": False}, {"plugin": "runtime"}, {"plugin": "human_intervention"}]}
    store.put("experiment", id, {"id": id, "config": config, "tasks": [{"id": "q1"}, {"id": "q2"}], "protocol": "exact-match-v1", "versions": {"framework": "0.1"}, "status": "completed", "finished_at": 20, "capabilities": {v: {"evidence": ["token_usage"]} for v in ("a", "b")}})
    for variant in ("a", "b"):
        for task in ("q1", "q2"):
            for repetition in range(2):
                trial_id = f"{id}_{variant}_{task}_{repetition}"
                attempt_id = trial_id + "_attempt"
                store.put("trial", trial_id, {"id": trial_id, "experiment_id": id, "task_id": task, "variant_id": variant, "repetition": repetition, "status": "completed", "selected_attempt": attempt_id}, id)
                store.put("attempt", attempt_id, {"id": attempt_id, "experiment_id": id, "trial_id": trial_id, "status": "completed", "started_at": 1, "finished_at": 2, "score": {"value": 0 if variant == "a" else 1, "explanation": "official"}}, trial_id)
                store.emit(attempt_id, "model_call", call("one")["data"])
    return id


def test_reports_freeze_evidence_and_recalculation_preserves_original(tmp_path):
    store = Store(tmp_path)
    populate(store)
    first = report(store, "e1")
    content = Path(first["paths"]["json"]).read_bytes()
    store.emit("e1_a_q1_0_attempt", "model_call", call("two")["data"])
    second = report(store, "e1")
    assert first["id"] != second["id"]
    assert first["evidence_hash"] != second["evidence_hash"]
    assert Path(first["paths"]["json"]).read_bytes() == content
    assert first["variants"]["a"]["metrics"]["token_usage"]["value"] == 480
    assert second["variants"]["a"]["metrics"]["token_usage"]["value"] == 600
    assert first["counts"]["planned"] == 8
    assert first["counts"]["scored"] == 8
    assert first["comparisons"][0]["groups"][0]["paired_units"] == 2
    assert first["comparisons"][0]["groups"][0]["difference_right_minus_left"] == 1
    assert len(store.list("report", "e1")) == 2


def test_inherited_human_assistance_does_not_count_unstarted_trials(tmp_path):
    store = Store(tmp_path)
    populate(store)
    experiment = store.get("experiment", "e1")
    experiment["config"]["shared"]["state_policy"] = "inherit_per_sequence"
    store.put("experiment", "e1", experiment)
    for task, position in (("q1", 0), ("q2", 1)):
        store.update("trial", f"e1_a_{task}_0", position=position)
    store.emit("e1_a_q1_0_attempt", "human_response", {"request_id": "approval", "requested_at": 1, "responded_at": 2})
    store.put("trial", "future", {"id": "future", "experiment_id": "e1", "task_id": "future", "variant_id": "a", "position": 2, "repetition": 0, "status": "pending", "selected_attempt": None}, "e1")
    snapshot = report(store, "e1")
    future = next(row for row in snapshot["trial_metrics"] if row["trial_id"] == "future")
    assert not future["assisted"]
    assert snapshot["variants"]["a"]["assisted_started_trial_rate"] == 0.5


def test_state_inherited_from_uncontrolled_model_is_not_comparable(tmp_path):
    store = Store(tmp_path)
    populate(store)
    experiment = store.get("experiment", "e1")
    experiment["config"]["shared"]["state_policy"] = "inherit_per_sequence"
    store.put("experiment", "e1", experiment)
    store.update("trial", "e1_a_q1_0", position=0)
    store.update("trial", "e1_a_q2_0", position=1)
    store.update("attempt", "e1_a_q1_0_attempt", conditions_valid=False, control_errors=["model fallback"])
    snapshot = report(store, "e1")
    affected = next(row for row in snapshot["trial_metrics"] if row["trial_id"] == "e1_a_q2_0")
    assert not affected["measurement_valid"]
    assert "inherited_control" in affected["missing_required_metrics"]


def test_custom_metric_reuses_existing_evidence_without_an_agent(tmp_path, monkeypatch):
    import agentexp.reporting as reporting

    class TraceEvents:
        spec = MetricSpec("trace_events", "2.0", frozenset(), "events")

        def compute(self, evidence):
            return {"value": sum(len(a["events"]) for a in evidence["attempts"]), "status": "available"}

    original = reporting.create
    monkeypatch.setattr(reporting, "create", lambda kind, definition: TraceEvents() if definition["plugin"] == "trace_events" else original(kind, definition))
    store = Store(tmp_path)
    populate(store)
    before = store.list("attempt")
    result = report(store, "e1", [{"plugin": "trace_events", "version": "2.0"}])
    assert result["variants"]["a"]["metrics"]["trace_events"]["value"] == 4
    assert store.list("attempt") == before


def test_benchmark_aggregate_preserves_official_denominator(tmp_path, monkeypatch):
    import agentexp.reporting as reporting

    class OfficialBenchmark:
        def aggregate(self, trials):
            # This protocol counts unscored tasks as zero. The generic reporter
            # must retain this declared rule rather than its descriptive mean.
            return {"metric": "accuracy", "value": sum((e["score"] or {}).get("value", 0) for e in trials) / len(trials), "denominator": "planned", "planned": len(trials)}

    original = reporting.create
    monkeypatch.setattr(reporting, "create", lambda kind, definition: OfficialBenchmark() if kind == "benchmarks" else original(kind, definition))
    store = Store(tmp_path)
    populate(store)
    store.update("attempt", "e1_b_q1_0_attempt", score=None, status="scoring_error")
    result = report(store, "e1")
    official = result["variants"]["b"]["official_aggregate"]
    assert official["result"]["value"] == 0.75
    assert official["result"]["denominator"] == "planned"
    assert result["variants"]["b"]["performance"]["unassisted"]["mean_of_available_scores"] == 1


def test_incompatible_models_suppress_comparison(tmp_path):
    store = Store(tmp_path)
    populate(store, "e1")
    populate(store, "e2", "different/model")
    value = compare(store, "e1", "e2")
    assert not value["compatible"]
    assert "shared" in value["condition_differences"]
    assert value["comparisons"] == []


def test_metric_drift_requires_explicit_posthoc_override(tmp_path, monkeypatch):
    import agentexp.reporting as reporting

    store = Store(tmp_path)
    populate(store)
    actual = reporting.plugin_identity(TokenUsage())
    experiment = store.get("experiment", "e1")
    store.update("experiment", "e1", versions=experiment["versions"] | {"metrics": {"token_usage": actual | {"source_sha256": "old-implementation"}}})
    with pytest.raises(ValueError, match="Metric implementation changed"):
        report(store, "e1")
    new = report(store, "e1", [{"plugin": "token_usage"}])
    assert next(m for m in new["metric_definitions"] if m["plugin"] == "token_usage")["implementation"] == actual
    assert store.list("report", "e1")[0]["experiment_status"] == "completed"


def test_optional_metric_load_failures_and_drift_keep_other_results(tmp_path):
    store = Store(tmp_path)
    populate(store)
    experiment = store.get("experiment", "e1")
    store.update("experiment", "e1", versions=experiment["versions"] | {"metrics": {"cost": {"source_sha256": "old-cost-source"}}})
    result = report(store, "e1", [{"plugin": "missing_optional_plugin", "version": "2.0", "required": False, "parameters": {"setting": 3}}, {"plugin": "runtime", "version": "nonexistent", "required": False}])
    assert result["counts"]["scored"] == 8
    row = result["trial_metrics"][0]
    assert row["measurement_valid"]
    for name in ("cost", "missing_optional_plugin", "runtime"):
        assert row["metrics"][name]["status"] == "unavailable"
    definition = next(m for m in result["metric_definitions"] if m["plugin"] == "missing_optional_plugin")
    assert definition["requested_version"] == "2.0"
    assert definition["parameters"] == {"setting": 3}
    assert definition["implementation"] is None
    assert definition["load_error"]


def test_required_metric_uninstalled_after_execution_retains_report(tmp_path):
    store = Store(tmp_path)
    populate(store)
    result = report(store, "e1", [{"plugin": "uninstalled_metric", "required": True}])
    assert result["counts"]["scored"] == 8
    assert all(not row["measurement_valid"] for row in result["trial_metrics"])
    assert all("uninstalled_metric" in row["missing_required_metrics"] for row in result["trial_metrics"])


def test_model_fallback_keeps_raw_score_but_excludes_comparison(tmp_path):
    store = Store(tmp_path)
    populate(store)
    store.update("attempt", "e1_b_q1_0_attempt", conditions_valid=False, control_errors=["Provider used a fallback model."])
    result = report(store, "e1")
    row = next(row for row in result["trial_metrics"] if row["trial_id"] == "e1_b_q1_0")
    assert row["metrics"]["benchmark_score"]["value"] == 1
    assert not row["measurement_valid"]
    assert "controlled:model" in row["missing_required_metrics"]
    assert result["variants"]["b"]["performance"]["unassisted"]["scored_trials"] == 3
    assert result["comparisons"][0]["groups"][0]["paired_units"] == 1


def test_benchmark_drift_preserves_scores_without_mislabeling_aggregate(tmp_path):
    store = Store(tmp_path)
    populate(store)
    experiment = store.get("experiment", "e1")
    # Counter is constructible without a data file; intentionally freeze an old
    # source identity so the newly installed aggregate must not be applied.
    config = experiment["config"] | {"benchmark": {"plugin": "counter", "version": "1.0", "split": "evaluation"}}
    store.update("experiment", "e1", config=config, versions=experiment["versions"] | {"benchmark": {"source_sha256": "old"}})
    result = report(store, "e1")
    assert result["counts"]["scored"] == 8
    assert result["variants"]["a"]["official_aggregate"]["status"] == "unavailable"
    assert "changed since planning" in result["variants"]["a"]["official_aggregate"]["reason"]


def test_missing_scores_and_sequence_dependence_are_not_hidden(tmp_path):
    store = Store(tmp_path)
    populate(store)
    store.update("attempt", "e1_a_q1_0_attempt", score=None, status="scoring_error")
    store.update("trial", "e1_a_q1_0", status="scoring_error")
    result = report(store, "e1")
    assert result["counts"]["score_coverage"] == 7 / 8
    assert result["counts"]["failed"] == 1
    assert result["comparisons"][0]["groups"][0]["paired_units"] == 1
    row = {"task_id": "q1", "sequence": "chain", "repetition": 0, "assisted": False, "measurement_valid": True, "metrics": {"benchmark_score": {"value": 1}}}
    value = _paired([row, row | {"task_id": "q2"}], [row, row | {"task_id": "q2"}], True, False)
    assert value["paired_units"] == 1
    assert value["paired_bootstrap_95_interval"] is None
