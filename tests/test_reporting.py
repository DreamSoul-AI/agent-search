import json

import pytest

from agentexp.reporter import build_report
from agentexp.runner import run_experiment
from agentexp.storage import read_json
from tests.conftest import write_experiment, edit_registry


def test_report_reads_logs_and_aggregates_once(make_manifest, monkeypatch):
    import agentexp.metrics as metrics
    import agentexp.reporter as reporter
    from agentexp.markdown_report import render_markdown

    path, _ = make_manifest(variants=2, repetitions=1)
    run, code = run_experiment(path)
    assert code == 0
    native_read, native_create = reporter.read_eval_log, metrics.registry_create
    reads, aggregates = [], []

    def read(path):
        reads.append(path)
        return native_read(path)

    def create(kind, name, **params):
        compute = native_create(kind, name, **params)
        def measured(scores):
            aggregates.append(name)
            return compute(scores)
        return measured

    monkeypatch.setattr(reporter, "read_eval_log", read)
    monkeypatch.setattr(metrics, "registry_create", create)
    report = build_report([run])
    primary = report["tables"][0]["score_spec"]["metric"]
    assert aggregates.count(primary) == 2  # One per variant, including paired comparisons.
    assert len(reads) == len(set(reads)) == 2
    markdown = render_markdown(report, run / "render-test")
    assert len(reads) == 2
    assert all(row["detail"]["final"] == "42" for table in report["tables"] for row in table["rows"])
    assert "42" in markdown
    build_report([run])
    assert aggregates.count(primary) == 4  # No process-global or persistent metric cache.


def test_aggregate_reuse_preserves_paths_subsets_and_metadata(monkeypatch):
    from agentexp.metrics import primary_metric
    calls = []
    def create(kind, name, **params):
        def compute(scores):
            calls.append(scores)
            return {"sum": sum(s.score.value * s.sample_metadata["weight"] for s in scores) * params["scale"],
                    "count": len(scores)}
        return compute
    monkeypatch.setattr("agentexp.metrics.registry_create", create)
    rows = [{"sample_id": sid, "score": {"value": value}, "sample_metadata": {"weight": 1}}
            for sid, value in (("a", 1), ("b", 3))]
    spec = {"metric": "fixture", "metric_params": {"scale": 2}, "reducer": "mean", "path": ["sum"]}
    cache = {}
    assert primary_metric(rows, spec, 1, aggregate_cache=cache)["value"] == 8
    all_values = primary_metric(rows, {**spec, "path": []}, 1, allow_structured=True, aggregate_cache=cache)
    assert all_values["value"] == {"sum": 8, "count": 2} and len(calls) == 1
    all_values["value"]["sum"] = -1  # A consumer cannot mutate a cached result.
    assert primary_metric(rows, spec, 1, aggregate_cache=cache)["value"] == 8
    assert primary_metric(rows[:1], spec, 1, aggregate_cache=cache)["value"] == 2
    rows[0]["sample_metadata"]["weight"] = 2
    assert primary_metric(rows, spec, 1, aggregate_cache=cache)["value"] == 10
    assert primary_metric(rows, {**spec, "metric_params": {"scale": 3}}, 1, aggregate_cache=cache)["value"] == 15
    assert len(calls) == 4


def test_agent_evaluator_fees_are_separate(make_manifest, endpoint):
    url, requests = endpoint
    path, config = make_manifest(agent="agentexp.agents.react:create_agent", base_url=url, repetitions=1)
    with edit_registry(path, "benchmarks") as registry:
        registry["custom"]["tiny"]["factory"] = "tests.plugins:judged_task"
    config["benchmark_overrides"] = {"tiny": {"primary": {"scorer": "judged", "metric": "accuracy"}}}
    billing = path.parent / "billing.json"
    billing.write_text(json.dumps({"currency": "USD", "version": "test", "models": {
        "openai-api/agentexp/test-model": {"input": 1, "output": 2}}}), encoding="utf-8")
    config["cost"] = {"billing_file": str(billing)}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    table = build_report([run])["tables"][0]
    assert len(requests) == 4
    assert table["metrics"]["tokens"]["by_role"] == {"Agent": 26, "Evaluator": 26, "unknown": 0}
    fees = table["metrics"]["api_fees"]
    assert fees["by_role"]["Agent"] == pytest.approx(0.000032)
    assert fees["by_role"]["Evaluator"] == pytest.approx(0.000032)
    assert all(call["raw_usage"]["total_tokens"] == 13 for call in table["calls"])


def test_secrets_redacted_before_native_persistence(make_manifest, monkeypatch):
    marker = "dummy-test-credential-unique"
    monkeypatch.setenv("AGENTEXP_TEST_KEY", marker)
    path, config = make_manifest(params={"secret_env": "AGENTEXP_TEST_KEY"})
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"]["api_key_env"] = "AGENTEXP_TEST_KEY"
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    report = build_report([run])
    assert marker not in json.dumps(report)
    assert all(p.read_text(encoding="utf-8") == "[REDACTED]" for p in (run / "artifacts").rglob("secret.txt"))


def test_changed_metric_not_executed(make_manifest, monkeypatch):
    path, config = make_manifest()
    config["metrics"]["custom"] = [{"name": "count", "function": "tests.plugins:custom_metric"}]
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0
    import agentexp.metrics
    import agentexp.storage
    monkeypatch.setattr(agentexp.storage, "entry_fingerprint", lambda entry: {"changed": True})
    monkeypatch.setattr(agentexp.metrics, "load_entry", lambda entry: pytest.fail("Changed metric must not run"))
    assert build_report([run])["tables"][0]["metrics"]["count"]["value"] is None


def test_partial_comparison_uses_id_intersection(make_manifest):
    path, config = make_manifest(variants=2, params={"failure": True}, repetitions=1,
        samples=[{"id": "a", "input": "fail", "target": "42"}, {"id": "b", "input": "ok", "target": "42"}, {"id": "c", "input": "ok", "target": "42"}])
    config["agent_overrides"] = {"v1": {"params": {"failure": False, "answer": "wrong"}}}
    write_experiment(path, config)
    run, code = run_experiment(path)
    report = build_report([run])
    delta = report["comparisons"][0]["deltas"]["primary"]
    assert delta["sample_ids"] == ["b", "c"]
    assert delta["coverage"] == pytest.approx(2 / 3)
    assert delta["absolute"] == -100
    assert delta["unit"] == "percentage points"
    assert delta["subset"] is True
