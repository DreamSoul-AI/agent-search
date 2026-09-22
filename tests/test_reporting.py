import copy
import json

import pytest

from agentexp.reporter import build_report, paired_differences
from agentexp.runner import run_experiment
from agentexp.storage import read_json
from tests.test_experiments import rewrite


def test_agent_evaluator_fees_are_separate(make_manifest, endpoint):
    url, requests = endpoint
    path, config = make_manifest(agent="agentexp.solvers.react:create_agent", base_url=url, repetitions=1)
    config["benchmarks"][0]["factory"] = "tests.plugins:judged_task"
    config["benchmarks"][0]["score"] = {"scorer": "judged", "metric": "accuracy"}
    billing = path.parent / "billing.json"
    billing.write_text(json.dumps({"currency": "USD", "version": "test", "models": {
        "openai-api/agentexp/test-model": {"input": 1, "output": 2}}}), encoding="utf-8")
    config["cost"] = {"billing_file": str(billing)}
    rewrite(path, config)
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
    config["variants"][0]["model"]["api_key_env"] = "AGENTEXP_TEST_KEY"
    rewrite(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    report = build_report([run])
    assert marker not in json.dumps(report)
    assert all(p.read_text(encoding="utf-8") == "[REDACTED]" for p in (run / "artifacts").rglob("secret.txt"))


def test_changed_metric_not_executed(make_manifest, monkeypatch):
    path, config = make_manifest()
    config["metrics"]["custom"] = [{"name": "count", "function": "tests.plugins:custom_metric"}]
    rewrite(path, config)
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
    config["variants"][1]["agent_params"] = {"answer": "wrong"}
    rewrite(path, config)
    run, code = run_experiment(path)
    report = build_report([run])
    delta = report["comparisons"][0]["deltas"]["primary"]
    assert delta["sample_ids"] == ["b", "c"]
    assert delta["coverage"] == pytest.approx(2 / 3)
    assert delta["absolute"] == -100
    assert delta["unit"] == "percentage points"
    assert delta["subset"] is True
