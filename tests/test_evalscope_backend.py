"""Native protocol import tests; optional integration runs in EvalScope's venv."""
from __future__ import annotations

import copy
import json

import pytest

from agentexp.evalscope_backend import _events, _local_data_identity, _task_options, catalog, check, collect_results, evaluate


def request():
    variant = {"id": "baseline", "agent": {"plugin": "native", "parameters": {}}}
    return {"variant": variant, "config": {
        "benchmark": {"backend": "evalscope", "plugin": "general_mcq", "parameters": {}, "options": {}},
        "shared": {"model": {"id": "mockllm/model", "generation": {}}},
        "execution": {"repetitions": 2, "seed": 7, "concurrency": 1},
        "variants": [variant],
    }}


def write_rows(directory, name, rows):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_options_preserve_native_parameters_and_block_control_overrides(tmp_path):
    data = request()
    data["config"]["benchmark"].update(plugin="a_new_upstream_dataset", parameters={"subset_list": ["hard"]})
    data["config"]["benchmark"]["options"] = {"limit": 2, "model_args": {"revision": "pinned"}}
    original = copy.deepcopy(data)
    options, imports = _task_options(data, tmp_path)
    assert data == original
    assert options["datasets"] == ["a_new_upstream_dataset"]
    assert options["dataset_args"] == {"a_new_upstream_dataset": {"subset_list": ["hard"]}}
    assert options["model_args"] == {"revision": "pinned"}
    assert options["repeats"] == 2 and imports == []
    data["config"]["benchmark"]["options"]["model"] = "a-different-model"
    with pytest.raises(ValueError, match="framework fields"):
        _task_options(data, tmp_path)


def test_credentials_are_resolved_only_in_worker(tmp_path, monkeypatch):
    data = request()
    data["config"]["benchmark"]["options"]["api_key_env"] = "AGENTEXP_TEST_KEY"
    with pytest.raises(ValueError, match="not set"):
        _task_options(data, tmp_path)
    monkeypatch.setenv("AGENTEXP_TEST_KEY", "fixture-key")
    options, _ = _task_options(data, tmp_path)
    assert options["api_key"] == "fixture-key"
    assert "api_key" not in data["config"]["benchmark"]["options"]


def test_multi_turn_trace_usage_is_not_double_counted():
    prediction = {"messages": [{"id": "a", "role": "assistant", "model": "actual-model", "content": "thinking"}],
                  "model_output": {"usage": {"input_tokens": 999, "output_tokens": 999, "total_tokens": 1998}},
                  "agent_trace": {"events": [
                      {"type": "model_generate", "message_id": "a", "token_usage": {"input": 10, "output": 2, "total": 12}},
                      {"type": "tool_call", "payload": {"name": "bash"}},
                      {"type": "model_generate", "token_usage": None},
                  ]}}
    events = _events(prediction, {}, "configured-model")
    calls = [event["data"] for event in events if event["kind"] == "model_call"]
    assert len(calls) == 2
    assert calls[0]["usage"]["total_tokens"] == 12
    assert calls[0]["actual_model"] == "actual-model"
    assert calls[1]["usage"] is None
    assert len([event for event in events if event["kind"] == "native_trace"]) == 3


def test_fewshot_assistant_messages_are_not_counted_as_model_calls():
    prediction = {"messages": [
        {"id": "fewshot", "role": "assistant", "content": "example answer"},
        {"id": "answer", "role": "assistant", "source": "generate", "content": "actual answer"}],
        "model_output": {"choices": [{"message": {"id": "answer"}}],
                         "usage": {"input_tokens": 20, "output_tokens": 3, "total_tokens": 23}}}
    calls = [event for event in _events(prediction, {}, "model") if event["kind"] == "model_call"]
    assert len(calls) == 1 and calls[0]["data"]["usage"]["total_tokens"] == 23


def test_external_terminal_envelope_does_not_prove_a_model_call():
    prediction = {"messages": [], "agent_trace": {"framework": "custom-runner", "events": []},
                  "model_output": {"model": "configured-model", "metadata": {"source": "agent.external"},
                                   "choices": [{"message": {"content": "black-box result"}}]}}
    events = _events(prediction, {}, "configured-model")
    assert not any(event["kind"] == "model_call" for event in events)
    assert next(event["data"] for event in events if event["kind"] == "native_model_output") == prediction["model_output"]


def test_native_results_preserve_repeats_exclusions_and_official_report(tmp_path):
    write_rows(tmp_path / "predictions" / "model", "anything_hard.jsonl", [
        {"index": 0, "model_output": {"choices": [{"message": {"content": "incorrect"}}]}},
        {"index": 1, "model_output": {"choices": [{"message": {"content": "not scored"}}]}},
    ])
    write_rows(tmp_path / "reviews" / "model", "anything_hard.jsonl", [
        {"index": 0, "sample_score": {"group_id": 0, "generation_index": 0,
            "score": {"value": {"aux": 20, "accuracy": 0}, "main_score_name": "accuracy", "status": "success"}}},
        {"index": 1, "sample_score": {"group_id": 0, "generation_index": 1,
            "score": {"value": {"accuracy": 0}, "status": "transport_error"}}},
    ])
    (tmp_path / "reports").mkdir()
    report = {"primary_metric": {"name": "accuracy"}, "execution_summary": {"incomplete": True}}
    (tmp_path / "reports" / "anything.json").write_text(json.dumps(report), encoding="utf-8")
    result = collect_results(tmp_path, "anything", "model", 2)
    first, second = result["samples"]
    assert first["task_id"] == second["task_id"] == "anything/hard/0"
    assert [first["repetition"], second["repetition"]] == [0, 1]
    assert first["status"] == "completed" and first["score"]["value"] == 0
    assert second["status"] == "scoring_error" and second["score"]["value"] is None
    assert first["runtime_seconds"] is None
    assert result["official"] == {"reports/anything.json": report} or result["official"] == {"reports\\anything.json": report}


def test_duplicate_native_id_fails_instead_of_overwriting(tmp_path):
    write_rows(tmp_path / "predictions", "b_s.jsonl", [{"index": 0}, {"index": 0}])
    with pytest.raises(ValueError, match="Duplicate"):
        collect_results(tmp_path, "b", "model")


@pytest.mark.parametrize("main_score_name", [None, "nonexistent"])
def test_multiple_metrics_without_valid_primary_keep_scalar_unknown(tmp_path, main_score_name):
    values = {"accuracy": 0.5, "quality": 0.8}
    write_rows(tmp_path / "reviews", "b_s.jsonl", [{"index": 0, "sample_score": {
        "score": {"value": values, "main_score_name": main_score_name, "status": "success"}}}])
    result = collect_results(tmp_path, "b", "model")
    sample = result["samples"][0]
    assert sample["status"] == "completed"
    assert sample["score"]["value"] is None and sample["score"]["metric"] is None
    assert sample["score"]["details"]["score"]["value"] == values
    assert "main_score_name" in sample["score"]["unavailable_reason"]


def test_local_data_change_changes_provenance(tmp_path):
    source = tmp_path / "tasks.jsonl"
    source.write_text('{"question": "original"}', encoding="utf-8")
    first = _local_data_identity(str(tmp_path))
    source.write_text('{"question": "modified"}', encoding="utf-8")
    assert _local_data_identity(str(tmp_path))["sha256"] != first["sha256"]


def test_real_evalscope_catalog_and_preflight_do_not_load_tasks(tmp_path, monkeypatch):
    pytest.importorskip("evalscope")
    from evalscope.api.benchmark import DefaultDataAdapter
    monkeypatch.setattr(DefaultDataAdapter, "load_dataset", lambda self: pytest.fail("preflight loaded data"))
    data = request()
    result = check(data)
    assert result["errors"] == []
    assert result["versions"]["evalscope"] == "1.12.0"
    names = {item["name"] for item in catalog()}
    assert {"general_mcq", "gsm8k", "deep_swe"} <= names
    assert len(names) > 100
    assert any("execution.timeout_seconds is not mapped" in warning for warning in result["warnings"])


def test_native_timeout_and_version_claims_are_not_inferred(tmp_path):
    pytest.importorskip("evalscope")
    data = request()
    data["config"]["execution"]["timeout_seconds"] = 0.1
    options, _ = _task_options(data, tmp_path)
    assert "timeout" not in options and "timeout" not in options["generation_config"]
    data["config"]["benchmark"]["version"] = "nonexistent"
    assert "evaluation version" in check(data)["errors"][0]
    data["config"]["benchmark"].pop("version")
    data["variant"]["agent"]["version"] = "nonexistent"
    assert "Native Agent version" in check(data)["errors"][0]


def test_real_evalscope_rejects_agent_override_for_bespoke_loop():
    pytest.importorskip("evalscope")
    data = request()
    data["config"]["benchmark"]["plugin"] = "deep_swe"
    data["variant"]["agent"]["parameters"]["agent_config"] = {"mode": "native", "strategy": "react"}
    result = check(data)
    assert result["errors"] and "own inference loop" in result["errors"][0]


def test_real_evalscope_runs_original_loader_score_and_aggregate(tmp_path):
    pytest.importorskip("evalscope")
    data = request()
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(json.dumps({"id": "q1", "question": "One plus one?", "A": "2", "B": "3", "answer": "A"}) + "\n", encoding="utf-8")
    data["config"]["benchmark"]["parameters"]["local_path"] = str(dataset)
    result = evaluate(data, tmp_path / "output")
    assert result["status"] == "completed", result.get("error")
    assert len(result["samples"]) == 2
    assert result["planned_samples"] == 2
    assert {sample["repetition"] for sample in result["samples"]} == {0, 1}
    assert len({sample["task_id"] for sample in result["samples"]}) == 1
    assert all(sample["score"]["value"] == 0 for sample in result["samples"])
    assert result["official"]["run_task"]["general_mcq"]
    assert any(artifact["kind"] == "evalscope_reviews" for artifact in result["artifacts"])
    with pytest.raises(ValueError, match="fresh attempt"):
        evaluate(data, tmp_path / "output")


def test_real_evalscope_second_builtin_benchmark_uses_its_native_metric(tmp_path):
    pytest.importorskip("evalscope")
    data = request()
    dataset = tmp_path / "qa.jsonl"
    dataset.write_text(json.dumps({"question": "Repeat the default fixture sentence.",
                                  "answer": "Default output from mockllm/model"}) + "\n", encoding="utf-8")
    data["config"]["benchmark"].update(plugin="general_qa", parameters={"local_path": str(dataset), "metric_list": ["Rouge"]})
    data["config"]["execution"]["repetitions"] = 1
    result = evaluate(data, tmp_path / "output")
    assert result["status"] == "completed", result.get("error")
    assert result["samples"][0]["score"]["metric"] == "Rouge-L-R"
    assert result["samples"][0]["score"]["value"] == 1
    assert result["official"]["run_task"]["general_qa"]


def test_real_evalscope_native_react_preserves_trace(tmp_path):
    pytest.importorskip("evalscope")
    data = request()
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(json.dumps({"question": "One plus one?", "A": "2", "B": "3", "answer": "A"}) + "\n", encoding="utf-8")
    data["config"]["benchmark"]["parameters"]["local_path"] = str(dataset)
    data["config"]["execution"]["repetitions"] = 1
    data["variant"]["agent"]["parameters"]["agent_config"] = {"mode": "native", "strategy": "react", "max_steps": 2}
    result = evaluate(data, tmp_path / "output")
    assert result["status"] == "completed", result.get("error")
    trace = result["samples"][0]["native"]["prediction"]["agent_trace"]
    assert trace["framework"] in {None, "native"} and trace["strategy"] == "react"
    assert len([event for event in trace["events"] if event["type"] == "model_generate"]) == 2


def test_real_evalscope_discovers_custom_registry_without_framework_code(tmp_path, monkeypatch):
    pytest.importorskip("evalscope")
    data = request()
    module = tmp_path / "evalscope_test_extension.py"
    module.write_text('''
import copy
import httpx
from evalscope.api.registry import BENCHMARK_REGISTRY, register_benchmark, register_runner, register_environment
from evalscope.api.agent import AgentEnvironment
from evalscope.agent.external.runners.base import AgentRunner, AgentRunResult

meta = copy.deepcopy(BENCHMARK_REGISTRY["general_mcq"])
meta.name = "agentexp_fixture_unlisted"
register_benchmark(meta)(meta.data_adapter)

@register_environment("agentexp-fixture-memory")
class MemoryEnvironment(AgentEnvironment):
    name = "agentexp-fixture-memory"
    async def exec(self, cmd, **kwargs):
        raise AssertionError("fixture never invokes local commands")
    async def close(self):
        pass

@register_runner("agentexp-fixture-runner")
class FixtureRunner(AgentRunner):
    def __init__(self, model_name="", **kwargs):
        self.model_name = model_name
    async def setup(self, env):
        pass
    async def run(self, task, env, bridge):
        async with httpx.AsyncClient() as client:
            response = await client.post(bridge.base_url + "/openai/v1/chat/completions",
                headers={"Authorization": "Bearer " + bridge.trial_token},
                json={"model": self.model_name, "messages": [{"role": "user", "content": task.instruction}]})
            response.raise_for_status()
            return AgentRunResult(output=response.json()["choices"][0]["message"]["content"])
''', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(json.dumps({"question": "One plus one?", "A": "2", "B": "3", "answer": "A"}) + "\n", encoding="utf-8")
    data["config"]["benchmark"].update(plugin="agentexp_fixture_unlisted", parameters={"local_path": str(dataset)})
    data["config"]["execution"]["repetitions"] = 1
    data["variant"]["agent"]["parameters"] = {
        "imports": ["evalscope_test_extension"],
        "agent_config": {"mode": "external", "framework": "agentexp-fixture-runner", "environment": "agentexp-fixture-memory"},
    }
    checked = check(data)
    assert checked["errors"] == []
    assert checked["capabilities"]["baseline"]["controls"] == []
    assert any("requirements.controlled_variables: []" in warning for warning in checked["warnings"])
    result = evaluate(data, tmp_path / "output")
    assert result["status"] == "completed", result.get("error")
    sample = result["samples"][0]
    assert sample["task_id"].startswith("agentexp_fixture_unlisted/")
    assert sample["native"]["prediction"]["agent_trace"]["framework"] == "agentexp-fixture-runner"
    assert sample["runtime_seconds"] is not None
    assert any(event["kind"] == "model_call" for event in sample["events"])
    assert "token_usage" not in result["capabilities"]["evidence"]
