from __future__ import annotations

from dataclasses import asdict
from copy import deepcopy
from types import SimpleNamespace

import pytest
from inspect_ai.model import ModelOutput, get_model

from agentexp.config import ExperimentConfig
from agentexp.builtins import DirectAgent
from agentexp.contracts import TaskInput, TaskSpec
from agentexp.engine import run_attempt
from agentexp.native_react import InspectReActAgent
from agentexp.storage import Store


async def test_direct_preserves_benchmark_messages_without_mutating_input():
    original = [
        {"role": "system", "content": "Return exactly one letter."},
        {"role": "user", "content": "Which option is correct?"},
        {"role": "assistant", "content": "B"},
        {"role": "user", "content": "Now answer the actual question: A or B?"},
    ]
    captured = []

    async def generate(messages):
        captured.extend(deepcopy(messages))
        messages[-1]["content"] = "provider-side mutation"
        return "A"

    context = SimpleNamespace(task=TaskInput("task", "Flattened user-only prompt", {"messages": original}),
                              state={}, generate=generate)
    result = await DirectAgent().run(context)
    assert result.output == "A"
    assert captured[1:] == original
    assert original[-1]["content"] == "Now answer the actual question: A or B?"
    assert not any(message["content"] == "Flattened user-only prompt" for message in captured)


def prepare(tmp_path, monkeypatch, outputs, *, max_steps=8, execution=None, assets=None):
    config = ExperimentConfig.model_validate({
        "name": "native-react-test",
        "benchmark": {"plugin": "counter", "parameters": {"targets": [2]}},
        "variants": [{"id": "react", "agent": {"plugin": "react", "parameters": {"max_steps": max_steps}}}],
        "shared": {"tools": {"allowed": ["add"]}},
        "execution": execution or {},
    }).model_dump(mode="json")
    store = Store(tmp_path)
    task = TaskSpec("counter-0", "Change the counter from zero to two.", 2,
                    assets=assets or {}, environment={"initial": 0})
    store.put("experiment", "exp_test", {"id": "exp_test", "config": config, "tasks": [asdict(task)], "protocol": "counter/1"})
    store.put("trial", "trial_test", {"id": "trial_test", "task_id": task.id, "variant_id": "react", "repetition": 0}, "exp_test")
    store.put("attempt", "attempt_test", {"id": "attempt_test", "experiment_id": "exp_test", "trial_id": "trial_test", "status": "queued", "input_state": {}}, "trial_test")
    model = get_model("mockllm/model", custom_outputs=outputs, memoize=False)
    monkeypatch.setattr("agentexp.engine.get_model", lambda *args, **kwargs: model if args else get_model())
    return store


async def test_native_react_uses_real_tool_loop_and_records_each_call_once(tmp_path, monkeypatch):
    store = prepare(tmp_path, monkeypatch, [
        ModelOutput.for_tool_call("mockllm/model", "add", {"arguments": {"amount": 2}}),
        ModelOutput.from_content("mockllm/model", "The counter is 2."),
    ])
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "completed", result
    assert result["score"]["value"] == 1
    events = store.events("attempt_test")
    calls = [event["data"] for event in events if event["kind"] == "model_call"]
    actions = [event["data"] for event in events if event["kind"] == "tool_call"]
    assert len(calls) == 2
    assert len(actions) == 1 and actions[0]["name"] == "add"
    started = next(event["data"] for event in events if event["kind"] == "tool_call_started")
    assert started["arguments"] == {"amount": 2}
    trace = next(event["data"] for event in events if event["kind"] == "agent_trace")
    assert trace["implementation"] == "inspect_ai.agent.react"
    assert any(message["role"] == "tool" and message["function"] == "add" for message in trace["messages"])
    assert result["cleanup_confirmed"]


async def test_native_react_preserves_original_prompt_and_tool_schema(tmp_path, monkeypatch):
    from agentexp.engine import ExecutionContext
    initialize = ExecutionContext.__init__

    def with_definitions(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        self.tools["definitions"] = [{"type": "function", "function": {
            "name": "add", "description": "Add an integer to the counter.",
            "parameters": {"type": "object", "properties": {"amount": {
                "type": "integer", "description": "Amount to add.",
            }}, "required": ["amount"], "additionalProperties": False},
        }}]

    monkeypatch.setattr(ExecutionContext, "__init__", with_definitions)
    store = prepare(tmp_path, monkeypatch, [
        ModelOutput.for_tool_call("mockllm/model", "add", {"amount": 2}),
        ModelOutput.from_content("mockllm/model", "done"),
    ], assets={"messages": [{"role": "system", "content": "Preserve benchmark instructions."},
                           {"role": "user", "content": "Add exactly two."}]})
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "completed", result
    assert result["score"]["value"] == 1
    first = next(event["data"] for event in store.events("attempt_test") if event["kind"] == "model_call_started")
    assert any(message["role"] == "system" and message["content"] == "Preserve benchmark instructions." for message in first["messages"])
    assert first["tools"][0]["function"]["parameters"]["properties"]["amount"]["type"] == "integer"


async def test_unknown_tool_is_rejected_by_inspect_without_environment_action(tmp_path, monkeypatch):
    store = prepare(tmp_path, monkeypatch, [
        ModelOutput.for_tool_call("mockllm/model", "host_shell", {"command": "forbidden"}),
        ModelOutput.from_content("mockllm/model", "Unable to complete."),
    ])
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "completed", result
    assert result["score"]["value"] == 0
    assert not any(event["kind"] == "tool_call" for event in store.events("attempt_test"))


async def test_step_limit_prevents_another_model_call(tmp_path, monkeypatch):
    store = prepare(tmp_path, monkeypatch, [
        ModelOutput.for_tool_call("mockllm/model", "add", {"arguments": {"amount": 2}}),
        ModelOutput.from_content("mockllm/model", "Must not run."),
    ], max_steps=1)
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "error", result
    assert "step limit" in result["error"]["message"]
    assert "score" not in result
    assert len([e for e in store.events("attempt_test") if e["kind"] == "model_call"]) == 1
    assert result["cleanup_confirmed"]


async def test_budget_failure_is_preserved_before_tool_execution(tmp_path, monkeypatch):
    store = prepare(tmp_path, monkeypatch, [
        ModelOutput.for_tool_call("mockllm/model", "add", {"arguments": {"amount": 2}}),
    ], execution={"budget": {"max_tokens_per_trial": 1}})
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "budget_exceeded", result
    assert "score" not in result
    assert not any(event["kind"] == "tool_call" for event in store.events("attempt_test"))
    assert result["cleanup_confirmed"]


@pytest.mark.parametrize("content,reason", [("", "stop"), ("partial answer", "max_tokens")])
async def test_empty_or_truncated_answer_is_not_scored(tmp_path, monkeypatch, content, reason):
    store = prepare(tmp_path, monkeypatch, [ModelOutput.from_content("mockllm/model", content, reason)])
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "error", result
    assert "did not finish" in result["error"]["message"]
    assert "score" not in result
    assert result["cleanup_confirmed"]


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_step_limit_is_validated(value):
    with pytest.raises(ValueError, match="positive integer"):
        InspectReActAgent(max_steps=value)
