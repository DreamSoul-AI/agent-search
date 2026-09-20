from __future__ import annotations

import asyncio
from copy import deepcopy
from pathlib import Path
import threading

import pytest

from agentexp.contracts import BudgetExceeded, TaskInput
from agentexp.dreamark_adapter import DreamArkReActAgent


@pytest.fixture
def agent(monkeypatch):
    # Test the actual public DreamArk program without making it a dependency of
    # the independent framework distribution or changing product code.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    pytest.importorskip(
        "dreamark.backend.module.public.api.react_agent",
        reason="Install the optional DreamArk Python package to run its integration tests.",
        exc_type=ImportError,
    )
    return DreamArkReActAgent(max_steps=3)


class ScriptedContext:
    def __init__(self, tmp_path, responses, *, state=None, allowed=()):
        self.task = TaskInput("sample-1", "Increment the counter by two.")
        self.state = deepcopy(state or {})
        self.model = {"id": "mockllm/model", "generation": {"temperature": 0}}
        self.tools = {"allowed": list(allowed)}
        self.workdir = tmp_path
        self.responses = iter(responses)
        self.calls = []
        self.actions = []
        self.events = []
        self.thread_id = threading.get_ident()

    async def complete(self, messages, tools=None, *, owner="agent"):
        assert threading.get_ident() == self.thread_id
        self.calls.append((deepcopy(messages), deepcopy(tools)))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response

    async def act(self, name, arguments):
        assert threading.get_ident() == self.thread_id
        assert name in self.tools["allowed"]
        self.actions.append((name, deepcopy(arguments)))
        return {"counter": 2}

    def emit(self, kind, payload, *, source="agent"):
        assert threading.get_ident() == self.thread_id
        self.events.append((kind, deepcopy(payload), source))


def tool_call(name="increment"):
    return {
        "content": "", "model": "mockllm/model", "finish_reason": "tool_calls",
        "tool_calls": [{
            "id": "call-1", "function": name,
            "arguments": {"arguments": {"amount": 2}},
        }],
    }


def answer(text="2", finish_reason="stop"):
    return {"content": text, "tool_calls": [], "finish_reason": finish_reason}


async def test_real_react_program_uses_framework_model_tools_and_restorable_history(agent, tmp_path):
    context = ScriptedContext(tmp_path, [tool_call(), answer()], allowed=["increment"])
    result = await agent.run(context)

    assert result.output == "2"
    assert context.actions == [("increment", {"amount": 2})]
    assert len(context.calls) == 2
    schema = context.calls[0][1][0]["function"]
    assert schema["name"] == "increment"
    assert schema["parameters"]["properties"]["arguments"]["type"] == "object"
    assert context.calls[1][0][-1]["role"] == "tool"
    assert context.calls[1][0][-1]["tool_call_id"] == "call-1"
    assert [message["role"] for message in result.state["history"]] == [
        "system", "user", "assistant", "tool", "assistant"
    ]
    assert context.state == {}
    assert all(kind != "model_call" for kind, _, _ in context.events)
    assert len([e for e in context.events if e[0] == "agent_model_lifecycle"]) == 4

    continued = ScriptedContext(tmp_path, [answer("4")], state=result.state, allowed=["increment"])
    assert (await agent.run(continued)).output == "4"
    assert continued.calls[0][0][:-1] == result.state["history"]
    assert continued.state == result.state


async def test_unknown_tool_cannot_reach_environment(agent, tmp_path):
    context = ScriptedContext(tmp_path, [tool_call("forbidden"), answer()], allowed=["increment"])
    await agent.run(context)
    assert context.actions == []
    assert "unavailable" in context.calls[1][0][-1]["content"].lower()


@pytest.mark.parametrize("response", [answer("", "stop"), answer("partial", "length")])
async def test_incomplete_answer_is_not_committed_as_success(agent, tmp_path, response):
    context = ScriptedContext(tmp_path, [response])
    with pytest.raises(RuntimeError, match="did not finish an answer"):
        await agent.run(context)
    assert context.state == {}


async def test_model_budget_error_is_preserved(agent, tmp_path):
    context = ScriptedContext(tmp_path, [BudgetExceeded("token limit")])
    with pytest.raises(BudgetExceeded, match="token limit"):
        await agent.run(context)


async def test_cancellation_stops_outstanding_model_request(agent, tmp_path):
    started = asyncio.Event()
    stopped = asyncio.Event()

    class WaitingContext(ScriptedContext):
        async def complete(self, messages, tools=None, *, owner="agent"):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

    context = WaitingContext(tmp_path, [])
    running = asyncio.create_task(agent.run(context))
    await asyncio.wait_for(started.wait(), timeout=5)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    await asyncio.wait_for(stopped.wait(), timeout=5)
    assert context.actions == []


def test_missing_optional_package_has_actionable_error(monkeypatch):
    def missing(_name):
        raise ModuleNotFoundError("No module named 'dreamark'")

    monkeypatch.setattr("agentexp.dreamark_adapter.import_module", missing)
    with pytest.raises(ImportError, match="pip install -e.*DreamArk-repository"):
        DreamArkReActAgent()


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_step_limit_fails_before_optional_import(value):
    with pytest.raises(ValueError, match="positive integer"):
        DreamArkReActAgent(max_steps=value)
