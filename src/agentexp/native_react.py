"""Inspect's native ReAct agent with framework-owned model and environment I/O."""
from __future__ import annotations

import asyncio
import json
from importlib.metadata import version
from typing import Any

from inspect_ai.agent import AgentState, react, run
from inspect_ai.model import (
    ChatCompletionChoice, ChatMessage, ChatMessageAssistant, ChatMessageUser,
    ModelOutput,
)
from inspect_ai.tool import Tool, ToolCall, ToolDef, ToolParams
from pydantic import TypeAdapter

from .contracts import AgentResult, Capabilities, Context


class InspectReActAgent:
    """Delegate reasoning/action orchestration to inspect_ai.agent.react."""

    version = "1.1"
    capabilities = Capabilities(
        controls=frozenset({"model", "tools"}),
        evidence=frozenset({"token_usage", "runtime", "human_intervention", "model_call", "tool_call", "observation"}),
        external_side_effects=False,
        limitations=(
            "Uses Inspect react(submit=False); a model answer without tool calls ends the task.",
            "Cross-trial Agent state and mid-task checkpoints are not supported.",
        ),
    )

    def __init__(self, max_steps: int = 64):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("react max_steps must be a positive integer")
        self.max_steps = max_steps

    async def run(self, context: Context) -> AgentResult:
        if context.state:
            raise ValueError("react does not accept cross-trial state")
        definitions = _tool_definitions(context)
        tools = [_environment_tool(context, definition) for definition in definitions]
        model_calls = 0

        async def generate(state: AgentState, tools: list[Tool]) -> AgentState:
            nonlocal model_calls
            if context.cancelled():
                raise asyncio.CancelledError()
            if model_calls >= self.max_steps:
                raise RuntimeError("react step limit reached without a final answer")
            model_calls += 1
            response = await context.complete(
                [message.model_dump(mode="json", exclude_none=True) for message in state.messages],
                tools=definitions,
            )
            message = ChatMessageAssistant(
                content=response["content"],
                tool_calls=[ToolCall(**call) for call in response.get("tool_calls", [])] or None,
            )
            state.output = ModelOutput(
                model=response.get("actual_model", response.get("model", context.model["id"])),
                choices=[ChatCompletionChoice(message=message, stop_reason=response.get("finish_reason") or "stop")],
            )
            state.messages.append(message)
            return state

        raw_messages = context.task.assets.get("messages")
        messages = (
            TypeAdapter(list[ChatMessage]).validate_python(raw_messages)
            if raw_messages is not None else [ChatMessageUser(content=context.task.prompt)]
        )
        observation = await context.environment.observe()
        if observation:
            messages.append(ChatMessageUser(content="Initial observation: " + json.dumps(observation, ensure_ascii=False)))
        # react owns the loop, native tool validation/dispatch, and termination.
        # No additional model or tool execution path bypasses Context.
        state = await run(react(model=generate, tools=tools, submit=False), messages)
        if state.output.stop_reason != "stop" or not state.output.completion.strip():
            raise RuntimeError(f"react did not finish an answer: {state.output.stop_reason}")
        if state.output.message.tool_calls:
            raise RuntimeError("react stopped with pending tool calls")
        context.emit("agent_trace", {
            "implementation": "inspect_ai.agent.react", "submit": False,
            "messages": [message.model_dump(mode="json", exclude_none=True) for message in state.messages],
        })
        return AgentResult(state.output.completion)

    def provenance(self) -> dict[str, Any]:
        return {"inspect_ai_version": version("inspect-ai"), "implementation": "inspect_ai.agent.react", "submit": False}


def _tool_definitions(context: Context) -> list[dict[str, Any]]:
    supplied = {}
    for definition in context.tools.get("definitions", []):
        function = definition.get("function", definition)
        if function["name"] in supplied:
            raise ValueError(f"duplicate tool definition: {function['name']}")
        supplied[function["name"]] = function
    return [
        {"type": "function", "function": supplied.get(name, {
            "name": name,
            "description": f"Execute the benchmark environment action {name}.",
            "parameters": {"type": "object", "properties": {
                "arguments": {"type": "object", "description": "Arguments accepted by this benchmark action."},
            }, "required": ["arguments"], "additionalProperties": False},
        })}
        for name in context.tools.get("allowed", [])
    ]


def _environment_tool(context: Context, definition: dict[str, Any]) -> ToolDef:
    function = definition["function"]
    name = function["name"]
    native_schema = any(
        item.get("function", item)["name"] == name
        for item in context.tools.get("definitions", [])
    )

    async def execute(**kwargs: Any) -> Any:
        if context.cancelled():
            raise asyncio.CancelledError()
        result = await context.act(name, kwargs if native_schema else kwargs["arguments"])
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

    return ToolDef(
        execute, name=name, description=function.get("description") or name,
        parameters=ToolParams.model_validate(function.get("parameters", {"type": "object", "properties": {}})),
    )
