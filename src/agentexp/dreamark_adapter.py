"""Optional adapter for DreamArk's public ReAct program.

The evaluation environment owns every exposed tool. DreamArk's application
runtime, model catalog, product databases, and bundled tools are not started.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError, Future
from copy import deepcopy
from importlib import import_module
import json
import hashlib
import inspect
from pathlib import Path
from importlib.metadata import version
from threading import Lock
from typing import Any, Awaitable, Callable, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .contracts import AgentResult, Capabilities, Context, JSON

T = TypeVar("T")


class _ActionArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arguments: dict[str, Any] = Field(
        default_factory=dict, description="Arguments accepted by this benchmark action."
    )


class _ThreadBridge:
    """Run framework operations on their owning event loop from a sync agent."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.lock = Lock()
        self.stopped = False
        self.pending: set[Future] = set()

    def call(self, operation: Callable[[], Awaitable[T]]) -> T:
        with self.lock:
            if self.stopped:
                raise asyncio.CancelledError()
            future = asyncio.run_coroutine_threadsafe(operation(), self.loop)
            self.pending.add(future)
        try:
            return future.result()
        except CancelledError as exc:
            raise asyncio.CancelledError() from exc
        finally:
            with self.lock:
                self.pending.discard(future)

    def stop(self) -> None:
        with self.lock:
            self.stopped = True
            pending = list(self.pending)
        for future in pending:
            future.cancel()


class DreamArkReActAgent:
    version = "1.0"
    capabilities = Capabilities(
        controls=frozenset({"model", "tools"}),
        evidence=frozenset({"token_usage", "runtime", "human_intervention", "model_call", "tool_call", "observation", "state"}),
        state=True,
        external_side_effects=False,
        checkpoint=False,
        limitations=(
            "Tool arguments are wrapped in an arguments object; tools run only through the benchmark environment.",
            "State contains conversation history; resuming inside an unfinished turn is unsupported.",
        ),
    )

    def __init__(self, max_steps: int = 32):
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("dreamark_react max_steps must be a positive integer")
        self.max_steps = max_steps
        try:
            self.api = import_module("dreamark.backend.module.public.api.react_agent")
        except ImportError as exc:
            raise ImportError(
                "dreamark_react requires the optional DreamArk Python package and its "
                "dependencies in the evaluation environment. Install it with "
                "`python -m pip install -e <DreamArk-repository>/python`. "
                "Other agentexp agents do not require DreamArk."
            ) from exc

    async def run(self, context: Context) -> AgentResult:
        api = self.api
        bridge = _ThreadBridge(asyncio.get_running_loop())

        async def emit(kind: str, payload: JSON) -> None:
            context.emit(kind, payload, source="dreamark_react")

        def on_event(payload: JSON) -> None:
            bridge.call(lambda: emit("agent_trace", deepcopy(payload)))

        # Framework model calls own usage accounting. ReAct lifecycle events are
        # retained as agent evidence, never re-emitted as additional model usage.
        def on_model_call(payload: JSON) -> None:
            bridge.call(lambda: emit("agent_model_lifecycle", deepcopy(payload)))

        class ModelClient:
            history: list[JSON]

            def __init__(self) -> None:
                self.history = []

            def complete(self, *, messages, tools, **_kwargs):
                payloads = [message.to_payload() for message in messages]
                response = bridge.call(
                    lambda: context.complete(
                        payloads, tools=[tool.to_payload() for tool in tools]
                    )
                )
                calls = tuple(
                    api.ReActToolCall(
                        call_id=call["id"],
                        name=call["function"],
                        arguments=call["arguments"],
                    )
                    for call in response.get("tool_calls", [])
                )
                content = response["content"]
                self.history = deepcopy(payloads)
                self.history.append(
                    api.ReActMessage(
                        role="assistant", content=content, tool_calls=calls
                    ).to_payload()
                )
                return api.ReActModelResponse(
                    assistant_content=content,
                    tool_calls=calls,
                    metadata={
                        key: response[key]
                        for key in ("model", "finish_reason")
                        if key in response
                    },
                )

        client = ModelClient()
        registry = api.ReActToolRegistry()
        for name in context.tools.get("allowed", []):
            def handle(arguments, _tool_context, _call_id, *, action=name):
                result = bridge.call(lambda: context.act(action, arguments["arguments"]))
                return api.ReActObservation(
                    content=result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                )

            registry.register(
                api.ReActToolSpec(
                    name=name,
                    description=f"Execute the benchmark environment action {name}.",
                    args_model=_ActionArguments,
                    handler=handle,
                )
            )

        history = self._history(context.state)
        if not history:
            history = [
                api.ReActMessage(
                    role="system", content=api.render_react_system_prompt("react_decision")
                )
            ]
        tool_context = api.ReActToolContext(
            session_id=f"agentexp_{uuid4().hex}",
            turn_id=f"agentexp_{uuid4().hex}",
            workspace_root=str(context.workdir),
            execution_target="agentexp",
            model_hint=context.model["id"],
        )
        program = api.ReActAgentProgram(model_client=client)
        try:
            result = await asyncio.to_thread(
                program.run_turn,
                user_content=context.task.prompt,
                history=history,
                tool_registry=registry,
                tool_context=tool_context,
                think_controller=api.PromptThinkController(),
                generation_config=deepcopy(context.model.get("generation", {})),
                max_steps=self.max_steps,
                event_callback=on_event,
                model_call_callback=on_model_call,
            )
            context.emit("agent_trace_result", result.trace, source="dreamark_react")
            if result.stop_reason != "final_answer" or not result.final_text.strip():
                raise RuntimeError(f"DreamArk ReAct did not finish an answer: {result.stop_reason}")
            return AgentResult(result.final_text, {"history": client.history})
        finally:
            bridge.stop()

    def provenance(self) -> JSON:
        symbols = ("ReActAgentProgram", "ReActMessage", "ReActToolRegistry", "ReActToolSpec", "ReActModelResponse", "PromptThinkController", "render_react_system_prompt")
        paths = {Path(inspect.getfile(getattr(self.api, name))) for name in symbols}
        return {"dreamark_version": version("dreamark"), "sources": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}}

    def _history(self, state: JSON) -> list[Any]:
        if set(state) - {"history"}:
            raise ValueError("dreamark_react state supports only the history field")
        history = state.get("history", [])
        if not isinstance(history, list):
            raise ValueError("dreamark_react history must be a list")
        messages = []
        for message in history:
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise ValueError("dreamark_react history messages require text content")
            if message.get("role") not in {"system", "user", "assistant", "tool"}:
                raise ValueError("dreamark_react history contains an invalid role")
            calls = tuple(
                self.api.ReActToolCall(
                    call_id=call["id"], name=call["function"]["name"],
                    arguments=deepcopy(call["function"]["arguments"]),
                )
                for call in message.get("tool_calls", [])
            )
            messages.append(
                self.api.ReActMessage(
                    role=message["role"], content=message["content"],
                    name=message.get("name"), tool_call_id=message.get("tool_call_id"),
                    tool_calls=calls,
                )
            )
        return messages
