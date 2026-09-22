"""Cooperative bridge from the synchronous kernel to Inspect's async context."""
from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import threading
import time

from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageTool, ChatMessageUser, execute_tools
from inspect_ai.tool import ToolCall, ToolDef

from app.lifelong_react_app.backend.kernel.models.chat import ModelCancelled, ModelProtocolError
from app.lifelong_react_app.backend.kernel.models.function_bridge import FunctionToolBridge
from app.lifelong_react_app.backend.kernel.protocol import FunctionToolCall, FunctionToolSpec, ToolResult
from app.lifelong_react_app.backend.kernel.runtime.step.types import ModelResponse
from app.lifelong_react_app.backend.kernel.tools.registry import ToolRegistry
from app.lifelong_react_app.backend.kernel.tools.runtime import ToolRuntime

from . import COGNITIVE_TOOLS, specifications


class ModelBridge:
    def __init__(self, context, done):
        self.context = context
        self.done = done
        self.loop = asyncio.get_running_loop()
        self.pending = set()
        self.lock = threading.Lock()
        self.cancelled = False
        self.outputs = {}
        self.submission = None

    def fail(self, exc):
        def notify():
            if not self.done.done():
                self.done.set_exception(exc)
        self.loop.call_soon_threadsafe(notify)

    def call(self, coroutine):
        with self.lock:
            if self.cancelled:
                coroutine.close()
                raise ModelCancelled("Evaluation stopped")
            future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
            self.pending.add(future)
        try:
            return future.result()
        except concurrent.futures.CancelledError as exc:
            raise ModelCancelled("Evaluation stopped") from exc
        except ModelProtocolError:
            # Preserve the real kernel's protocol-recovery loop.
            raise
        except Exception as exc:
            # The continuous runtime must not retry an exhausted Inspect budget.
            self.fail(exc)
            raise ModelCancelled("Evaluation model/tool call failed") from exc
        finally:
            with self.lock:
                self.pending.discard(future)

    def event(self, kind, payload, call_id=None):
        async def record():
            self.context.emit_event(kind, payload, call_id=call_id)
            if kind == "tool_result" and payload["name"] == "finish_task" and not payload["is_error"] and not self.done.done():
                self.done.set_result(self.submission)
        self.call(record())

    def complete(self, messages, tools, *, on_event=None):
        return self.call(self._complete(messages, tools))

    async def _complete(self, messages, specs):
        codec = FunctionToolBridge(specs)
        converted = []
        for message in codec.encode_messages(messages):
            role, content = message["role"], message["content"]
            if role == "assistant":
                calls = [ToolCall(id=c["id"], function=c["function"]["name"], arguments=c["function"]["arguments"])
                         for c in message.get("tool_calls", [])]
                key = tuple(c.id for c in calls)
                if key and key in self.outputs:
                    converted.append(copy.deepcopy(self.outputs[key]))
                else:
                    converted.append(ChatMessageAssistant(content=content, tool_calls=calls or None))
            elif role == "tool":
                converted.append(ChatMessageTool(content=content, tool_call_id=message["tool_call_id"], function=message.get("tool_name")))
            elif role == "system":
                converted.append(ChatMessageSystem(content=content))
            elif role == "user":
                converted.append(ChatMessageUser(content=content))
            else:
                raise ValueError(f"Unsupported Lifelong message role: {role}")
        names = {spec.name for spec in specs}
        chosen = [t for t in self.context.tools if ToolDef(t).name in names]
        if len(chosen) != len(names):
            raise ValueError("Kernel requested an unconfigured tool")
        started = time.monotonic()
        output = await self.context.model.generate(converted, tools=chosen, tool_choice="auto" if chosen else "none")
        calls = output.message.tool_calls or []
        if any(c.function == "finish_task" for c in calls) and len(calls) != 1:
            raise ModelProtocolError("finish_task must be submitted alone, after all other tools complete")
        if calls:
            self.outputs[tuple(c.id for c in calls)] = copy.deepcopy(output.message)
        decoded = codec.decode_calls([{"id": c.id, "type": "function", "function": {"name": c.function, "arguments": json.dumps(c.arguments)}} for c in calls])
        usage = {}
        if output.usage:
            prompt_tokens = (output.usage.input_tokens + (output.usage.input_tokens_cache_read or 0)
                             + (output.usage.input_tokens_cache_write or 0))
            usage = {"prompt_eval_count": prompt_tokens, "eval_count": output.usage.output_tokens,
                     "total_tokens": output.usage.total_tokens}
        return ModelResponse(content=output.message.text, tool_calls=decoded.calls, usage=usage,
                             context_window=self.context_window,
                             provider_duration_seconds=time.monotonic() - started,
                             metadata={"finish_reason": output.choices[0].stop_reason}, protocol_issues=decoded.issues)

    def cancel_active_request(self):
        with self.lock:
            for future in tuple(self.pending):
                future.cancel()
        return True

    def close(self):
        with self.lock:
            self.cancelled = True
        self.cancel_active_request()


class UnavailableCapability:
    def run(self, **kwargs):
        raise RuntimeError("This capability is not part of the configured evaluation tools")

    def cancel(self):
        return False

    def close(self):
        pass


def evaluation_runtime(context, bridge, store, services, timing):
    definitions = {ToolDef(t).name: (t, ToolDef(t)) for t in context.tools}

    def configure(original):
        registry = ToolRegistry()
        for name in COGNITIVE_TOOLS:
            registered = original.get(name)
            registry.register(registered.spec, registered.handler)

        def finish(call, execution):
            bridge.submission = str(call.arguments["answer"])
            return ToolResult(call.id, call.name, "Submission accepted")

        def request(call, execution):
            response = bridge.call(context.request_intervention({"question": call.arguments["question"]}))
            return ToolResult(call.id, call.name, json.dumps(response, ensure_ascii=False))

        # Specs were validated against the configured factory in the adapter.
        for name, handler in (("finish_task", finish), ("request_human", request)):
            definition = definitions[name][1]
            registry.register(FunctionToolSpec(name, definition.description, definition.parameters.model_dump(exclude_none=True)), handler)

        def remote_handler(tool):
            def execute(call, execution):
                async def run():
                    message = ChatMessageAssistant(content="", tool_calls=[ToolCall(id=call.id, function=call.name, arguments=call.arguments)])
                    result = await execute_tools([message], [tool])
                    messages = result.messages if hasattr(result, "messages") else result
                    value = messages[0]
                    # Inspect stores a ToolError's details separately from
                    # content (which can be empty). Preserve the actual feedback
                    # so the native kernel can diagnose and recover.
                    content = value.error.message if value.error is not None else value.text
                    return ToolResult(call.id, call.name, content, is_error=value.error is not None)
                return bridge.call(run())
            return execute

        for name, (tool, definition) in definitions.items():
            if name not in {*COGNITIVE_TOOLS, "finish_task", "request_human"}:
                registry.register(FunctionToolSpec(name, definition.description, definition.parameters.model_dump(exclude_none=True)), remote_handler(tool))
        return registry

    return ToolRuntime(context.workspace, store, services, timing,
                       agent_transport=UnavailableCapability(), capability_executor=UnavailableCapability(),
                       configure_tools=configure)
