"""Cooperative bridge from the synchronous kernel to Inspect's async context."""
from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import base64
import mimetypes
import threading
import time
from pathlib import Path

from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageTool, ChatMessageUser, execute_tools
from inspect_ai.tool import ToolCall, ToolDef
from inspect_ai.model import ContentImage, ContentText

from app.lifelong_react_app.backend.kernel.models.chat import ModelCancelled, ModelProtocolError
from app.lifelong_react_app.backend.kernel.models.function_bridge import FunctionToolBridge
from app.lifelong_react_app.backend.kernel.protocol import FunctionToolSpec, ToolResult
from app.lifelong_react_app.backend.kernel.runtime.step.types import ModelResponse
from app.lifelong_react_app.backend.kernel.tools.registry import ToolRegistry
from app.lifelong_react_app.backend.kernel.tools.runtime import ToolRuntime

from agentexp.agents.lifelong_react import COGNITIVE_TOOLS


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


class ImageCapability(UnavailableCapability):
    """Native CapabilityTool executor using the experiment's observed model.

    The product tool schema/validation/result flow are reused. Model routing and
    generation settings belong to the frozen experiment, not product UI state.
    """
    def __init__(self, context, bridge):
        self.context, self.bridge = context, bridge

    def run(self, *, operation_id, kind, spec, cancelled):
        if kind != "analyze_image":
            return super().run()
        if cancelled.is_set():
            return {"status": "cancelled"}
        context = self.context
        try:
            if "image" not in context._runtime.get("model_modalities", []):
                raise ValueError("Experiment model does not support image input")
            if spec["execution_target"] != context._runtime["execution_target"]:
                raise ValueError("execution_target must match the experiment; model switching is not allowed")
            if spec.get("model_hint") not in (None, context._runtime["model_variant"], context.model.name):
                raise ValueError("model_hint must match the experiment model or be omitted")
            relative = Path(spec["path"])
            path = (context.workspace / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(context.workspace.resolve()) or not path.is_file():
                raise ValueError("Image must be an existing workspace-relative file")
            mime = mimetypes.guess_type(path.name)[0]
            from agentexp.agents.media import IMAGE_TYPES
            if mime not in IMAGE_TYPES:
                raise ValueError("Unsupported image format")
            uri = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        except (ValueError, OSError) as exc:
            return {"kind": kind, "status": "failed", "error": str(exc)}

        async def analyze():
            started = time.monotonic()
            context.emit_event("image_analysis_started", {"operation_id": operation_id,
                "path": spec["path"], "model": context.model.name, "execution_target": spec["execution_target"]})
            output = await context.model.generate([
                ChatMessageSystem(content="You analyze the attached image. Follow the user's instruction. "
                    "Answer in the same language as the instruction. Do not invent details that are not visible."),
                ChatMessageUser(content=[ContentText(text=spec["instruction"]), ContentImage(image=uri)])
            ], tools=[], tool_choice="none")
            metadata = {"model": context.model.name, "execution_target": spec["execution_target"],
                        "duration_seconds": time.monotonic() - started,
                        "usage": output.usage.model_dump() if output.usage else None}
            context.emit_event("image_analysis_completed", {"operation_id": operation_id, **metadata})
            text = output.message.text.strip()
            if not text:
                return {"kind": kind, "status": "failed", "error": "Image analysis produced no text", "metadata": metadata}
            return {"kind": kind, "text": text, "input_path": spec["path"], "metadata": metadata}
        return self.bridge.call(analyze())

    def cancel(self):
        return self.bridge.cancel_active_request()


def evaluation_runtime(context, bridge, store, services, timing):
    definitions = {ToolDef(t).name: (t, ToolDef(t)) for t in context.tools}

    def configure(original):
        registry = ToolRegistry()
        native = {*COGNITIVE_TOOLS}
        if "analyze_image" in definitions:
            native.add("analyze_image")
        for name in sorted(native):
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
                    messages = result.messages
                    value = messages[0]
                    # Inspect stores a ToolError's details separately from
                    # content (which can be empty). Preserve the actual feedback
                    # so the native kernel can diagnose and recover.
                    content = value.error.message if value.error is not None else value.text
                    return ToolResult(call.id, call.name, content, is_error=value.error is not None)
                return bridge.call(run())
            return execute

        for name, (tool, definition) in definitions.items():
            if name not in {*native, "finish_task", "request_human"}:
                registry.register(FunctionToolSpec(name, definition.description, definition.parameters.model_dump(exclude_none=True)), remote_handler(tool))
        return registry

    return ToolRuntime(context.workspace, store, services, timing,
                       external_provider="unavailable", external_variant_id="unavailable",
                       agent_transport=UnavailableCapability(), capability_executor=ImageCapability(context, bridge),
                       configure_tools=configure)
