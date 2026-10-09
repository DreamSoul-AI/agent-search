"""Adapter for the application's actual LifelongRuntime and ReactSession."""
from __future__ import annotations

import asyncio
import copy
import importlib
import sys
from pathlib import Path

from inspect_ai.model import ModelOutput
from inspect_ai.tool import ToolDef, ToolParams

from agentexp.config import ConfigurationError
from agentexp.agents.base import AgentResult

COGNITIVE_TOOLS = ("think", "intentions", "inspect_channel", "speak_to_user", "schedule_timer")


def load_kernel(source_path):
    root = Path(source_path).resolve()
    expected = root / "app/lifelong_react_app/backend/kernel"
    if not expected.is_dir():
        raise ConfigurationError(f"Lifelong kernel not found under {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module("app.lifelong_react_app.backend.kernel")
    if Path(module.__file__).resolve().parent != expected:
        raise ConfigurationError("A different Lifelong source is already imported in this process")


def specifications(source_path, analyze_image=False):
    load_kernel(source_path)
    from app.lifelong_react_app.backend.kernel.tools import specs
    from app.lifelong_react_app.backend.kernel.protocol import FunctionToolSpec
    result = [getattr(specs, name + "_spec")() for name in COGNITIVE_TOOLS]
    if analyze_image:
        result.append(specs.analyze_image_spec())
    result.extend([
        FunctionToolSpec("finish_task", "Submit the final answer and end this evaluation task. Follow the benchmark's submission requirements.",
                         {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": False}),
        FunctionToolSpec("request_human", "Request information or approval from a human through the experiment's intervention policy.",
                         {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"], "additionalProperties": False}),
    ])
    return result


def tools(*, params):
    if set(params) - {"source_path", "analyze_image"} or "source_path" not in params:
        raise ConfigurationError("Lifelong tools require source_path and optional analyze_image")
    if not isinstance(params.get("analyze_image", False), bool):
        raise ConfigurationError("analyze_image must be a boolean")
    result = []
    for spec in specifications(params["source_path"], params.get("analyze_image", False)):
        async def bound_to_lifelong(**kwargs):
            """Execute a configured native cognitive tool."""
            raise RuntimeError("Cognitive tools must be executed by the Lifelong adapter")
        schema = copy.deepcopy(spec.parameters)
        for name, prop in schema.get("properties", {}).items():
            prop.setdefault("description", name.replace("_", " "))
        result.append(ToolDef(bound_to_lifelong, name=spec.name, description=spec.description,
                              parameters=ToolParams.model_validate(schema)).as_tool())
    return result


class LifelongAdapter:
    evidence_capabilities = {"model_calls": "complete", "tool_events": "complete", "intervention": "complete"}

    def __init__(self, params):
        if set(params) - {"source_path", "think_context_tokens", "auto_compact_token_limit"} or "source_path" not in params:
            raise ConfigurationError("Lifelong accepts source_path, think_context_tokens, auto_compact_token_limit")
        self.params = dict(params)
        self.runtime = self.store = self.bridge = self.context = None
        self.session = None
        self.toolkit = None

    def fingerprints(self):
        from agentexp.storage import digest, file_hash
        root = Path(self.params["source_path"]) / "app/lifelong_react_app/backend/kernel"
        return {"lifelong_kernel": digest({p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob("*"))
                                           if p.is_file() and p.suffix in {".py", ".md", ".yaml", ".lark"}})}

    def validate_inputs(self, samples, tool_names):
        from agentexp.agents.media import decode_image
        for sample in samples:
            for message in sample.input if isinstance(sample.input, list) else []:
                for part in message.content if isinstance(message.content, list) else []:
                    if part.type == "image":
                        if "analyze_image" not in tool_names:
                            raise ConfigurationError("Lifelong image tasks require tools.params.analyze_image: true")
                        decode_image(part.image)
                    elif part.type != "text":
                        raise ConfigurationError(f"Lifelong evaluation does not support {part.type} input")

    async def run(self, context):
        load_kernel(self.params["source_path"])
        from app.lifelong_react_app.backend.kernel.config import ReactConfig, ContextSensorConfig
        from app.lifelong_react_app.backend.kernel.runtime.store import PersistentStore
        from app.lifelong_react_app.backend.kernel.runtime.notify import RuntimeServices
        from app.lifelong_react_app.backend.kernel.runtime.timing import TimingRecorder
        from app.lifelong_react_app.backend.kernel.runtime.react import ReactSession
        from app.lifelong_react_app.backend.kernel.runtime.lifelong import LifelongRuntime
        from app.lifelong_react_app.backend.kernel.sensors import ContextUsageEventBridge
        from app.lifelong_react_app.backend.kernel.prompts.builder import build_system_prompt
        from agentexp.agents.lifelong_react.bridge import ModelBridge, evaluation_runtime
        from app.lifelong_react_app.backend.kernel.models.chat import ModelProtocolError

        self.context = context
        definitions = {ToolDef(t).name for t in context.tools}
        expected = {s.name for s in specifications(self.params["source_path"])}
        if not expected.issubset(definitions):
            raise ConfigurationError("Configure agentexp.agents.lifelong_react:tools for this Agent")
        from agentexp.agents.media import materialize_images
        if any(isinstance(m.content, list) and any(p.type == "image" for p in m.content) for m in context.messages) and "analyze_image" not in definitions:
            raise ConfigurationError("Enable analyze_image for Lifelong image tasks")
        messages = materialize_images(context)
        done = asyncio.get_running_loop().create_future()
        self.bridge = ModelBridge(context, done)
        limit = context._runtime.get("context_size")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 4096:
            raise ConfigurationError("Lifelong requires model.context_window for remote endpoints (at least 4096)")
        self.bridge.context_window = limit
        config = ReactConfig(
            workspace=context.workspace, database_path=context.workspace / "lifelong.sqlite3",
            think_context_tokens=self.params.get("think_context_tokens", min(32768, limit)),
            auto_compact_token_limit=self.params.get("auto_compact_token_limit", max(4096, int(limit * .75))),
            sensors=(ContextSensorConfig(),),
            system_prompt=build_system_prompt(context.environment.get("working_directory", context.workspace)) + "\n\nEvaluation contract: use the supplied benchmark tools for task files and commands. "
                          "The host workspace is private Agent state, not the task repository. "
                          "speak_to_user reports progress only; request_human is the only way to ask for assistance. "
                          "Call finish_task with your final answer when work is complete. "
                          "Benchmark answer-format instructions apply to the answer argument of finish_task. "
                          "Plain assistant text does not submit an answer or end this evaluation. " +
                          ("For supplied input_images files, use analyze_image with execution_target="
                           + str(context._runtime.get("execution_target")) + ". The tool uses the experiment model; omit model_hint. " if "analyze_image" in definitions else "") +
                          context.environment.get("submission_instructions", "For coding tasks, commit your changes before finish_task."),
        )
        self.store = PersistentStore(config.database_path)
        self.store.bind_mode("lifelong")
        services = RuntimeServices(self.store)
        timing = TimingRecorder(self.store)
        toolkit = self.toolkit = evaluation_runtime(context, self.bridge, self.store, services, timing)
        pressure = ContextUsageEventBridge()
        self.session = ReactSession(self.bridge, toolkit, config, timing,
                                    environment_context=context.environment.get("description"),
                                    grounding_tools=tuple(context.environment.get("grounding_tools", ())),
                                    on_context_usage=pressure.publish,
                                    on_tool_call=lambda step, call: self.bridge.event("tool_call", {"step": step, "name": call.name, "arguments": call.arguments}, call.id),
                                    on_tool_result=lambda step, result: self.bridge.event("tool_result", {"step": step, "name": result.name, "content": result.content, "is_error": result.is_error}, result.call_id),
                                    on_compaction_started=lambda: self.bridge.event("compaction_started", {}),
                                    on_compaction_completed=lambda *args: self.bridge.event("compaction_completed", {}),
                                    clock=services.clock)
        def runtime_error(task_id, exc):
            context.emit_event("lifelong_runtime_error", {"type": type(exc).__name__, "message": str(exc)})
            if not isinstance(exc, ModelProtocolError):
                self.bridge.fail(exc)

        self.runtime = LifelongRuntime(self.session, toolkit, self.store, services, config, pressure, timing,
                                       on_user_response=lambda rid, content: context.emit_event("agent_speech", {"content": content}),
                                       on_runtime_error=runtime_error)
        for category in self.evidence_capabilities:
            context.mark_evidence(category, "complete", "All model requests use Inspect; native cognitive and benchmark tool calls are recorded; intervention uses the configured callback")
        context.emit_event("lifelong_started", {"source_path": self.params["source_path"], "state_policy": "per_sample", "tools": sorted(definitions)})
        for message in messages:
            self.runtime.enqueue_user_message(message.text)
        await self.runtime.start()
        answer = await done
        await self.aclose()
        output = ModelOutput.from_content(context.model.name, answer)
        return AgentResult([*context.messages, output.message], output)

    async def aclose(self):
        if self.bridge:
            self.bridge.close()
        if self.runtime:
            await self.runtime.close()
            self.runtime = None
        elif self.session:
            self.session.close()
        elif self.toolkit:
            self.toolkit.close()
        self.session = self.toolkit = None
        if self.store:
            self.store.close()
            self.store = None
            if self.context:
                self.context.artifact(self.context.workspace / "lifelong.sqlite3")


def create_agent(*, params):
    return LifelongAdapter(params)
