"""Adapter contract and the single Inspect Solver used by benchmark factories."""
from __future__ import annotations

import copy
import inspect
import hashlib
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import anyio
from inspect_ai.log import transcript
from inspect_ai.model import ChatMessage, GenerateConfig, ModelOutput, get_model
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.tool import ToolDef

from agentexp.config import ConfigurationError, load_entry
from agentexp.storage import CleanupError, digest, redact
from agentexp.progress import activity, progress


@dataclass
class AgentResult:
    messages: list[ChatMessage]
    output: ModelOutput


class AgentAdapter(Protocol):
    evidence_capabilities: dict[str, str]

    async def run(self, context: "AgentContext") -> AgentResult: ...
    async def aclose(self) -> None: ...


class BoundModel:
    """The adapter can choose messages and tool_choice, not experiment conditions."""
    def __init__(self, model, generation, tools, sample_id=None, *, local_images=False):
        self._model = model
        self._generation = generation
        self._tools = tools
        self.name = str(model)
        self.sample_id = sample_id
        self._local_images = local_images

    async def generate(self, input, *, tool_choice="auto", tools=None):
        from inspect_ai.util import LimitExceededError, sample_limits
        limit = sample_limits().turn
        if limit.limit is not None and limit.usage >= limit.limit:
            raise LimitExceededError("turn", value=limit.usage, limit=limit.limit, source=limit,
                                     message="Turn budget exhausted before the next generation")
        selected = self._tools if tools is None else tools
        allowed = {ToolDef(t).name: ToolDef(t) for t in self._tools}
        for tool in selected:
            definition = ToolDef(tool)
            original = allowed.get(definition.name)
            if original is None or definition.parameters != original.parameters or definition.description != original.description:
                raise ConfigurationError("Agent may select a subset of configured tools, not replace their definitions")
        async with activity(f"Sample {self.sample_id}: model generation"):
            if self._local_images:
                from agentexp.agents.media import llama_images
                input = llama_images(input)
            output = await self._model.generate(input, tools=selected, tool_choice=tool_choice,
                                               config=GenerateConfig(**self._generation), cache=False)
        if output.usage:
            progress(f"Sample {self.sample_id}: model tokens={output.usage.total_tokens} (this call)")
        return output


class AgentContext:
    def __init__(self, state, runtime, tools, workspace):
        self.messages = copy.deepcopy(state.messages)
        self.sample_id = state.sample_id
        self.epoch = state.epoch
        self.tools = tuple(tools)
        self.workspace = workspace
        self.environment = copy.deepcopy(state.metadata.get("agentexp_environment", {}))
        self.model = BoundModel(get_model(), runtime["generation"], tools, state.sample_id,
                                local_images=runtime["execution_target"] == "local")
        if self.model.name != runtime["model"]:
            state.metadata["agentexp_configuration_error"] = "Task overrode the controlled model"
            raise ConfigurationError("Task overrode the controlled model")
        self._identity = {"run_id": runtime["run_id"], "variant": runtime["variant"],
                          "benchmark": runtime["benchmark"], "sample_id": state.sample_id,
                          "epoch": state.epoch, "attempt_id": uuid4().hex, "role": "Agent"}
        self._runtime = runtime
        self._secrets = credential_values(runtime)
        self.coverage = {}
        self.interventions = []

    def emit_event(self, kind: str, payload: dict, *, call_id: str | None = None):
        if not isinstance(kind, str) or not isinstance(payload, dict):
            raise TypeError("Events require a string kind and dictionary payload")
        event = {"schema_version": 1, "event_id": uuid4().hex, "time": time.time(),
                 **self._identity, "kind": kind, "payload": redact(payload, self._secrets), "call_id": call_id}
        transcript().info(event, source="agentexp")
        return event["event_id"]

    def mark_evidence(self, category: str, status: str, reason: str):
        if status not in {"complete", "partial", "unavailable"}:
            raise ValueError("Unknown evidence coverage")
        self.coverage[category] = {"status": status, "reason": reason}

    def artifact(self, path: str | Path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.workspace.resolve()) or not path.is_file() or path.is_symlink():
            raise ValueError("Artifacts must be regular files within the sample workspace")
        # Text artifacts are redacted before export; binary files are explicitly
        # the adapter's responsibility (e.g. screenshots must not contain secrets).
        destination = Path(self._runtime["run_dir"]) / "artifacts" / self._identity["attempt_id"] / path.relative_to(self.workspace)
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        try:
            data = redact(data.decode("utf-8"), self._secrets).encode("utf-8")
        except UnicodeDecodeError:
            pass
        destination.write_bytes(data)
        reference = str(destination.relative_to(self._runtime["run_dir"]))
        self.emit_event("artifact", {"path": reference, "sha256": hashlib.sha256(data).hexdigest()})
        return reference

    async def request_intervention(self, request: dict):
        policy = self._runtime["intervention"]
        started = time.monotonic()
        record = {"request": request, "response": None, "source": "none", "status": "forbidden"}
        self.emit_event("intervention_requested", {"request": request})
        try:
            if policy["policy"] == "callback":
                callback = load_entry(policy["function"])
                try:
                    with anyio.fail_after(policy["timeout_seconds"]):
                        response = await callback(request=copy.deepcopy(request))
                    if not isinstance(response, dict) or response.get("source") not in {"human", "automation", "unknown"}:
                        raise ValueError("Callback must return {response: ..., source: human|automation|unknown}")
                    record.update(response=response.get("response"), source=response["source"], status="answered")
                except TimeoutError:
                    record["status"] = "timeout"
            return record["response"]
        except BaseException:
            record["status"] = "error"
            raise
        finally:
            record["wait_seconds"] = time.monotonic() - started
            self.interventions.append(record)
            self.emit_event("intervention", record)


def credential_values(runtime):
    import os
    return [os.environ[name] for name in runtime.get("credential_envs", []) if os.environ.get(name)]


def check_adapter(factory: str, params: dict):
    adapter = load_entry(factory)(params=copy.deepcopy(params))
    for name in ("run", "aclose"):
        if not inspect.iscoroutinefunction(getattr(adapter, name, None)):
            raise ConfigurationError(f"{factory} must implement async {name}()")
    capabilities = getattr(adapter, "evidence_capabilities", None)
    if not isinstance(capabilities, dict) or any(v not in {"complete", "partial", "unavailable"} for v in capabilities.values()):
        raise ConfigurationError(f"{factory} must declare evidence_capabilities")
    return adapter


def tool_spec(tools):
    specifications = []
    names = set()
    for tool in tools:
        definition = ToolDef(tool)
        if definition.name in names:
            raise ConfigurationError(f"Conflicting tool name: {definition.name}")
        names.add(definition.name)
        try:
            source = inspect.getsource(tool)
        except (TypeError, OSError):
            source = f"{tool.__module__}:{tool.__qualname__}"
        specifications.append({"name": definition.name, "description": definition.description,
                               "parameters": definition.parameters.model_dump(), "implementation": digest(source)})
    return specifications


@solver
def agent_solver(agent: str, agent_params: dict, tools: dict, runtime: dict):
    async def solve(state: TaskState, generate: Generate):
        adapter = check_adapter(agent, agent_params)
        context = None
        started = time.monotonic()
        workspace = Path(runtime["run_dir"]) / "workspaces" / uuid4().hex
        workspace.mkdir(parents=True)
        state.metadata["agentexp_workspace"] = str(workspace)
        try:
            if runtime.get("initial_snapshot"):
                shutil.copytree(runtime["initial_snapshot"], workspace, dirs_exist_ok=True)
            variant_tools = load_entry(tools["factory"])(params=copy.deepcopy(tools["params"]))
            effective_tools = [*state.tools, *variant_tools]
            spec = tool_spec(effective_tools)
            state.tools = effective_tools
            context = AgentContext(state, runtime, effective_tools, workspace)
            context.coverage = {k: {"status": "partial" if v == "complete" else v,
                                   "reason": "Adapter capability declared; runtime coverage not yet confirmed"} for k, v in adapter.evidence_capabilities.items()}
            context.emit_event("attempt_started", {"tools": spec, "capabilities": adapter.evidence_capabilities})
            expected = runtime.get("tools_fingerprint")
            if expected is not None and digest(spec) != expected:
                raise ConfigurationError("Effective tools differ from the frozen experiment")
            result = await adapter.run(context)
            if not isinstance(result, AgentResult) or not isinstance(result.output, ModelOutput):
                raise TypeError("Adapter must return AgentResult with ModelOutput")
            if not result.messages or result.messages[-1].role != "assistant" or result.messages[-1].content != result.output.message.content:
                raise ValueError("Final message and ModelOutput disagree")
            state.messages = result.messages
            state.output = result.output
            return state
        finally:
            close_error = None
            with anyio.CancelScope(shield=True):
                try:
                    with anyio.fail_after(10):
                        await adapter.aclose()
                except BaseException as exc:
                    close_error = exc
            if context:
                gaps = [name for name in runtime.get("required_evidence", []) if context.coverage.get(name, {}).get("status") != "complete"]
                if gaps:
                    state.metadata["agentexp_configuration_error"] = f"Required runtime evidence incomplete: {gaps}"
                metadata = {**context._identity, "coverage": context.coverage,
                            "interventions": redact(context.interventions, context._secrets),
                            "agent_seconds": time.monotonic() - started,
                            "cleanup_error": str(close_error) if close_error else None}
                state.metadata["agentexp"] = metadata
                context.emit_event("attempt_finished", metadata)
            if close_error:
                state.metadata["agentexp_cleanup_error"] = str(close_error)
                raise CleanupError("Adapter cleanup failed") from close_error
    return solve


def delegated_agent_solver(original, agent, agent_params, tools, runtime):
    """Preserve the native single-generation Solver's pre/post processing."""
    @solver
    def delegated():
        async def solve(state, generate):
            calls = 0

            async def delegate(current, tool_calls="loop", **overrides):
                nonlocal calls
                calls += 1
                if calls != 1 or tool_calls != "loop":
                    raise ConfigurationError("Single-generation protocol changed its callback contract")
                overrides = {k: v for k, v in overrides.items() if v is not None}
                if set(overrides) - {"max_tokens"}:
                    raise ConfigurationError(f"Task generation overrides require a protocol bridge: {sorted(overrides)}")
                generation = dict(runtime["generation"])
                if overrides:
                    adapter = check_adapter(agent, agent_params)
                    if not getattr(adapter, "single_generation", False) or current.tools or load_entry(tools["factory"])(params=tools["params"]):
                        raise ConfigurationError("Cannot apply a single-generation cap to an Agent tool loop")
                    values = [v for v in (generation.get("max_tokens"), overrides["max_tokens"]) if v is not None]
                    generation["max_tokens"] = min(values)
                bound = agent_solver(agent, agent_params, tools, {**runtime, "generation": generation})
                return await bound(current, generate)

            result = await original(state, delegate)
            if calls != 1:
                raise ConfigurationError("Upstream Solver did not call the selected Agent")
            return result
        return solve
    return delegated()


def scrub_object(value, secrets):
    """Sanitize copies held for logging, after scoring and before sample persistence."""
    from pydantic import BaseModel
    if isinstance(value, BaseModel):
        for key in type(value).model_fields:
            setattr(value, key, scrub_object(getattr(value, key), secrets))
    elif isinstance(value, dict):
        for key in list(value):
            value[key] = scrub_object(redact({key: value[key]}, secrets)[key], secrets)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            value[i] = scrub_object(item, secrets)
    elif isinstance(value, str):
        return redact(value, secrets)
    return value


def attach_cleanup(task, runtime):
    original = task.cleanup

    async def cleanup(state):
        try:
            if original:
                await original(state)
        finally:
            secrets = credential_values(runtime)
            scrub_object(state.messages, secrets)
            scrub_object(state.output, secrets)
            scrub_object(state.metadata, secrets)
            for event in transcript().events:
                scrub_object(event, secrets)
            path = state.metadata.pop("agentexp_workspace", None)
            if path:
                workspace = Path(path).resolve()
                root = (Path(runtime["run_dir"]) / "workspaces").resolve()
                if not workspace.is_relative_to(root) or workspace == root:
                    raise CleanupError("Workspace cleanup target is outside this run")
                try:
                    shutil.rmtree(workspace)
                except OSError as exc:
                    state.metadata["agentexp_cleanup_error"] = str(exc)
                    raise CleanupError("Workspace cleanup failed") from exc
    task.cleanup = cleanup
    return task
