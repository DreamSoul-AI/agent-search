"""Run upstream Inspect tasks without rebuilding their benchmark protocol.

Task references and SolverSpec are Inspect's public extension points. The
backend intentionally does not enumerate benchmark names or flatten native
scorers into a replacement metric. Returned EvalLogs remain authoritative.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import importlib.util
import importlib
import inspect
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from inspect_ai import eval_async, list_tasks
from inspect_ai.agent import as_solver, react
from inspect_ai.log import EvalLog, transcript
from inspect_ai.model import (
    ChatMessage, ChatMessageAssistant, GenerateConfig, Model, ModelOutput,
    execute_tools, get_model,
)
from inspect_ai.solver import SolverSpec, TaskState, chain, solver, use_tools
from inspect_ai.tool import ToolCall, ToolDef
from inspect_ai.util import registry_info
from pydantic import TypeAdapter

from .contracts import Agent, AgentResult, TaskInput


_CHAT_MESSAGES = TypeAdapter(list[ChatMessage])


def describe(reference: str) -> dict:
    """Record available source identity without loading or downloading a dataset."""
    source, separator, _ = reference.partition("@")
    result: dict[str, Any] = {"backend": "inspect", "reference": reference,
                              "inspect_ai": importlib.metadata.version("inspect-ai")}
    if separator or source.endswith((".py", ".ipynb")):
        path = Path(source).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Inspect task file does not exist: {path}")
        result.update(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    elif "/" in reference:
        package = reference.split("/", 1)[0]
        if importlib.util.find_spec(package) is None:
            raise ModuleNotFoundError(
                f"Inspect task provider {package!r} is not installed in this evaluation environment. "
                "Install its upstream package; no benchmark-specific agentexp adapter is needed."
            )
        distributions = importlib.metadata.packages_distributions().get(package, [])
        result["packages"] = {name: importlib.metadata.version(name) for name in distributions}
    return result


def catalog(path: str | Path) -> list[dict]:
    """List local/upstream package task scripts using Inspect's public scanner.

    Dynamic registry-only tasks may not occur in this filesystem listing; their
    native names still work in evaluate(). Listing is never an allowlist.
    """
    root = Path(path)
    registered = []
    if not root.exists():
        spec = importlib.util.find_spec(str(path))
        if spec is None or not spec.submodule_search_locations:
            raise ModuleNotFoundError(f"Inspect provider or task directory not found: {path}")
        root = Path(next(iter(spec.submodule_search_locations)))
        # Public package exports expose registered task factories (including
        # providers whose source modules start with underscores). Do not call
        # factories: that would load all datasets just to list a catalog.
        package = importlib.import_module(str(path))
        for _, factory in inspect.getmembers(package):
            try:
                info = registry_info(factory)
            except ValueError:
                continue
            if info.type == "task":
                registered.append({"name": info.name, "reference": info.name,
                                   "file": inspect.getsourcefile(factory), "attributes": info.metadata})
    root = root.resolve()
    entries = list_tasks(root.name if root.is_file() else [], absolute=True,
                         root_dir=root.parent if root.is_file() else root)
    return registered + [{"name": entry.name, "reference": f"{entry.file}@{entry.name}",
                          "file": entry.file, "attributes": entry.attribs} for entry in entries]


def _validate_options(options: dict) -> None:
    reserved = {"tasks", "task_args", "model", "model_base_url", "model_args", "solver", "log_dir", "metadata"}
    if reserved.intersection(options):
        raise ValueError(f"Inspect options duplicate framework fields: {sorted(reserved.intersection(options))}")
    accepted = set(inspect.signature(eval_async).parameters) | set(GenerateConfig.model_fields)
    unknown = set(options) - accepted
    if unknown:
        raise ValueError(f"Unknown Inspect options: {sorted(unknown)}")
    for field in ("log_samples", "score", "run_samples"):
        if options.get(field) is False:
            raise ValueError(f"Inspect option {field}=False cannot produce a complete experiment record")
    if options.get("log_header_only"):
        raise ValueError("Inspect log_header_only cannot preserve sample records")


def _tool_factory(specification: dict):
    reference = specification.get("plugin", "")
    module_name, separator, attribute = reference.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("Inspect tool references use module:function, e.g. inspect_ai.tool:bash")
    factory = importlib.import_module(module_name)
    for part in attribute.split("."):
        factory = getattr(factory, part)
    if not callable(factory):
        raise TypeError(f"Inspect tool factory is not callable: {reference}")
    inspect.signature(factory).bind(**specification.get("parameters", {}))
    return factory


def _tool_identity(specification: dict) -> dict:
    factory = _tool_factory(specification)
    source = inspect.getsourcefile(inspect.unwrap(factory))
    module_name = specification["plugin"].split(":", 1)[0].split(".", 1)[0]
    distributions = importlib.metadata.packages_distributions().get(module_name, [])
    requested_version = specification.get("version")
    if requested_version is not None:
        if len(distributions) != 1:
            raise ValueError("An Inspect tool version requires an unambiguous installed provider distribution")
        actual_version = importlib.metadata.version(distributions[0])
        if requested_version != actual_version:
            raise ValueError(f"{specification['plugin']}: requested provider version {requested_version}, installed {actual_version}")
    return {"reference": specification["plugin"], "parameters": specification.get("parameters", {}),
            "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest() if source else None,
            "packages": {name: importlib.metadata.version(name) for name in distributions}}


def validate_request(request: dict) -> dict:
    """Validate serializable backend configuration without constructing a dataset or model."""
    reference = request["task"]
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("An Inspect task reference is required")
    result = describe(reference)
    replacement = request.get("solver_reference")
    if replacement:
        result["solver"] = describe(replacement)
    _validate_options(request.get("options") or {})
    model = request.get("model") or {}
    if not model.get("id"):
        raise ValueError("A model id is required")
    generation = model.get("generation", {})
    unknown = set(generation) - set(GenerateConfig.model_fields)
    if unknown:
        raise ValueError(f"Unsupported Inspect model generation fields: {sorted(unknown)}")
    if model.get("api", "auto") != "auto" and not model["id"].startswith(("openai/", "openai-api/")):
        raise ValueError("Explicit model.api requires an openai/ or openai-api/ model")
    GenerateConfig(**generation)
    result["validation"] = "source and configuration; native task parameters resolve during execution"
    return result


def check(request: dict) -> dict:
    """Subprocess-friendly preflight; never loads task data or calls a model."""
    config = request.get("config")
    if config:
        benchmark = config["benchmark"]
        request = {"task": benchmark["plugin"], "task_args": benchmark.get("parameters", {}),
                   "model": config["shared"]["model"], "options": benchmark.get("options", {})}
    try:
        provenance = validate_request(request)
    except (ValueError, TypeError, FileNotFoundError, ModuleNotFoundError) as error:
        return {"errors": [str(error)], "warnings": [], "versions": {}, "provenance": {}, "capabilities": {}}
    caps = {"controls": ["model"], "evidence": ["runtime", "token_usage"],
            "state": False, "checkpoint": False, "external_side_effects": True}
    capabilities = {}
    errors = []
    if config:
        if benchmark.get("version") is not None:
            errors.append("Inspect benchmark.version is not an upstream version selector; pin provider dependencies and use native benchmark.parameters revision/ref when supported")
        reserved = {"epochs", "max_samples", "time_limit", "token_limit"}
        conflicting = reserved.intersection(benchmark.get("options", {}))
        if conflicting:
            errors.append(f"Inspect options are owned by framework configuration: {sorted(conflicting)}")
    tool_specs = (config or {}).get("shared", {}).get("tools", {}).get("inspect", [])
    try:
        provenance["tools"] = [_tool_identity(specification) for specification in tool_specs]
    except (ValueError, TypeError, AttributeError, ImportError) as error:
        errors.append(str(error))
    for variant in (config or {}).get("variants", []):
        capabilities[variant["id"]] = copy.deepcopy(caps)
        agent = variant["agent"]
        parameters = agent.get("parameters", {})
        try:
            if agent["plugin"] in {"native", "inspect"} and agent.get("version") is not None:
                raise ValueError("Native Agent version is fixed by its provider dependency; agent.version is only supported for framework Agent plugins")
            if agent["plugin"] in {"native", "inspect"} and variant.get("initial_state"):
                raise ValueError("Native solvers do not consume framework initial_state; use upstream task or solver arguments")
            if tool_specs and (agent["plugin"] == "native" or
                               agent["plugin"] == "inspect" and parameters.get("solver") != "react"):
                raise ValueError("Configured Inspect tools require an Agent plugin or the native react solver; other native solvers declare their own tools")
            if agent["plugin"] == "inspect":
                extra = set(parameters) - {"solver", "args"}
                if extra or not parameters.get("solver"):
                    raise ValueError("An inspect Agent requires parameters.solver and optional parameters.args")
                provenance.setdefault("solvers", {})[variant["id"]] = describe(parameters["solver"])
                if parameters["solver"] == "react":
                    react_args = parameters.get("args", {})
                    inspect.signature(react).bind(**react_args)
                    if "tools" in react_args:
                        raise ValueError("Native ReAct tools come from task setup; use a custom solver to select explicit tools")
            elif agent["plugin"] == "native" and parameters:
                raise ValueError("A native Agent preserves task defaults; set task parameters in benchmark.parameters")
            elif agent["plugin"] not in {"native", "inspect"}:
                from .plugins import create
                from .planning import plugin_identity
                plugin = create("agents", agent)
                if variant.get("initial_state") and not plugin.capabilities.state:
                    raise ValueError("This Agent does not support initial state")
                provenance.setdefault("agents", {})[variant["id"]] = plugin_identity(plugin)
                capabilities[variant["id"]]["controls"] = sorted(plugin.capabilities.controls)
                capabilities[variant["id"]]["evidence"] = sorted({"runtime"} | set(plugin.capabilities.evidence))
        except (ValueError, TypeError, KeyError, ImportError) as error:
            errors.append(f"{variant['id']}: {error}")
    return {"errors": errors, "warnings": [
                "Task factories may require extra dependencies, credentials or sandbox services; these are resolved by Inspect when the task is constructed.",
                "A replacement solver replaces the original solver chain; Task.setup, grading and sandbox lifecycle remain native.",
                "The experiment seed is passed to model generation; upstream dataset sampling and other random sources retain their own native settings.",
            ], "versions": provenance, "provenance": provenance,
            "capabilities": capabilities if config else caps}


def _messages(messages: list[dict]) -> list[ChatMessage]:
    """Accept native Inspect messages and conventional function-call dictionaries."""
    values = copy.deepcopy(messages)
    for value in values:
        if value.get("role") == "developer":
            value["role"] = "system"
        for call in value.get("tool_calls") or []:
            function = call.get("function")
            if isinstance(function, dict):
                call["function"] = function["name"]
                arguments = function.get("arguments", {})
                call["arguments"] = json.loads(arguments) if isinstance(arguments, str) else arguments
        if value.get("role") == "tool" and "name" in value:
            value["function"] = value.pop("name")
    return _CHAT_MESSAGES.validate_python(values)


class _Environment:
    def __init__(self, context: "InspectContext"):
        self._context = context

    async def observe(self) -> dict:
        return {"tools": copy.deepcopy(self._context.tools["definitions"])}

    async def act(self, name: str, arguments: dict) -> Any:
        return await self._context.act(name, arguments)


class InspectContext:
    """Agent-facing view of a native sample after its setup step.

    References, private sample metadata, and the native TaskState are not part
    of the public input. Plugins remain trusted Python code, not a sandbox.
    """
    def __init__(self, state: TaskState, model: dict, initial_state: dict,
                 workdir: Path, options: dict,
                 cancelled: Callable[[], bool] | None = None):
        self._native = state
        self._cancelled = cancelled
        self.state = copy.deepcopy(initial_state)
        self.model = copy.deepcopy(model)
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        messages = [message.model_dump(mode="json", exclude_none=True) for message in state.messages]
        prompt = "\n\n".join(message.text for message in state.messages if message.role == "user")
        self.task = TaskInput(str(state.sample_id), prompt, {
            "messages": messages, "choices": [choice.value for choice in state.choices],
        })
        self._tools = {definition.name: definition for definition in map(ToolDef, state.tools)}
        self.tools = {"allowed": list(self._tools), "definitions": [
            {"type": "function", "function": {"name": definition.name, "description": definition.description,
             "parameters": definition.parameters.model_dump(mode="json", exclude_none=True)}}
            for definition in self._tools.values()
        ]}
        self.budget = {"timeout_seconds": options.get("time_limit"),
                       "max_tokens_per_trial": options.get("token_limit")}
        self.environment = _Environment(self)
        self._executed_calls: set[str] = set()

    @property
    def messages(self) -> list[dict]:
        return [message.model_dump(mode="json", exclude_none=True) for message in self._native.messages]

    def cancelled(self) -> bool:
        return bool(self._cancelled and self._cancelled())

    def emit(self, kind: str, data: dict, *, source: str = "agent") -> None:
        transcript().info({"agentexp": {"kind": kind, "source": source, "data": data}}, source="agentexp")

    def checkpoint(self, state: dict) -> None:
        raise NotImplementedError("The native Inspect Agent bridge does not provide resumable Agent checkpoints.")

    async def ask_human(self, request_id: str, prompt: str, *, category: str = "hint") -> str:
        self.emit("human_request", {"request_id": request_id, "prompt": prompt, "category": category}, source="human")
        raise PermissionError("Human intervention is forbidden by the native unattended Agent bridge.")

    async def generate(self, messages: list[dict], *, owner: str = "agent") -> str:
        return (await self.complete(messages, owner=owner))["content"]

    async def complete(self, messages: list[dict], tools: list[dict] | None = None,
                       *, owner: str = "agent") -> dict:
        if owner not in {"agent", "state"}:
            raise ValueError("Agent model calls can be owned only by agent or state")
        selected = []
        for item in tools or []:
            name = item.get("function", item)["name"]
            if name not in self._tools:
                raise PermissionError(f"Tool is not provided by the native task: {name}")
            selected.append(self._tools[name])
        conversation = _messages(messages)
        output = await get_model().generate(conversation, tools=selected, cache=False)
        self._native.messages = conversation + [output.message]
        self._native.output = output
        usage = output.usage.model_dump(mode="json") if output.usage else None
        if usage is not None:
            usage["input_tokens"] += (usage.get("input_tokens_cache_read") or 0) + (usage.get("input_tokens_cache_write") or 0)
        return {"content": output.completion,
                "tool_calls": [{"id": call.id, "function": call.function, "arguments": call.arguments}
                               for call in output.message.tool_calls or []],
                "model": output.model, "actual_model": output.model, "usage": usage,
                "finish_reason": output.choices[0].stop_reason if output.choices else None}

    async def act(self, name: str, arguments: dict) -> Any:
        if name not in self._tools:
            raise PermissionError(f"Tool is not provided by the native task: {name}")
        pending, call = None, None
        for message in reversed(self._native.messages):
            if isinstance(message, ChatMessageAssistant):
                pending = message
                call = next((item for item in pending.tool_calls or []
                             if item.function == name and item.arguments == arguments
                             and item.id not in self._executed_calls), None)
                break
        if call is None:
            call = ToolCall(id=uuid4().hex, function=name, arguments=arguments)
            pending = ChatMessageAssistant(content="", tool_calls=[call])
            self._native.messages.append(pending)
        selected = ChatMessageAssistant(content=pending.content, tool_calls=[call])
        conversation = list(self._native.messages)
        if conversation and conversation[-1] is pending:
            conversation[-1] = selected
        else:
            conversation.append(selected)
        result = await execute_tools(conversation, [self._tools[name]])
        self._executed_calls.add(call.id)
        self._native.messages.extend(result.messages)
        if result.output is not None:
            self._native.output = result.output
        for message in result.messages:
            error = getattr(message, "error", None)
            if error is not None:
                return {"error": error.model_dump(mode="json"), "content": message.text}
        if len(result.messages) == 1:
            content = result.messages[0].content
            return content if isinstance(content, str) else [part.model_dump(mode="json") for part in content]
        return [message.model_dump(mode="json", exclude_none=True) for message in result.messages]


def agent_solver(agent_factory: Callable[[], Agent], *, model: dict, workdir: Path,
                 initial_state: dict | None = None, options: dict | None = None,
                 cancelled: Callable[[], bool] | None = None):
    """Adapt an Agent once, allowing any compatible upstream Task to supply its environment."""
    @solver
    def agentexp_native_agent():
        async def solve(state, generate):
            agent = agent_factory()
            capabilities = getattr(agent, "capabilities", None)
            state.store.set("agentexp_capabilities", {
                "controls": sorted(capabilities.controls) if capabilities else [],
                "evidence": sorted(capabilities.evidence) if capabilities else [],
            })
            context = InspectContext(state, model, initial_state or {},
                                     workdir / state.uuid, options or {}, cancelled)
            result = await agent.run(context)
            if not isinstance(result, AgentResult):
                raise TypeError("agent.run must return AgentResult")
            json.dumps(result.state, allow_nan=False)
            state.store.set("agentexp_output_state", copy.deepcopy(result.state))
            state.output = ModelOutput.from_content(str(state.model), result.output)
            if not state.messages or state.messages[-1].text != result.output or state.messages[-1].role != "assistant":
                state.messages.append(state.output.message)
            state.completed = True
            return state
        return solve
    return agentexp_native_agent()


def native_react_solver(parameters: dict):
    """Use Inspect's ReAct with the environment tools established by Task.setup."""
    if "tools" in parameters:
        raise ValueError("Native ReAct tools are supplied by the task setup; use a custom solver for explicit tools")
    @solver
    def agentexp_native_react():
        async def solve(state, generate):
            return await as_solver(react(tools=state.tools, **parameters))(state, generate)
        return solve
    return agentexp_native_react()


def configured_tools(specifications: list[dict]):
    @solver
    def agentexp_tools():
        async def solve(state, generate):
            tools = [_tool_factory(specification)(**specification.get("parameters", {}))
                     for specification in specifications]
            names = [ToolDef(tool).name for tool in [*state.tools, *tools]]
            if len(names) != len(set(names)):
                raise ValueError("Configured tools duplicate a tool name already supplied by the task")
            return await use_tools(tools, append=True, tool_choice=None)(state, generate)
        return solve
    return agentexp_tools()


async def evaluate(*, task: Any, task_args: dict | None = None,
                   model: dict | Model, log_dir: Path,
                   solver_reference: str | None = None, solver_args: dict | None = None,
                   native_react: dict | None = None,
                   agent_factory: Callable[[], Agent] | None = None,
                   initial_state: dict | None = None, options: dict | None = None,
                   tool_specs: list[dict] | None = None,
                   metadata: dict | None = None,
                   cancelled: Callable[[], bool] | None = None) -> list[EvalLog]:
    """Execute a registry name, file@task, or native Task via public Inspect APIs.

    Omitting a replacement solver preserves the task's native behavior. A
    replacement keeps dataset/setup/sandbox/scorers/cleanup/aggregation and
    explicitly replaces only the solver, matching Inspect's own semantics.
    """
    if sum((bool(solver_reference), agent_factory is not None, native_react is not None)) > 1:
        raise ValueError("Choose a native solver, native ReAct or an Agent plugin")
    options = copy.deepcopy(options or {})
    _validate_options(options)
    if isinstance(model, dict):
        config = copy.deepcopy(model)
        api = config.get("api", "auto")
        provider_args = {"responses_api": api == "responses"} if api != "auto" else {}
        selected_model = get_model(config["id"], base_url=config.get("base_url"),
                                   config=GenerateConfig(**config.get("generation", {})),
                                   memoize=False, **provider_args)
    else:
        selected_model = model
        config = {"id": str(model)}
    replacement = SolverSpec(solver_reference, args=solver_args or {}, args_passed=solver_args or {}) if solver_reference else None
    if native_react is not None:
        replacement = native_react_solver(native_react)
    if agent_factory:
        replacement = agent_solver(agent_factory, model=config, workdir=Path(log_dir).parent / "agent-workspaces",
                                   initial_state=initial_state, options=options, cancelled=cancelled)
    if tool_specs:
        if replacement is None or isinstance(replacement, SolverSpec):
            raise ValueError("Configured Inspect tools require an Agent plugin or native_react; other native solvers declare their own tools")
        replacement = chain(configured_tools(tool_specs), replacement)
    effective = {"ctl_server": False, "log_samples": True, "log_realtime": True,
                 "log_model_api": False, "log_buffer": 1, **options}
    return await eval_async(task, task_args=task_args or {}, model=selected_model,
                            solver=replacement, log_dir=str(log_dir), metadata=metadata, **effective)


def _timestamp(value: Any) -> float | None:
    if value is None:
        return None
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def _scalar_score(scores: dict) -> float | None:
    if len(scores) != 1:
        return None
    value = next(iter(scores.values())).get("value")
    if value in ("C", "I"):
        return 1.0 if value == "C" else 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _json_safe(value: Any) -> Any:
    # Inspect logs can contain NaN metrics (e.g. an undefined statistic). Keep
    # them identifiable in JSON rather than failing to save the whole run.
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _events(sample) -> list[dict]:
    output = []
    spans = {event.id: event for event in sample.events if event.event == "span_begin"}
    for index, event in enumerate(sample.events):
        raw = event.model_dump(mode="json", exclude_none=True)
        # Keep every native event, including approvals, errors, limits, and custom events.
        output.append({"kind": f"inspect_{event.event}", "source": "inspect", "data": raw})
        if event.event == "info" and isinstance(event.data, dict) and "agentexp" in event.data:
            output.append(event.data["agentexp"])
        elif event.event == "model":
            owner, parent, seen = "native", event.span_id, set()
            while parent in spans and parent not in seen:
                seen.add(parent)
                span = spans[parent]
                if span.type == "scorer":
                    owner = "judge"
                    break
                if span.type in {"solver", "agent"}:
                    owner = "agent"
                parent = span.parent_id
            call_id = event.uuid or f"model_{index}"
            output.append({"kind": "model_call_started", "source": "model", "data": {
                "call_id": call_id, "owner": owner, "model": event.model,
                "messages": raw.get("input", []), "tools": raw.get("tools", []),
            }})
            if event.pending:
                continue
            usage = event.output.usage.model_dump(mode="json") if event.output.usage else None
            normalized = copy.deepcopy(usage)
            if normalized:
                normalized["input_tokens"] += (normalized.get("input_tokens_cache_read") or 0) + (normalized.get("input_tokens_cache_write") or 0)
            output.append({"kind": "model_call", "source": "model", "data": {
                "call_id": call_id, "owner": owner, "model": event.model,
                "actual_model": event.output.model, "status": "error" if event.error else "completed",
                "usage": normalized, "raw_usage": usage, "usage_basis": "input_includes_cache",
                "usage_status": "available" if usage else "unavailable",
                "duration_seconds": event.working_time, "output": raw.get("output"),
                "fallback": raw.get("output", {}).get("fallback"), "error": event.error,
            }})
        elif event.event == "tool":
            output.append({"kind": "tool_call_started", "source": "environment", "data": {
                "call_id": event.id, "name": event.function, "arguments": event.arguments,
            }})
            if not event.pending:
                output.append({"kind": "tool_call", "source": "environment", "data": {
                    "call_id": event.id, "name": event.function,
                    "status": "error" if event.error else "completed", "result": raw.get("result"),
                    "error": raw.get("error"), "duration_seconds": event.working_time,
                }})
    return output


def normalize(logs: list[EvalLog]) -> dict:
    """Project native logs into common evidence while preserving official results."""
    samples, official, artifacts, provenance = [], [], [], []
    evidence_by_sample = []
    controls_by_sample = []
    for log in logs:
        official.append({"task": log.eval.task, "eval_id": log.eval.eval_id,
                         "results": log.results.model_dump(mode="json") if log.results else None,
                         "reductions": [item.model_dump(mode="json") for item in log.reductions or []]})
        if log.location:
            artifacts.append({"path": log.location, "kind": "inspect_log"})
        provenance.append(log.eval.model_dump(mode="json"))
        for sample in log.samples or []:
            declared = sample.store.get("agentexp_capabilities")
            if declared is not None:
                evidence_by_sample.append({"runtime"} | set(declared.get("evidence", [])))
                controls_by_sample.append(set(declared.get("controls", [])))
            else:
                controls_by_sample.append({"model"})
                # An empty transcript is not proof that an external solver made
                # zero model calls. Report only the measurements we observed.
                evidence_by_sample.append({"runtime", "token_usage"} if any(event.event == "model" for event in sample.events) else {"runtime"})
            scores = {name: score.model_dump(mode="json") for name, score in (sample.scores or {}).items()}
            status = "error" if sample.error else "completed" if sample.completed_at else "unknown"
            initial = next((event.model_dump(mode="json")["sample"] for event in sample.events if event.event == "sample_init"), None)
            snapshot = initial or {"id": sample.id,
                "input": sample.input if isinstance(sample.input, str) else [message.model_dump(mode="json", exclude={"id"}) for message in sample.input],
                "target": sample.target, "choices": sample.choices,
                "sandbox": sample.sandbox.model_dump(mode="json") if sample.sandbox else None,
                "files": sample.files, "setup": sample.setup}
            if isinstance(snapshot.get("input"), list):
                for message in snapshot["input"]:
                    if isinstance(message, dict):
                        message.pop("id", None)
            samples.append({"task_id": f"{log.eval.task}:{sample.id}", "repetition": sample.epoch - 1,
                            "status": status, "output": sample.output.completion,
                            "input": sample.input if isinstance(sample.input, str) else [message.model_dump(mode="json") for message in sample.input],
                            "task_snapshot": snapshot,
                            "score": {"value": _scalar_score(scores), "details": scores},
                            "output_state": sample.store.get("agentexp_output_state", {}),
                            "state": sample.store.get("agentexp_output_state", {}),
                            "events": _events(sample), "started_at": _timestamp(sample.started_at),
                            "finished_at": _timestamp(sample.completed_at), "runtime_seconds": sample.total_time,
                            "error": sample.error.model_dump(mode="json") if sample.error else None,
                            "limit": sample.limit.model_dump(mode="json") if sample.limit else None,
                            "native": {"log": log.location, "eval_id": log.eval.eval_id,
                                       "run_id": log.eval.run_id, "sample_id": sample.id,
                                       "sample_uuid": sample.uuid, "epoch": sample.epoch}})
    status = "completed" if logs and all(log.status == "success" for log in logs) else "cancelled" if any(log.status == "cancelled" for log in logs) else "error"
    return _json_safe({"status": status, "samples": samples, "official": official, "artifacts": artifacts,
            "planned_samples": sum(log.results.total_samples for log in logs) if logs and all(log.results is not None for log in logs) else None,
            "provenance": {"backend": "inspect", "inspect_ai": importlib.metadata.version("inspect-ai"), "evals": provenance},
            "capabilities": {"controls": sorted(set.intersection(*controls_by_sample)) if controls_by_sample else [],
                             "evidence": sorted(set.intersection(*evidence_by_sample)) if evidence_by_sample else ["runtime"],
                             "state": False, "checkpoint": False, "external_side_effects": True},
            "limitations": ["Native scorer structures and aggregates are preserved; a single scalar is reported only when unambiguous.",
                            "External Agent activity that bypasses Inspect must be reported by that Agent to be observable.",
                            "Non-finite native metric values are retained as strings (nan/inf/-inf) in JSON."]})
