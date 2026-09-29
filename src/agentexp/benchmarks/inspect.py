"""Discover Inspect Evals and preserve supported upstream task protocols."""
from __future__ import annotations

import ast
import copy
import importlib
import importlib.metadata
import inspect
import json
from functools import lru_cache
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai._util.registry import create_registry_object, registry_info, registry_params
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver._chain import Chain

from agentexp.config import ConfigurationError
from agentexp.storage import file_hash


def installed_version():
    try:
        return importlib.metadata.version("inspect-evals")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ConfigurationError("Inspect Evals is not installed in this evaluation environment") from exc


@lru_cache(maxsize=1)
def discover() -> dict[str, dict]:
    version = installed_version()
    root = Path(importlib.metadata.distribution("inspect-evals").locate_file("inspect_evals"))
    index = root / "_registry.py"
    if not index.is_file():
        raise ConfigurationError(f"Inspect Evals {version}: task index format is unsupported")
    modules = {}
    result = {}
    for item in ast.parse(index.read_text(encoding="utf-8")).body:
        if not isinstance(item, ast.ImportFrom) or not item.module or not item.module.startswith("inspect_evals."):
            continue
        if item.module not in modules:
            path = root.joinpath(*item.module.split(".")[1:])
            files = [path.with_suffix(".py")] if path.with_suffix(".py").is_file() else sorted(path.rglob("*.py"))
            tasks = set()
            for file in files:
                for node in ast.parse(file.read_text(encoding="utf-8")).body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                        ast.unparse(d.func if isinstance(d, ast.Call) else d) == "task" for d in node.decorator_list
                    ):
                        tasks.add(node.name)
            modules[item.module] = tasks
        for symbol in item.names:
            if symbol.name in modules[item.module]:
                result[symbol.asname or symbol.name] = {"module": item.module, "symbol": symbol.name,
                    "source": "inspect_evals", "version": version, "compatibility": "not_checked"}
    return result


def load_task(reference: str, params: dict):
    name = reference
    entry = discover().get(name)
    if not entry:
        raise ConfigurationError(f"Unknown Inspect Evals task: {reference}")
    try:
        factory = getattr(importlib.import_module(entry["module"]), entry["symbol"])
        inspect.signature(factory).bind(**params)
        return factory(**params)
    except (ImportError, TypeError) as exc:
        raise ConfigurationError(f"Cannot construct {reference}: {exc}") from exc


@task(name="inspect_task")
def upstream_task(params, agent, agent_params, tools, frozen_data, runtime):
    from agentexp.benchmarks import bind_task, read_frozen_dataset
    from agentexp.agents.base import delegated_agent_solver, check_adapter
    from agentexp.storage import digest
    if set(params) != {"source", "version", "task_params"}:
        raise ConfigurationError("Upstream task requires source, version and task_params")
    if params["version"] != installed_version() or installed_version() != "0.19.0":
        raise ConfigurationError("Inspect Evals bridge is verified for 0.19.0; source version changed or is unsupported")
    if importlib.metadata.version("inspect-ai") != "0.3.258":
        raise ConfigurationError("Inspect protocol bridge requires Inspect AI 0.3.258")
    if frozen_data:
        frozen = read_frozen_dataset(frozen_data)
        base = restore_task(frozen)
        recipe = frozen["task_restore"]
    else:
        base = load_task(params["source"], params["task_params"])
        recipe = freeze_task(base)
        for index, sample in enumerate(base.dataset):
            if isinstance(sample.input, list):
                for message_index, message in enumerate(sample.input):
                    message.id = digest([params["source"], index, message_index])[:24]
            if sample.id is None:
                sample.id = digest([params["source"], index, sample.model_dump(mode="json")])[:24]
    original = base.solver
    last = recipe["solver"][-1]
    needs_caps = (last["name"] == "inspect_evals/mmlu_multiple_choice" and not last["params"].get("cot", False)) or bool(last["params"].get("max_tokens"))
    if needs_caps and not getattr(check_adapter(agent, agent_params), "single_generation", False):
        raise ConfigurationError("Task imposes generation limits; Agent lacks single_generation capability (e.g. MMLU non-CoT)")
    # Only known binary scorers carry binary semantics. Never guess from numeric scores.
    from inspect_ai._util.registry import registry_info
    binary = len(base.scorer or []) == 1 and registry_info(base.scorer[0]).name in {"inspect_ai/match", "inspect_ai/choice", "inspect_ai/exact"}
    base = bind_task(base, agent=agent, agent_params=agent_params, tools=tools,
                     frozen_data=None, runtime=runtime,
                     success_values=("C",) if binary else (), failure_values=("I",) if binary else ())
    if needs_caps and base.metadata["agentexp"]["tools"]:
        raise ConfigurationError("Generation-limited protocol requires a single model generation without executable tools")
    base.metadata["agentexp"].update(source=params["source"], source_version=params["version"], protocol="single_generation_v1")
    base.metadata["agentexp_restore"] = recipe
    if runtime:
        base.solver = delegated_agent_solver(original, agent, agent_params, tools,
            {**runtime, "tools_fingerprint": digest(base.metadata["agentexp"]["tools"])})
    return base






FORMATS = {"inspect_ai/prompt_template", "inspect_ai/system_message"}
GENERATORS = {"inspect_ai/generate", "inspect_ai/multiple_choice", "inspect_evals/mmlu_multiple_choice"}


def encode(function, kind):
    info = registry_info(function)
    path = inspect.getsourcefile(function)
    params = registry_params(function)
    try:
        json.dumps(params, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{info.name} has parameters which cannot be frozen") from exc
    return {"kind": kind, "name": info.name, "params": copy.deepcopy(params),
            "module": function.__module__, "file": path, "sha256": file_hash(path) if path else None}


def decode(spec):
    if not spec["file"] or file_hash(spec["file"]) != spec["sha256"]:
        raise ConfigurationError(f"Frozen component changed: {spec['name']}")
    importlib.import_module(spec["module"])
    return create_registry_object(spec["kind"], spec["name"], spec["params"])


def solver_steps(value):
    if value is None:
        return []
    if isinstance(value, (list, Chain)):
        return [step for item in value for step in solver_steps(item)]
    return [value]


def metric_tree(value, restore=False):
    if isinstance(value, list):
        return [metric_tree(v, restore) for v in value]
    if isinstance(value, dict):
        if restore and value.get("kind") == "metric":
            return decode(value)
        return {k: metric_tree(v, restore) for k, v in value.items()}
    return value if value is None else encode(value, "metric")


def freeze_task(task: Task) -> dict:
    from inspect_ai.scorer._scorer import scorer_metrics
    # Environment and multi-step protocols require dedicated lifecycle bridges.
    for name in ("sandbox", "cleanup", "model", "model_roles", "checkpoint", "on_checkpoint", "on_resume", "approval", "early_stopping"):
        if getattr(task, name, None):
            raise ConfigurationError(f"Task protocol needs an additional bridge: {name}")
    # Experiment repetitions are authoritative (also for native adapters). Keep
    # the source count for provenance, but never silently replace a custom reducer.
    reducers = task.epochs_reducer or []
    if any(registry_info(r).name != "inspect_ai/mean" or registry_params(r) for r in reducers):
        raise ConfigurationError("Upstream custom epoch reducers require an additional bridge")
    setup = [encode(s, "solver") for s in solver_steps(task.setup)]
    steps = [encode(s, "solver") for s in solver_steps(task.solver)]
    if any(s["name"] not in FORMATS for s in setup) or not steps:
        raise ConfigurationError("Task setup protocol is not supported by the single-generation bridge")
    if any(s["name"] not in FORMATS for s in steps[:-1]) or steps[-1]["name"] not in GENERATORS:
        raise ConfigurationError("Task Solver protocol is not supported; original Agent or multi-turn loop will not be executed")
    if steps[-1]["name"] == "inspect_ai/generate" and (
        steps[-1]["params"].get("tool_calls", "loop") != "loop" or set(steps[-1]["params"]) - {"tool_calls", "max_tokens"}
    ):
        raise ConfigurationError("Generate callback parameters require an additional protocol bridge")
    for sample in task.dataset:
        if sample.files or sample.setup or sample.sandbox:
            raise ConfigurationError("Sample attachments/setup/sandbox require a resource bridge")
        if isinstance(sample.input, list) and any(
            isinstance(message.content, list) and any(part.type != "text" for part in message.content)
            for message in sample.input
        ):
            raise ConfigurationError("Upstream media inputs require an immutable resource bridge")
    scorers = [{**encode(s, "scorer"), "metrics": metric_tree(scorer_metrics(s))} for s in task.scorer or []]
    return {"schema_version": 1, "protocol": "single_generation_v1", "setup": setup, "solver": steps,
            "config": task.config.model_dump(mode="json", exclude_none=True), "epochs": task.epochs,
            "scorers": scorers, "metrics": metric_tree(task.metrics), "version": task.version,
            "metadata": copy.deepcopy(task.metadata or {}),
            "policies": {k: getattr(task, k) for k in ("score_on_error", "fail_on_error", "continue_on_fail")},
            "limits": {k: getattr(task, k) for k in ("time_limit", "working_limit", "turn_limit", "message_limit", "token_limit", "cost_limit")}}


def restore_task(frozen):
    from inspect_ai.model import GenerateConfig
    from inspect_ai.scorer._scorer import scorer_metrics
    spec = frozen["task_restore"]
    if spec.get("schema_version") != 1 or spec.get("protocol") != "single_generation_v1":
        raise ConfigurationError("Unsupported frozen upstream task protocol")
    task = Task(dataset=MemoryDataset([Sample.model_validate(s) for s in frozen["samples"]], name=frozen["name"]),
                setup=[decode(s) for s in spec["setup"]] or None,
                solver=[decode(s) for s in spec["solver"]],
                scorer=[decode(s) for s in spec["scorers"]] or None,
                metrics=metric_tree(spec["metrics"], True), metadata=copy.deepcopy(spec["metadata"]),
                config=GenerateConfig(**spec["config"]), version=spec["version"], epochs=spec.get("epochs"), **spec["limits"], **spec["policies"])
    for scorer, saved in zip(task.scorer or [], spec["scorers"]):
        if metric_tree(scorer_metrics(scorer)) != saved["metrics"]:
            raise ConfigurationError(f"Scorer metric declarations changed: {saved['name']}")
    return task
