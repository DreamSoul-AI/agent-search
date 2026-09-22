"""Reloadable Inspect tasks. The task owns prompts, environment and scoring."""
from __future__ import annotations

import copy
import base64
import mimetypes
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample, json_dataset
from inspect_ai.scorer import exact

from ..config import ConfigurationError, load_entry
from ..solvers import agent_solver, attach_cleanup, tool_spec
from ..storage import digest, read_json


def use_frozen_dataset(task: Task, frozen_data: dict | None):
    if frozen_data:
        dataset = read_json(frozen_data["path"])
        if digest(dataset) != frozen_data["sha256"]:
            raise ConfigurationError("Frozen dataset has changed")
        task.dataset = MemoryDataset([Sample.model_validate(s) for s in dataset["samples"]],
                                     name=dataset["name"])
    return task


def bind_task(task: Task, *, agent: str, agent_params: dict, tools: dict,
              frozen_data: dict | None, runtime: dict, required_tools=(), success_values=("C",), failure_values=("I",), metric_semantics=None):
    """Called by benchmark adapters after constructing their official Task.

    The factory must retain protocol setup in Task.setup, and explicitly attest
    which values mean success/failure. Partial scores are never thresholded here.
    """
    from inspect_ai.solver import use_tools
    task = use_frozen_dataset(task, frozen_data)
    required_tools = list(required_tools)
    extra_tools = load_entry(tools["factory"])(params=copy.deepcopy(tools.get("params", {})))
    spec = tool_spec([*required_tools, *extra_tools])
    task.metadata = {**(task.metadata or {}), "agentexp": {"tools": spec, "success_values": list(success_values),
                                                            "failure_values": list(failure_values), "metric_semantics": metric_semantics or {}}}
    if required_tools:
        existing = task.setup
        setup = list(existing) if isinstance(existing, list) else [existing] if existing else []
        task.setup = [*setup, use_tools(required_tools)]
    if runtime:
        task.solver = agent_solver(agent, agent_params, tools, {**runtime, "tools_fingerprint": digest(spec)})
        attach_cleanup(task, runtime)
    return task


@task
def json_task(params: dict, agent: str, agent_params: dict, tools: dict, frozen_data: dict | None, runtime: dict):
    """Custom JSON/JSONL benchmark, with explicit stable IDs and exact matching."""
    if set(params) - {"path", "version"} or "path" not in params:
        raise ConfigurationError("json_task requires path and optional version")
    if frozen_data:
        frozen = read_json(frozen_data["path"])
        if digest(frozen) != frozen_data["sha256"]:
            raise ConfigurationError("Frozen dataset has changed")
        dataset = MemoryDataset([Sample.model_validate(s) for s in frozen["samples"]], name=frozen["name"])
    else:
        dataset = json_dataset(params["path"])
        # Embed local images before freezing the dataset. A later file edit must
        # not change a resumed VLM experiment's input.
        for sample in dataset:
            if isinstance(sample.input, list):
                for message in sample.input:
                    if isinstance(message.content, list):
                        for content in message.content:
                            if content.type == "image" and not content.image.startswith(("data:", "http://", "https://")):
                                image = (Path(params["path"]).parent / content.image).resolve()
                                mime = mimetypes.guess_type(image.name)[0]
                                if not mime or not mime.startswith("image/"):
                                    raise ConfigurationError(f"Unknown image format: {image}")
                                content.image = f"data:{mime};base64," + base64.b64encode(image.read_bytes()).decode("ascii")
    base = Task(dataset=dataset, scorer=exact(), name="json_task", version=params.get("version", "1"))
    return bind_task(base, agent=agent, agent_params=agent_params, tools=tools,
                     frozen_data=frozen_data, runtime=runtime, metric_semantics={"mean": {"unit": "ratio", "direction": "maximize"}, "stderr": {"unit": "ratio", "direction": "minimize"}})


@task
def gsm8k(params: dict, agent: str, agent_params: dict, tools: dict, frozen_data: dict | None, runtime: dict):
    """Optional official inspect_evals task. Keep its dataset and official scorer."""
    try:
        from inspect_evals.gsm8k import gsm8k as official
    except ImportError as exc:
        raise ConfigurationError("Install inspect-evals in this environment to use GSM8K") from exc
    from inspect_ai._util.registry import create_registry_object, registry_info, registry_params
    if frozen_data:
        frozen = read_json(frozen_data["path"])
        if digest(frozen) != frozen_data["sha256"]:
            raise ConfigurationError("Frozen dataset has changed")
        restore = frozen["task_restore"]
        base = Task(dataset=MemoryDataset([Sample.model_validate(s) for s in frozen["samples"]]),
                    setup=[create_registry_object("solver", s["name"], s["params"]) for s in restore["setup"]],
                    scorer=create_registry_object("scorer", restore["scorer"]["name"], restore["scorer"]["params"]),
                    version=restore["version"], metadata={**restore["metadata"], "agentexp_restore": restore},
                    **restore.get("limits", {}))
        return bind_task(base, agent=agent, agent_params=agent_params, tools=tools, frozen_data=frozen_data, runtime=runtime,
                         metric_semantics={"accuracy": {"unit": "ratio", "direction": "maximize"}, "stderr": {"unit": "ratio", "direction": "minimize"}})
    base = official(**params)
    # Preserve official few-shot examples and prompt formatting. Accept only the
    # verified chain shape; a changed official protocol requires adapter review.
    from inspect_ai.solver._chain import Chain
    if not isinstance(base.solver, Chain):
        raise ConfigurationError("Unsupported GSM8K solver protocol")
    steps = list(base.solver)
    names = [registry_info(step).name.rsplit("/", 1)[-1] for step in steps]
    if names not in (["prompt_template", "generate"], ["system_message", "prompt_template", "generate"]):
        raise ConfigurationError("GSM8K protocol changed; review adapter before running")
    base.setup = [*([base.setup] if base.setup else []), *steps[:-1]]
    base.metadata = {**(base.metadata or {}), "prompt_protocol": [
        {"name": registry_info(step).name, "params": registry_params(step)} for step in steps[:-1]]}
    base.metadata["agentexp_restore"] = {"setup": copy.deepcopy(base.metadata["prompt_protocol"]),
        "limits": {key: getattr(base, key) for key in ("time_limit", "turn_limit", "token_limit")},
        "version": base.version, "metadata": copy.deepcopy(base.metadata),
        "scorer": {"name": registry_info(base.scorer[0]).name, "params": registry_params(base.scorer[0])}}
    return bind_task(base, agent=agent, agent_params=agent_params, tools=tools,
                     frozen_data=frozen_data, runtime=runtime, metric_semantics={"accuracy": {"unit": "ratio", "direction": "maximize"}, "stderr": {"unit": "ratio", "direction": "minimize"}})


def build_benchmark(benchmark, variant, *, frozen_data=None, runtime=None):
    factory = load_entry(benchmark.factory)
    task = factory(params=copy.deepcopy(benchmark.params), agent=variant.agent,
                   agent_params=copy.deepcopy(variant.agent_params), tools=variant.tools.model_dump(),
                   frozen_data=frozen_data, runtime=runtime or {})
    if not isinstance(task, Task):
        raise ConfigurationError("Benchmark factory must return an Inspect Task")
    metadata = (task.metadata or {}).get("agentexp")
    if not metadata or not {"tools", "success_values", "failure_values"}.issubset(metadata):
        raise ConfigurationError("Benchmark must use bind_task or provide its equivalent protocol metadata")
    if task.sandbox:
        from inspect_ai.util import sandboxenv
        import shutil
        # Custom sandbox providers perform their own prerequisite checks.
        sandbox_type = task.sandbox.type if hasattr(task.sandbox, "type") else str(task.sandbox)
        if "docker" in sandbox_type and not shutil.which("docker"):
            raise ConfigurationError("Docker is required by this benchmark")
    return task


def apply_execution_limits(task: Task, execution):
    """Experiment caps can tighten, but never remove a benchmark's limits."""
    caps = {"time_limit": execution.timeout_seconds_per_task,
            "turn_limit": execution.max_turns_per_task,
            "token_limit": execution.budget.max_tokens_per_task}
    declared = {key: getattr(task, key) for key in caps}
    effective = {}
    for key, cap in caps.items():
        values = [v for v in (declared[key], cap) if v is not None]
        effective[key] = min(values) if values else None
        setattr(task, key, effective[key])
    task.metadata["agentexp"]["execution_limits"] = {
        "benchmark": declared, "experiment": caps, "effective": effective}


def scorer_spec(task: Task, selected):
    # Pinned Inspect registry gives the exact names used in EvalSample.scores.
    from inspect_ai._util.registry import registry_info, registry_params
    scorers = task.scorer if isinstance(task.scorer, list) else [task.scorer] if task.scorer else []
    names = [registry_info(s).name for s in scorers]
    matches = [n for n in names if n == selected.scorer or n.rsplit("/", 1)[-1] == selected.scorer]
    if len(matches) != 1:
        raise ConfigurationError(f"Scorer {selected.scorer!r} not uniquely declared by Task: {names}")
    if selected.reducer not in {"mean", "max", "median", "mode"}:
        raise ConfigurationError("Supported reducers: mean, max, median, mode")
    # Inspect validates registered metrics again when constructing the Task.
    from inspect_ai.scorer._scorer import scorer_metrics
    metrics = scorer_metrics(scorers[names.index(matches[0])])
    scalar_metrics = [m for m in metrics if not isinstance(m, dict)]
    metric_matches = [m for m in scalar_metrics if registry_info(m).name == selected.metric or registry_info(m).name.rsplit("/", 1)[-1] == selected.metric]
    if len(metric_matches) != 1:
        raise ConfigurationError(f"Select one scalar metric declared by scorer; available: {[registry_info(m).name for m in scalar_metrics]}")
    metric = metric_matches[0]
    semantics = task.metadata["agentexp"].get("metric_semantics", {})
    semantics = semantics.get(registry_info(metric).name, semantics.get(selected.metric, {"unit": "score", "direction": "none"}))
    if semantics.get("direction") not in {"maximize", "minimize", "none"} or not isinstance(semantics.get("unit"), str):
        raise ConfigurationError("Metric semantics must declare unit and direction")
    return {"scorer": matches[0], "scorer_params": registry_params(scorers[names.index(matches[0])]),
            "unit": semantics["unit"], "direction": semantics["direction"],
            "metric": registry_info(metric).name, "metric_params": registry_params(metric), "metric_module": metric.__module__, "reducer": selected.reducer,
            "task_version": task.version, "task_config": task.config.model_dump(mode="json", exclude_none=True),
            "task_model": str(task.model) if task.model else None, "protocol": copy.deepcopy(task.metadata["agentexp"])}
