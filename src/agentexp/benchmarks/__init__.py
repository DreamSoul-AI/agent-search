"""Reloadable Inspect tasks. The task owns prompts, environment and scoring."""
from __future__ import annotations

import copy
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample, json_dataset
from inspect_ai.scorer import exact
from inspect_ai._util.registry import registry_info, registry_params
from inspect_ai.scorer._scorer import scorer_metrics, unique_scorer_name

from agentexp.config import ConfigurationError, load_entry
from agentexp.agents.base import agent_solver, attach_cleanup, tool_spec
from agentexp.storage import digest, read_json


# Same benchmark under a different upstream name. These are source-selection
# exclusions, not input aliases: users select the canonical Inspect task(s).
# Do not merge distinct editions (e.g. MMMU-Pro, SWE-bench Pro, or Tau3).
EVALSCOPE_DUPLICATES = {
    "aime24": ("aime2024",), "aime25": ("aime2025",), "aime26": ("aime2026",),
    "arc": ("arc_easy", "arc_challenge"),
    "browsecomp": ("browse_comp",), "health_bench": ("healthbench",),
    "math_vista": ("mathvista",), "mmlu": ("mmlu_0_shot", "mmlu_5_shot"),
    "mmmlu": ("mmlu_0_shot", "mmlu_5_shot"),
    "bfcl_v3": ("bfcl",), "bfcl_v4": ("bfcl", "bfcl_prereqs"),
    "vstar_bench": ("vstar_bench_attribute_recognition", "vstar_bench_spatial_relationship_reasoning"),
    "mmmu": ("mmmu_multiple_choice", "mmmu_open"),
    "simple_qa": ("simpleqa",), "truthful_qa": ("truthfulqa",),
    "competition_math": ("math",), "logi_qa": ("agie_logiqa_en",),
    "swe_bench_verified": ("swe_bench",),
    "swe_bench_verified_agentic": ("swe_bench",),
    "swe_bench_verified_mini_agentic": ("swe_bench_verified_mini",),
    "tau2_bench": ("tau2_airline", "tau2_banking", "tau2_retail", "tau2_telecom"),
}


def benchmark_sources(registry: dict):
    """Yield catalogs in selection order; lower-priority runtimes load on demand."""
    from .inspect import discover as inspect_catalog, installed_version
    from .evalscope import discover as evalscope_catalog, default_python
    if set(registry) - {"runtime", "defaults", "custom"}:
        raise ConfigurationError("Benchmark registry accepts runtime, defaults, custom")
    for key, value in registry.items():
        if not isinstance(value, dict):
            raise ConfigurationError(f"Benchmark registry {key} must be a mapping")
    runtime = registry.get("runtime", {})
    if set(runtime) - {"evalscope_python_path", "pier_python_path"}:
        raise ConfigurationError("Benchmark runtime accepts evalscope_python_path and pier_python_path")
    inspect_entries = inspect_catalog()
    yield "inspect_evals", installed_version(), inspect_entries
    catalog = evalscope_catalog(runtime.get("evalscope_python_path", default_python()))
    excluded = {name for name, tasks in EVALSCOPE_DUPLICATES.items() if all(t in inspect_entries for t in tasks)}
    yield "evalscope", catalog["version"], [n for n in catalog["benchmarks"] if n not in excluded]
    yield "custom", "-", {n: v for n, v in registry.get("custom", {}).items() if n not in excluded}


def resolve_benchmark(name: str, registry: dict | None = None) -> dict:
    """Resolve by installed upstream catalogs, never by load success or aliases."""
    import re
    from .evalscope import default_python
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ConfigurationError(f"Use an exact benchmark name without a source prefix: {name!r}")
    registry = registry or {}
    for source, version, catalog in benchmark_sources(registry):
        if name not in catalog:
            continue
        if source == "custom":
            custom = catalog[name]
            if not isinstance(custom, dict) or "factory" not in custom:
                raise ConfigurationError(f"Custom benchmark {name!r} requires a factory")
            if set(custom) - {"factory", "params", "score", "limit"}:
                raise ConfigurationError("Custom benchmark accepts factory, params, score, limit")
            result = copy.deepcopy(custom)
            result.setdefault("params", {})
        else:
            module = "inspect" if source == "inspect_evals" else "evalscope"
            result = {"factory": f"agentexp.benchmarks.{module}:upstream_task", "params": {
                "source": name, "version": version, "task_params": {}}}
            if source == "evalscope":
                runtime = registry.get("runtime", {})
                result["params"].update(python_path=runtime.get("evalscope_python_path", default_python()),
                    pier_python_path=runtime.get("pier_python_path", default_python(".pier-venv")))
        break
    else:
        if name in EVALSCOPE_DUPLICATES:
            raise ConfigurationError(f"{name} is supplied by Inspect Evals; select: {', '.join(EVALSCOPE_DUPLICATES[name])}")
        raise ConfigurationError(f"Benchmark {name!r} is absent from Inspect Evals, EvalScope and custom definitions")
    defaults = copy.deepcopy(registry.get("defaults", {}).get(name, {}))
    if not isinstance(defaults, dict) or set(defaults) - {"params", "limit", "primary", "generation"}:
        raise ConfigurationError("Benchmark defaults accept params, limit, primary, generation")
    if not isinstance(defaults.get("generation", {}), dict):
        raise ConfigurationError("Benchmark default generation must be a mapping")
    result["name"] = name
    options = defaults.pop("params", {})
    if not isinstance(options, dict):
        raise ConfigurationError("Benchmark default params must be a mapping")
    params = result["params"]
    (params["task_params"] if source != "custom" else params).update(options)
    if "primary" in defaults:
        result["score"] = defaults.pop("primary")
    result.update(defaults)
    return result


def read_frozen_dataset(frozen_data):
    dataset = frozen_data["data"] if "data" in frozen_data else read_json(frozen_data["path"])
    if digest(dataset) != frozen_data["sha256"]:
        raise ConfigurationError("Frozen dataset has changed")
    return copy.deepcopy(dataset) if "data" in frozen_data else dataset


def use_frozen_dataset(task: Task, frozen_data: dict | None):
    if frozen_data:
        dataset = read_frozen_dataset(frozen_data)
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
        frozen = read_frozen_dataset(frozen_data)
        dataset = MemoryDataset([Sample.model_validate(s) for s in frozen["samples"]], name=frozen["name"])
    else:
        dataset = json_dataset(params["path"])
        from agentexp.agents.media import freeze_images
        for sample in dataset:
            raw = {"input": sample.input if isinstance(sample.input, str) else [m.model_dump(mode="json") for m in sample.input]}
            freeze_images(raw, Path(params["path"]).parent)
            sample.input = Sample.model_validate(raw).input
    base = Task(dataset=dataset, scorer=exact(), name="json_task", version=params.get("version", "1"))
    return bind_task(base, agent=agent, agent_params=agent_params, tools=tools,
                     frozen_data=None, runtime=runtime, metric_semantics={"mean": {"unit": "ratio", "direction": "maximize"}, "stderr": {"unit": "ratio", "direction": "minimize"}})


def build_benchmark(benchmark, variant, *, frozen_data=None, runtime=None):
    import inspect
    factory = load_entry(benchmark.factory)
    selection = {"sample_limit": benchmark.limit} if "sample_limit" in inspect.signature(factory).parameters else {}
    task = factory(params=copy.deepcopy(benchmark.params), agent=variant.agent,
                   agent_params=copy.deepcopy(variant.agent_params), tools=variant.tools.model_dump(),
                   frozen_data=frozen_data, runtime=runtime or {}, **selection)
    if not isinstance(task, Task):
        raise ConfigurationError("Benchmark factory must return an Inspect Task")
    metadata = (task.metadata or {}).get("agentexp")
    if not metadata or not {"tools", "success_values", "failure_values"}.issubset(metadata):
        raise ConfigurationError("Benchmark must use bind_task or provide its equivalent protocol metadata")
    if task.sandbox:
        import shutil
        # Custom sandbox providers perform their own prerequisite checks.
        sandbox_type = task.sandbox.type if hasattr(task.sandbox, "type") else str(task.sandbox)
        if "docker" in sandbox_type and not shutil.which("docker"):
            raise ConfigurationError("Docker is required by this benchmark")
    return task


def apply_execution_limits(task: Task, execution):
    """Experiment caps can tighten, but never remove a benchmark's limits."""
    from inspect_ai._util.error import PrerequisiteError
    from inspect_ai.scorer._reducer.registry import validate_reducer
    for reducer in task.epochs_reducer or []:
        try:
            validate_reducer(execution.repetitions, reducer)
        except PrerequisiteError as exc:
            raise ConfigurationError(str(exc)) from exc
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
    if task.epochs is not None:
        task.metadata["agentexp"]["repetitions"] = {
            "benchmark": task.epochs, "experiment": execution.repetitions,
            "effective": execution.repetitions, "policy": "experiment_overrides_task"}


def scorer_spec(task, selected):
    scorers = task.scorer or []
    if not isinstance(scorers, list):
        scorers = [scorers]
    protocol = task.metadata["agentexp"]
    declarations = []
    names = [registry_info(s).name for s in scorers]
    log_names = []
    for scorer in scorers:
        name = registry_info(scorer).name
        log_name = unique_scorer_name(scorer, log_names)
        log_names.append(log_name)
        declared = task.metrics if task.metrics is not None else scorer_metrics(scorer)
        if isinstance(declared, dict):
            declared = [declared]
        for item in declared:
            groups = item.items() if isinstance(item, dict) else [(None, [item])]
            for key, functions in groups:
                for function in functions:
                    from agentexp.benchmarks.inspect import encode
                    info = registry_info(function)
                    semantics = protocol.get("metric_semantics", {})
                    semantics = semantics.get(info.name, semantics.get(info.name.rsplit("/", 1)[-1], {}))
                    declarations.append({"scorer": name, "scorer_log_name": log_name, "scorer_params": registry_params(scorer),
                        "metric": info.name, "metric_params": registry_params(function), "metric_module": function.__module__,
                        "metric_restore": encode(function, "metric", owner_module=scorer.__module__),
                        "input_key": key, "path": [], "unit": semantics.get("unit", "score"),
                        "direction": semantics.get("direction", "none")})
    reducer = (selected.reducer if selected else None) or "mean"
    native_reducers = []
    if task.epochs_reducer:
        from inspect_ai.scorer._reducer.registry import reducer_log_names
        native_reducers = reducer_log_names(task.epochs_reducer)
        if selected and selected.reducer and selected.reducer not in native_reducers:
            raise ConfigurationError(f"Primary reducer must retain upstream selection: {native_reducers}")
        reducer = (selected.reducer if selected else None) or native_reducers[0]
    if reducer not in {"mean", "max", "median", "mode"} and reducer not in native_reducers:
        raise ConfigurationError("Supported reducers: mean, max, median, mode, and declared native pass_at_k")
    primary = None
    if selected:
        matches = [d for d in declarations if (d["scorer"] == selected.scorer or d["scorer_log_name"] == selected.scorer)
                   and (d["metric"] == selected.metric or d["metric"].rsplit("/", 1)[-1] == selected.metric)
                   and (selected.input_key is None or d["input_key"] == selected.input_key)]
        if len(matches) != 1:
            raise ConfigurationError(f"Primary metric is not uniquely declared: {selected.scorer}/{selected.metric}; "
                                     f"available: {[(d['scorer'], d['metric'], d['input_key']) for d in declarations]}")
        primary = {**matches[0], "path": selected.path}
    elif len(declarations) == 1:
        primary = declarations[0]
    result = {"scorer": names[0] if len(names) == 1 else None, "metric": None,
              "scorer_log_name": log_names[0] if len(log_names) == 1 else None,
              "unit": "score", "direction": "none", "path": [], **(primary or {}),
              "reducer": reducer, "all_metrics": [{**d, "reducer": r} for r in native_reducers or [reducer] for d in declarations], "scorers": names,
              "task_version": task.version, "task_config": task.config.model_dump(mode="json", exclude_none=True),
              "task_model": str(task.model) if task.model else None, "protocol": copy.deepcopy(protocol)}
    if result["direction"] not in {"maximize", "minimize", "none"}:
        raise ConfigurationError("Metric direction must be maximize, minimize or none")
    return result
