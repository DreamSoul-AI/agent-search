"""Strict manifest parsing; resolving paths never changes process cwd."""
from __future__ import annotations

import copy
import importlib
import inspect
import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


Positive = Annotated[int, Field(strict=True, gt=0)]
NonNegative = Annotated[int, Field(strict=True, ge=0)]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]


class ConfigurationError(ValueError):
    pass


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class ModelConfig(StrictModel):
    type: Literal["llama_cpp", "openai_compatible", "litellm"]
    model_name: str = Field(min_length=1)
    model_path: str | None = None
    n_gpu_layers: Annotated[int, Field(strict=True, ge=-1)] = -1
    context_size: Positive = 4096
    context_window: Positive | None = None
    port: Annotated[int, Field(strict=True, ge=1, le=65535)] = 8080
    base_url: str | None = None
    api_key_env: str | None = None
    server_path: str | None = None
    mmproj_path: str | None = None
    modalities: list[Literal["text", "image"]] = Field(default_factory=lambda: ["text"])
    runtime_options: dict[str, Any] = Field(default_factory=dict)
    cache_prompt: bool = False
    stream: bool = False
    request_timeout_seconds: Annotated[float, Field(gt=0)] | None = None
    catalog_source: dict[str, Any] | None = None

    @model_validator(mode="after")
    def endpoint(self):
        if self.type == "llama_cpp":
            if not self.model_path or self.base_url:
                raise ValueError("llama_cpp requires model_path and does not accept base_url")
            from agentexp.models import validate_options
            validate_options(self.runtime_options)
            if "image" in self.modalities and not self.mmproj_path:
                raise ValueError("Local VLM requires mmproj_path")
        elif self.model_path or self.mmproj_path or self.server_path or self.runtime_options:
            raise ValueError("Remote models cannot have local model files or runtime options")
        elif self.type == "openai_compatible" and not self.base_url:
            raise ValueError("openai_compatible requires base_url and does not accept model_path")
        if self.type == "litellm" and not self.api_key_env:
            raise ValueError("litellm requires an explicit api_key_env credential reference")
        if "text" not in self.modalities or len(set(self.modalities)) != len(self.modalities):
            raise ValueError("modalities must include text, with no duplicates")
        if self.base_url:
            from urllib.parse import urlsplit
            url = urlsplit(self.base_url)
            if url.scheme not in {"http", "https"} or not url.netloc or url.username or url.password or url.query:
                raise ValueError("base_url must be an HTTP(S) endpoint without credentials or query parameters")
        if self.api_key_env and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env):
            raise ValueError("api_key_env must name an environment variable")
        return self


class ToolsConfig(StrictModel):
    factory: str = "agentexp.tools:empty"
    params: dict[str, Any] = Field(default_factory=dict)


class Variant(StrictModel):
    id: Identifier
    agent: str
    agent_params: dict[str, Any] = Field(default_factory=dict)
    model: ModelConfig
    generation: dict[str, Any] = Field(default_factory=dict)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)


class ScoreConfig(StrictModel):
    scorer: str
    metric: str
    reducer: str | None = None
    path: list[str] = Field(default_factory=list)
    input_key: str | None = None


class Benchmark(StrictModel):
    name: Identifier
    factory: str
    params: dict[str, Any] = Field(default_factory=dict)
    limit: Positive | None = None
    score: ScoreConfig | None = None
    generation: dict[str, Any] = Field(default_factory=dict)


CONTROLLED = {"model", "generation", "tools", "benchmarks", "execution", "state_policy", "intervention"}


class Comparison(StrictModel):
    baseline: str
    variants: list[str] = Field(min_length=2)
    controlled: list[str] = Field(default_factory=lambda: sorted(CONTROLLED))


class StatePolicy(StrictModel):
    scope: Literal["per_sample"] = "per_sample"
    initial_snapshot: str | None = None


class Budget(StrictModel):
    max_tokens_per_task: Positive | None = None


class Execution(StrictModel):
    concurrency: Positive = 1
    repetitions: Positive = 1
    timeout_seconds_per_task: Positive | None = None
    max_turns_per_task: Positive | None = None
    request_retries: NonNegative = 2
    request_timeout_seconds: Positive = 120
    continue_on_variant_error: bool = True
    budget: Budget = Field(default_factory=Budget)


class CustomMetric(StrictModel):
    name: Identifier
    function: str
    params: dict[str, Any] = Field(default_factory=dict)
    required_evidence: list[str] = Field(default_factory=list)


class Metrics(StrictModel):
    pass_k: list[Positive] = Field(default_factory=list)
    custom: list[CustomMetric] = Field(default_factory=list)


class Intervention(StrictModel):
    policy: Literal["forbid", "callback"] = "forbid"
    function: str | None = None
    timeout_seconds: Positive | None = None

    @model_validator(mode="after")
    def callback(self):
        if self.policy == "callback" and (not self.function or not self.timeout_seconds):
            raise ValueError("callback requires function and timeout_seconds")
        if self.policy == "forbid" and (self.function or self.timeout_seconds):
            raise ValueError("forbid does not accept callback settings")
        return self


class Cost(StrictModel):
    scope: Literal["api_fees"] = "api_fees"
    billing_file: str | None = None


class Output(StrictModel):
    root: str = "./eval_results"


class Manifest(StrictModel):
    name: str = Field(min_length=1)
    description: str = ""
    variants: list[Variant] = Field(min_length=1)
    benchmarks: list[Benchmark] = Field(min_length=1)
    comparisons: list[Comparison] = Field(default_factory=list)
    state_policy: StatePolicy = Field(default_factory=StatePolicy)
    execution: Execution = Field(default_factory=Execution)
    metrics: Metrics = Field(default_factory=Metrics)
    intervention: Intervention = Field(default_factory=Intervention)
    cost: Cost = Field(default_factory=Cost)
    output: Output = Field(default_factory=Output)

    @model_validator(mode="after")
    def relationships(self):
        for values, label in [(self.variants, "variant"), (self.benchmarks, "benchmark"), (self.metrics.custom, "metric")]:
            ids = [getattr(v, "id", getattr(v, "name", None)) for v in values]
            if len(set(ids)) != len(ids):
                raise ValueError(f"Duplicate {label} identifiers")
        variants = {v.id: v for v in self.variants}
        for group in self.comparisons:
            if len(set(group.variants)) != len(group.variants) or group.baseline not in group.variants:
                raise ValueError("Comparison baseline must belong to unique variant list")
            if set(group.variants) - variants.keys() or set(group.controlled) - CONTROLLED:
                raise ValueError("Unknown comparison variant or controlled field")
            baseline = variants[group.baseline]
            for field in set(group.controlled) & {"model", "generation", "tools"}:
                if any(getattr(variants[v], field) != getattr(baseline, field) for v in group.variants):
                    raise ValueError(f"Controlled variable differs: {field}")
        if any(k > self.execution.repetitions for k in self.metrics.pass_k):
            raise ValueError("pass_k cannot exceed repetitions")
        if len(set(self.metrics.pass_k)) != len(self.metrics.pass_k):
            raise ValueError("Duplicate pass_k values")
        reserved = {"primary", "completion_rate", "throughput", "tokens", "api_fees", "agent_seconds", "total_seconds", "setup_seconds", "scoring_seconds",
                    "human_intervention_rate", "intervention_requests", "intervention_wait_seconds", "intervention_refused", "intervention_timeouts",
                    "error_rate", "timeout_rate", "limit_rate", "cancelled_rate", "interrupted_rate"}
        if any(m.name in reserved for m in self.metrics.custom):
            raise ValueError("Custom metric cannot replace a built-in metric")
        return self


def load_entry(entry: str):
    try:
        module, name = entry.split(":", 1)
        result = getattr(importlib.import_module(module), name)
        if not callable(result):
            raise TypeError("entry is not callable")
        return result
    except (ValueError, ImportError, AttributeError, TypeError) as exc:
        raise ConfigurationError(f"Cannot load entry {entry}: {exc}") from exc


def check_signature(entry: str, **kwargs):
    function = load_entry(entry)
    try:
        inspect.signature(function).bind(**kwargs)
    except TypeError as exc:
        raise ConfigurationError(f"Incompatible entry {entry}: {exc}") from exc
    return function


def resolve_params(value, base: Path):
    """Only explicit path/file keys are paths; arbitrary strings remain untouched."""
    if isinstance(value, dict):
        return {k: str((base / v).resolve()) if isinstance(v, str) and (k in {"path", "file"} or k.endswith(("_path", "_file"))) else resolve_params(v, base) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_params(v, base) for v in value]
    return value


def load_manifest(path: str | Path) -> Manifest:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return manifest_from_mapping(raw, path.parent)


def manifest_from_mapping(raw: dict, base: Path) -> Manifest:
    base = Path(base).resolve()
    raw = expand_experiment(raw, base)
    manifest = Manifest.model_validate(raw)
    data = manifest.model_dump()
    for field, key in [("output", "root"), ("state_policy", "initial_snapshot"), ("cost", "billing_file")]:
        if data[field][key]:
            data[field][key] = str((base / data[field][key]).resolve())
    for metric in data["metrics"]["custom"]:
        metric["params"] = resolve_params(metric["params"], base)
    return Manifest.model_validate(data)


def validate_generation_settings(generation, model):
    from inspect_ai.model import GenerateConfig
    unknown = set(generation) - GenerateConfig.model_fields.keys()
    owned = set(generation) & {"cache", "max_retries", "timeout", "max_connections"}
    unsupported = set(generation) & {"fallback_models", "batch", "internal_tools", "adaptive_connections"}
    if unknown or owned or unsupported or generation.get("num_choices", 1) != 1:
        raise ConfigurationError(f"Unsupported generation fields: {unknown}; execution-owned fields: {owned}")
    if set(generation.get("extra_body", {})) & {"model", "messages", "tools", "tool_choice", "stream", "n"}:
        raise ConfigurationError("extra_body cannot override model, conversation or tool protocol")
    GenerateConfig(**generation)
    if model.type == "llama_cpp" and "cache_prompt" in generation.get("extra_body", {}):
        raise ConfigurationError("Set model.cache_prompt instead of generation.extra_body.cache_prompt")
    if model.type == "litellm":
        from agentexp.models.litellm import validate_generation
        validate_generation(generation)


def validate_entries(manifest: Manifest):
    from agentexp.models.catalog import merge_generation
    import locale
    if locale.getpreferredencoding(False).lower().replace("-", "") != "utf8":
        raise ConfigurationError("Inspect requires UTF-8 mode: launch with python -X utf8 -m agentexp (or PYTHONUTF8=1)")
    for variant in manifest.variants:
        check_signature(variant.agent, params=variant.agent_params)
        check_signature(variant.tools.factory, params=variant.tools.params)
        model = variant.model
        validate_generation_settings(variant.generation, model)
        if model.api_key_env and not os.environ.get(model.api_key_env):
            raise ConfigurationError(f"Missing credential environment variable: {model.api_key_env}")
        for file in (model.model_path, model.mmproj_path, model.server_path):
            if file and not Path(file).is_file():
                raise ConfigurationError(f"Model/server file missing: {file}")
    from agentexp.storage import redact
    if redact(manifest.model_dump()) != manifest.model_dump():
        raise ConfigurationError("Inline credentials are not allowed; pass environment variable names")
    for benchmark in manifest.benchmarks:
        for variant in manifest.variants:
            validate_generation_settings(merge_generation(variant.generation, benchmark.generation), variant.model)
        check_signature(benchmark.factory, params=benchmark.params, agent="", agent_params={}, tools={}, frozen_data=None, runtime={})
    for metric in manifest.metrics.custom:
        check_signature(metric.function, evidence={}, params=metric.params)
    if manifest.intervention.function:
        function = check_signature(manifest.intervention.function, request={})
        if not inspect.iscoroutinefunction(function):
            raise ConfigurationError("Intervention callbacks must be async so cancellation can be bounded")
    if manifest.state_policy.initial_snapshot and not Path(manifest.state_policy.initial_snapshot).is_dir():
        raise ConfigurationError("initial_snapshot must be a directory")

class Registries(StrictModel):
    models: str | None = None
    agents: str | None = None
    benchmarks: str | None = None


class Matrix(StrictModel):
    agents: list[Identifier] = Field(min_length=1)
    models: list[Identifier] = Field(min_length=1)
    benchmarks: list[str] = Field(min_length=1)


def default_registry_directory() -> Path:
    return Path(__file__).resolve().parents[2] / "configs"


def resolve_model_name(name: str, registry: dict, base: Path) -> str:
    from agentexp.models.catalog import catalog_models
    names = set(registry.get("profiles", {}))
    if registry.get("catalog"):
        names.update(catalog_models((base / registry["catalog"]["path"]).resolve()))
    if name in names:
        return name
    aliases = registry.get("aliases", {})
    if not isinstance(aliases, dict):
        raise ConfigurationError("Model aliases must be a mapping")
    if name in aliases:
        target = aliases[name]
        if not isinstance(target, str) or target not in names:
            raise ConfigurationError(f"Model alias {name!r} must refer to an existing exact model ID")
        return target
    candidates = sorted(n for n in names if n.casefold().startswith(name.casefold()))
    if len(candidates) != 1:
        raise ConfigurationError(f"Model {name!r} has {len(candidates)} matches: {candidates}; use an exact ID or alias")
    return candidates[0]


def _read(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError(f"Registry must be a mapping: {path}")
    return value


def _select(registry: dict, key: str, kind: str) -> dict:
    if key not in registry or not isinstance(registry[key], dict):
        raise ConfigurationError(f"Unknown {kind}: {key}")
    return copy.deepcopy(registry[key])


def expand_experiment(raw: dict, base: Path) -> dict:
    """Expand the sole public configuration format into a frozen Manifest."""
    if not isinstance(raw, dict):
        raise ConfigurationError("Experiment must be a mapping")
    if "matrix" not in raw:
        raise ConfigurationError("Experiment requires matrix.agents/models/benchmarks; inline manifests are not supported")
    raw = copy.deepcopy(raw)
    if "variants" in raw or "benchmarks" in raw:
        raise ConfigurationError("Use matrix; inline variants/benchmarks are not supported")
    registries = Registries.model_validate(raw.pop("registry", {}))
    matrix = Matrix.model_validate(raw.pop("matrix", {}))
    for name in ("agents", "models", "benchmarks"):
        selected = getattr(matrix, name)
        if len(selected) != len(set(selected)):
            raise ConfigurationError(f"Duplicate matrix {name}")
    paths = {k: (base / v).resolve() if v else default_registry_directory() / f"{k}.yaml"
             for k, v in registries.model_dump().items()}
    catalogs = {k: _read(v) for k, v in paths.items()}
    model_registry = catalogs["models"]
    if set(model_registry) - {"catalog", "runtime", "profiles", "aliases"}:
        raise ConfigurationError("Model registry accepts catalog, runtime, profiles, aliases")
    resolved_models = [resolve_model_name(m, model_registry, paths["models"].parent) for m in matrix.models]
    if len(set(resolved_models)) != len(resolved_models):
        raise ConfigurationError("Model selections resolve to the same variant")
    for original, resolved in zip(matrix.models, resolved_models):
        if original != resolved:
            from agentexp.progress import progress
            progress(f"Model: {original} -> {resolved}")
    generation = raw.pop("generation", {})
    agent_overrides = raw.pop("agent_overrides", {})
    if not isinstance(agent_overrides, dict) or set(agent_overrides) - set(matrix.agents):
        raise ConfigurationError("agent_overrides must refer to selected agents")
    overrides = raw.pop("benchmark_overrides", {})
    if not isinstance(generation, dict) or not isinstance(overrides, dict):
        raise ConfigurationError("generation and benchmark_overrides must be mappings")
    if set(overrides) - set(matrix.benchmarks):
        raise ConfigurationError("Overrides must refer to selected benchmarks")
    baseline = raw.pop("compare_agents", None)
    if baseline is not None and (baseline not in matrix.agents or len(matrix.agents) < 2 or "comparisons" in raw):
        raise ConfigurationError("compare_agents must name a selected baseline; do not also set comparisons")
    variants = []
    groups = []
    from agentexp.models.catalog import merge_generation, resolve_catalogs
    for model_id in resolved_models:
        profile = model_registry.get("profiles", {}).get(model_id)
        if profile is None:
            catalog = copy.deepcopy(model_registry.get("catalog"))
            if not isinstance(catalog, dict):
                raise ConfigurationError(f"Unknown model profile and no catalog: {model_id}")
            catalog["variant"] = model_id
            profile = {"model": {"catalog": catalog}}
        else:
            profile = copy.deepcopy(profile)
        if set(profile) - {"model", "generation"} or "model" not in profile:
            raise ConfigurationError(f"Model profile {model_id} accepts model and generation")
        selected = {"variants": [profile]}
        resolve_catalogs(selected, paths["models"].parent)
        model = profile["model"]
        runtime = model_registry.get("runtime", {}).get(model["type"], {})
        # Explicit profile values take precedence over machine defaults.
        for key, value in runtime.items():
            model.setdefault(key, value)
        for key in ("model_path", "mmproj_path", "server_path"):
            if model.get(key):
                model[key] = str((paths["models"].parent / Path(model[key]).expanduser()).resolve())
        group = []
        for agent_id in matrix.agents:
            agent = _select(catalogs["agents"], agent_id, "agent")
            if set(agent) - {"factory", "params", "tools"} or "factory" not in agent:
                raise ConfigurationError(f"Agent {agent_id} accepts factory, params, tools")
            agent = resolve_params(agent, paths["agents"].parent)
            override = agent_overrides.get(agent_id, {})
            if not isinstance(override, dict) or set(override) - {"params", "tools"}:
                raise ConfigurationError("Agent overrides accept params and tools")
            for key, value in override.items():
                if not isinstance(value, dict):
                    raise ConfigurationError("Agent override params/tools must be mappings")
                value = resolve_params(value, base)
                if key == "tools":
                    if set(value) - {"factory", "params"} or not isinstance(value.get("params", {}), dict):
                        raise ConfigurationError("Tool overrides accept factory and params")
                    previous = agent.get("tools", {})
                    agent[key] = {**previous, **value, "params": {**previous.get("params", {}), **value.get("params", {})}}
                else:
                    agent[key] = {**agent.get(key, {}), **value}
            variant_id = f"{agent_id}--{model_id}"
            group.append(variant_id)
            variants.append({"id": variant_id, "agent": agent["factory"],
                             "agent_params": agent.get("params", {}),
                             "tools": agent.get("tools", {}),
                             "model": copy.deepcopy(model),
                             "generation": merge_generation(profile.get("generation", {}), generation)})
        if baseline is not None:
            groups.append({"baseline": f"{baseline}--{model_id}", "variants": group})
    benchmarks = []
    from agentexp.benchmarks import resolve_benchmark
    benchmark_registry = resolve_params(catalogs["benchmarks"], paths["benchmarks"].parent)
    for key in matrix.benchmarks:
        benchmark = resolve_benchmark(key, benchmark_registry)
        override = copy.deepcopy(overrides.get(key, {}))
        if not isinstance(override, dict) or set(override) - {"params", "limit", "primary", "generation"}:
            raise ConfigurationError("Benchmark overrides accept params, limit, primary and generation")
        benchmark_generation = override.pop("generation", {})
        if not isinstance(benchmark_generation, dict):
            raise ConfigurationError("Benchmark generation must be a mapping")
        benchmark["generation"] = merge_generation(benchmark.get("generation", {}), benchmark_generation)
        task_params = benchmark["params"]["task_params"] if benchmark["factory"] in {"agentexp.benchmarks.inspect:upstream_task", "agentexp.benchmarks.evalscope:upstream_task"} else benchmark["params"]
        task_params.update(resolve_params(override.pop("params", {}), base))
        if "primary" in override:
            benchmark["score"] = override.pop("primary")
        benchmark.update(override)
        benchmarks.append(benchmark)
    raw.update(variants=variants, benchmarks=benchmarks)
    if groups:
        raw["comparisons"] = groups
    return raw
