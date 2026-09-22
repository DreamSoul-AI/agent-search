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
            from .llama_options import validate_options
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
    reducer: str = "mean"


class Benchmark(StrictModel):
    name: Identifier
    factory: str
    params: dict[str, Any] = Field(default_factory=dict)
    limit: Positive | None = None
    score: ScoreConfig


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
    raw = copy.deepcopy(yaml.safe_load(path.read_text(encoding="utf-8")))
    from .composition import expand_experiment
    raw = expand_experiment(raw, path.parent)
    from .catalog import resolve_catalogs
    resolve_catalogs(raw, path.parent)
    manifest = Manifest.model_validate(raw)
    data = manifest.model_dump()
    base = path.parent
    for field, key in [("output", "root"), ("state_policy", "initial_snapshot"), ("cost", "billing_file")]:
        if data[field][key]:
            data[field][key] = str((base / data[field][key]).resolve())
    for variant in data["variants"]:
        for key in ("model_path", "mmproj_path", "server_path"):
            if variant["model"][key]:
                variant["model"][key] = str((base / Path(variant["model"][key]).expanduser()).resolve())
        variant["agent_params"] = resolve_params(variant["agent_params"], base)
        variant["tools"]["params"] = resolve_params(variant["tools"]["params"], base)
    for benchmark in data["benchmarks"]:
        benchmark["params"] = resolve_params(benchmark["params"], base)
    for metric in data["metrics"]["custom"]:
        metric["params"] = resolve_params(metric["params"], base)
    return Manifest.model_validate(data)


def validate_entries(manifest: Manifest):
    from inspect_ai.model import GenerateConfig
    import locale
    if locale.getpreferredencoding(False).lower().replace("-", "") != "utf8":
        raise ConfigurationError("Inspect requires UTF-8 mode: launch with python -X utf8 -m agentexp (or PYTHONUTF8=1)")
    for variant in manifest.variants:
        check_signature(variant.agent, params=variant.agent_params)
        check_signature(variant.tools.factory, params=variant.tools.params)
        unknown = set(variant.generation) - GenerateConfig.model_fields.keys()
        owned = set(variant.generation) & {"cache", "max_retries", "timeout", "max_connections"}
        unsupported = set(variant.generation) & {"fallback_models", "batch", "internal_tools", "adaptive_connections"}
        if unknown or owned or unsupported or variant.generation.get("num_choices", 1) != 1:
            raise ConfigurationError(f"Unsupported generation fields: {unknown}; execution-owned fields: {owned}")
        if set(variant.generation.get("extra_body", {})) & {"model", "messages", "tools", "tool_choice", "stream", "n"}:
            raise ConfigurationError("extra_body cannot override model, conversation or tool protocol")
        GenerateConfig(**variant.generation)
        model = variant.model
        if model.type == "llama_cpp" and "cache_prompt" in variant.generation.get("extra_body", {}):
            raise ConfigurationError("Set model.cache_prompt instead of generation.extra_body.cache_prompt")
        if model.api_key_env and not os.environ.get(model.api_key_env):
            raise ConfigurationError(f"Missing credential environment variable: {model.api_key_env}")
        for file in (model.model_path, model.mmproj_path, model.server_path):
            if file and not Path(file).is_file():
                raise ConfigurationError(f"Model/server file missing: {file}")
        if model.type == "litellm":
            from .litellm_provider import validate_generation
            validate_generation(variant.generation)
    from .storage import redact
    if redact(manifest.model_dump()) != manifest.model_dump():
        raise ConfigurationError("Inline credentials are not allowed; pass environment variable names")
    for benchmark in manifest.benchmarks:
        check_signature(benchmark.factory, params=benchmark.params, agent="", agent_params={}, tools={}, frozen_data=None, runtime={})
    for metric in manifest.metrics.custom:
        check_signature(metric.function, evidence={}, params=metric.params)
    if manifest.intervention.function:
        function = check_signature(manifest.intervention.function, request={})
        if not inspect.iscoroutinefunction(function):
            raise ConfigurationError("Intervention callbacks must be async so cancellation can be bounded")
    if manifest.state_policy.initial_snapshot and not Path(manifest.state_policy.initial_snapshot).is_dir():
        raise ConfigurationError("initial_snapshot must be a directory")
