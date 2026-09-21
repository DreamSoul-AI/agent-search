from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Plugin(StrictModel):
    plugin: str
    version: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class BenchmarkConfig(Plugin):
    split: str = "evaluation"
    backend: Literal["plugin", "inspect", "evalscope"] = "plugin"
    options: dict[str, Any] = Field(default_factory=dict)
    python: str | None = None

    @model_validator(mode="after")
    def native_options(self):
        if self.backend == "plugin" and (self.options or self.python):
            raise ValueError("benchmark.options/python require a native backend")
        return self


class ModelConfig(StrictModel):
    id: str = "mockllm/model"
    base_url: str | None = None
    api: Literal["auto", "chat_completions", "responses"] = "auto"
    generation: dict[str, Any] = Field(default_factory=dict)
    # These are estimates, never supplier invoices. No automatic online pricing.
    prices: dict[str, float] | None = None
    currency: str = "USD"
    price_version: str | None = None


class ToolsConfig(StrictModel):
    allowed: list[str] = Field(default_factory=list)
    version: str = "1"
    inspect: list[Plugin] = Field(default_factory=list)


class Shared(StrictModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    state_policy: Literal["isolated_per_trial", "inherit_per_sequence"] = "isolated_per_trial"
    resources: dict[str, Any] = Field(default_factory=dict)


class Variant(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    agent: Plugin
    initial_state: dict[str, Any] = Field(default_factory=dict)
    state_provenance: str = "empty"
    state_build_cost: float | None = None

    @model_validator(mode="after")
    def provenance(self):
        if self.initial_state and self.state_provenance == "empty":
            raise ValueError("nonempty initial_state requires state_provenance")
        return self


class Requirements(StrictModel):
    controlled_variables: list[Literal["model", "tools"]] = Field(default_factory=lambda: ["model", "tools"])
    hard_limits: list[Literal["timeout", "budget"]] = Field(default_factory=lambda: ["timeout"])


class Budget(StrictModel):
    max_tokens_per_trial: int | None = Field(default=None, gt=0)
    max_tokens_total: int | None = Field(default=None, gt=0)


class Execution(StrictModel):
    repetitions: int = Field(default=1, ge=1)
    seed: int = 42
    concurrency: int = Field(default=1, ge=1)
    timeout_seconds: float = Field(default=600, gt=0)
    budget: Budget = Field(default_factory=Budget)
    max_infra_retries: int = Field(default=0, ge=0)
    retry_backoff_seconds: float = Field(default=1, ge=0)
    human_intervention: Literal["forbid", "block_and_continue", "record_and_continue"] = "forbid"
    human_timeout_seconds: float = Field(default=3600, gt=0)


class MetricConfig(Plugin):
    required: bool = True


class ReportConfig(StrictModel):
    template: Literal["standard"] = "standard"


class ScheduleConfig(StrictModel):
    interval_seconds: float = Field(gt=0)
    overlap: Literal["skip", "queue"] = "skip"
    pause_after_consecutive_infra_failures: int = Field(default=3, ge=1)


class ExperimentConfig(StrictModel):
    schema_version: Literal[1] = 1
    name: str
    benchmark: BenchmarkConfig
    variants: list[Variant] = Field(min_length=1)
    shared: Shared = Field(default_factory=Shared)
    requirements: Requirements = Field(default_factory=Requirements)
    execution: Execution = Field(default_factory=Execution)
    metrics: list[MetricConfig] = Field(default_factory=lambda: [MetricConfig(plugin=n, required=n != "cost") for n in ("benchmark_score", "token_usage", "cost", "runtime", "human_intervention")])
    report: ReportConfig = Field(default_factory=ReportConfig)
    schedule: ScheduleConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def native_defaults(cls, data):
        if isinstance(data, dict) and data.get("benchmark", {}).get("backend", "plugin") != "plugin":
            data = dict(data)
            # Native evaluators own their sandbox/tool lifecycle. Do not claim
            # that killing our worker proves their external work has stopped.
            data.setdefault("requirements", {"controlled_variables": ["model"], "hard_limits": []})
            data.setdefault("metrics", [{"plugin": name, "required": name == "benchmark_score"}
                for name in ("benchmark_score", "token_usage", "cost", "runtime", "human_intervention")])
        return data

    @model_validator(mode="after")
    def unique_ids(self):
        if len({v.id for v in self.variants}) != len(self.variants):
            raise ValueError("variant IDs must be unique")
        if len({m.plugin for m in self.metrics}) != len(self.metrics):
            raise ValueError("metric plugins must be unique")
        if self.shared.tools.inspect and self.benchmark.backend != "inspect":
            raise ValueError("shared.tools.inspect requires benchmark.backend=inspect")
        return self


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    # File locations belong to benchmark plugins; the provided file plugins use path.
    if isinstance(data, dict):
        benchmark = data.get("benchmark", {})
        parameters = benchmark.get("parameters", {})
        if "path" in parameters:
            parameters["path"] = str((path.parent / parameters["path"]).resolve())
        if benchmark.get("backend") == "evalscope" and "local_path" in parameters:
            parameters["local_path"] = str((path.parent / parameters["local_path"]).resolve())
        if benchmark.get("python"):
            benchmark["python"] = str((path.parent / benchmark["python"]).resolve())
        # Inspect task files are interpreted relative to the experiment YAML.
        reference = benchmark.get("plugin", "")
        file, separator, name = reference.partition("@")
        if benchmark.get("backend") == "inspect" and file.endswith(".py"):
            benchmark["plugin"] = str((path.parent / file).resolve()) + (separator + name if separator else "")
        if benchmark.get("backend") == "inspect":
            for variant in data.get("variants", []):
                agent = variant.get("agent", {})
                if agent.get("plugin") == "inspect":
                    settings = agent.get("parameters", {})
                    file, separator, name = settings.get("solver", "").partition("@")
                    if file.endswith(".py"):
                        settings["solver"] = str((path.parent / file).resolve()) + (separator + name if separator else "")
    return ExperimentConfig.model_validate(data)
