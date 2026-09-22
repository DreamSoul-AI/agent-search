"""Resolve reusable registries into the existing, fully concrete manifest."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml
from pydantic import Field

from .config import ConfigurationError, Identifier, StrictModel, resolve_params


class Registries(StrictModel):
    models: str
    agents: str
    benchmarks: str


class Matrix(StrictModel):
    agents: list[Identifier] = Field(min_length=1)
    models: list[Identifier] = Field(min_length=1)
    benchmarks: list[Identifier] = Field(min_length=1)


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
    """Inline manifests remain valid. Registry paths are relative to their file.

    Matrix expansion is explicit: no recursive includes, implicit discovery,
    or silent skipping of unsupported combinations.
    """
    if not isinstance(raw, dict):
        raise ConfigurationError("Experiment must be a mapping")
    if "registry" not in raw and "matrix" not in raw:
        return raw
    raw = copy.deepcopy(raw)
    if "variants" in raw or "benchmarks" in raw:
        raise ConfigurationError("Use either matrix or inline variants/benchmarks")
    registries = Registries.model_validate(raw.pop("registry", {}))
    matrix = Matrix.model_validate(raw.pop("matrix", {}))
    for name in ("agents", "models", "benchmarks"):
        selected = getattr(matrix, name)
        if len(selected) != len(set(selected)):
            raise ConfigurationError(f"Duplicate matrix {name}")
    paths = {k: (base / v).resolve() for k, v in registries.model_dump().items()}
    catalogs = {k: _read(v) for k, v in paths.items()}
    model_registry = catalogs["models"]
    if set(model_registry) - {"catalog", "runtime", "profiles"}:
        raise ConfigurationError("Model registry accepts catalog, runtime, profiles")
    generation = raw.pop("generation", {})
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
    from .catalog import merge_generation, resolve_catalogs
    for model_id in matrix.models:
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
            variant_id = f"{agent_id}--{model_id}"
            group.append(variant_id)
            variants.append({"id": variant_id, "agent": agent["factory"],
                             "agent_params": resolve_params(agent.get("params", {}), paths["agents"].parent),
                             "tools": resolve_params(agent.get("tools", {}), paths["agents"].parent),
                             "model": copy.deepcopy(model),
                             "generation": merge_generation(profile.get("generation", {}), generation)})
        if baseline is not None:
            groups.append({"baseline": f"{baseline}--{model_id}", "variants": group})
    benchmarks = []
    for key in matrix.benchmarks:
        benchmark = _select(catalogs["benchmarks"], key, "benchmark")
        benchmark["params"] = resolve_params(benchmark.get("params", {}), paths["benchmarks"].parent)
        override = copy.deepcopy(overrides.get(key, {}))
        if not isinstance(override, dict) or set(override) - {"params", "limit"}:
            raise ConfigurationError("Benchmark overrides accept params and limit")
        benchmark["params"].update(resolve_params(override.pop("params", {}), base))
        benchmark.update(override)
        benchmarks.append({**benchmark, "name": key})
    raw.update(variants=variants, benchmarks=benchmarks)
    if groups:
        raw["comparisons"] = groups
    return raw
