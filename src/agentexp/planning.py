from __future__ import annotations

import dataclasses
import importlib.metadata
import hashlib
import inspect
import platform
import random
import sys
import time
from pathlib import Path

from . import __version__
from .config import ExperimentConfig
from .plugins import create
from .storage import Store, canonical, digest, identity, write_json


def plugin_identity(plugin):
    path = Path(inspect.getfile(type(plugin)))
    value = {"class": f"{type(plugin).__module__}:{type(plugin).__qualname__}", "version": getattr(plugin, "version", getattr(getattr(plugin, "spec", None), "version", None)), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if hasattr(plugin, "provenance"):
        value["dependencies"] = plugin.provenance()
    return value


def framework_source():
    return digest({path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(__file__).parent.glob("*.py"))})


async def validate(config: ExperimentConfig) -> dict:
    if config.benchmark.backend != "plugin":
        from .native import validate as validate_native
        return validate_native(config)
    errors, warnings, agents, versions = [], [], {}, {}
    benchmark = create("benchmarks", config.benchmark)
    tasks = await benchmark.tasks(config.benchmark.split)
    if not tasks:
        errors.append("benchmark selected no tasks")
    ids = [task.id for task in tasks]
    if len(set(ids)) != len(ids):
        errors.append("benchmark task IDs must be unique")
    if config.shared.state_policy == "inherit_per_sequence":
        if not benchmark.allows_state:
            errors.append("benchmark protocol forbids state inheritance")
        positions = [(t.sequence, t.position) for t in tasks]
        if len(set(positions)) != len(positions):
            errors.append("task positions must be unique within each sequence")
    allowed = set(config.shared.tools.allowed)
    supported_tools = getattr(benchmark, "available_tools", None)
    if supported_tools is not None and not allowed <= set(supported_tools):
        errors.append(f"benchmark does not provide configured actions: {sorted(allowed - set(supported_tools))}")
    versions["benchmark"] = plugin_identity(benchmark)
    metrics = [(m, create("metrics", m)) for m in config.metrics]
    versions["metrics"] = {m.plugin: plugin_identity(plugin) for m, plugin in metrics}
    for variant in config.variants:
        agent = create("agents", variant.agent)
        agents[variant.id] = agent
        caps = agent.capabilities
        missing = set(config.requirements.controlled_variables) | set(benchmark.required_controls)
        missing -= caps.controls
        if missing:
            errors.append(f"{variant.id}: cannot control {sorted(missing)}")
        if not benchmark.required_inputs <= caps.inputs:
            errors.append(f"{variant.id}: incompatible benchmark input modalities")
        if (config.shared.state_policy == "inherit_per_sequence" or variant.initial_state) and not caps.state:
            errors.append(f"{variant.id}: explicit state transfer not supported")
        if "timeout" in config.requirements.hard_limits and (caps.external_side_effects or getattr(benchmark, "external_side_effects", True)):
            errors.append(f"{variant.id}: cannot confirm remote side effects stop at the timeout")
        if "budget" in config.requirements.hard_limits:
            errors.append(f"{variant.id}: strict total-token reservation is not supported; Inspect accounts after calls. Remove budget from hard_limits only if a measured stopping threshold is acceptable")
        if config.execution.max_infra_retries and (not benchmark.retry_safe or caps.external_side_effects or getattr(benchmark, "external_side_effects", True)):
            errors.append(f"{variant.id}: infrastructure replay cannot be guaranteed safe")
        available = set(caps.evidence) | {"score", "output", "runtime", "human_intervention"}
        for setting, metric in metrics:
            missing_evidence = metric.spec.requires - available
            if missing_evidence:
                (errors if setting.required else warnings).append(f"{variant.id}/{setting.plugin}: missing evidence {sorted(missing_evidence)}")
        if variant.initial_state and variant.state_build_cost is None:
            warnings.append(f"{variant.id}: initial-state construction cost is unknown")
        warnings.extend(f"{variant.id}: {w}" for w in caps.limitations)
        versions[variant.id] = plugin_identity(agent)
    if any(m.plugin == "cost" for m in config.metrics):
        cost = next(m for m in config.metrics if m.plugin == "cost")
        if not config.shared.model.prices or not config.shared.model.price_version:
            (errors if cost.required else warnings).append("cost: model rate estimates unavailable without prices and price_version; tool/environment invoices are not automatically available")
    if config.execution.budget.max_tokens_per_trial or config.execution.budget.max_tokens_total:
        warnings.append("Token thresholds are checked between calls/dispatches; in-flight calls can exceed them. Unknown usage stops further dispatch.")
    if config.shared.model.id.startswith("mockllm/"):
        warnings.append("Inspect mock provider: integration verification only; not a real-model performance result")
    else:
        warnings.append("Remote model service termination/billing cannot be confirmed by stopping the local worker; interrupted in-flight calls require reconciliation.")
    warnings.append("Plugins are trusted installed Python; input/reference separation is an API boundary, not an OS security sandbox.")
    # Validate generation fields against the pinned engine without making a request.
    from inspect_ai.model import GenerateConfig
    if config.shared.model.api != "auto" and not config.shared.model.id.startswith(("openai/", "openai-api/")):
        errors.append("explicit model.api requires openai/ or openai-api/; other providers select their own protocol")
    generation = config.shared.model.generation
    unsupported = set(generation) - set(GenerateConfig.model_fields)
    if unsupported:
        errors.append(f"unsupported model generation fields: {sorted(unsupported)}")
    else:
        GenerateConfig(**generation)
    if generation.get("max_retries", 0) != 0:
        errors.append("model max_retries must be 0: retries belong to Attempt policy")
    if config.shared.model.prices:
        valid_rates = {"input_per_million", "output_per_million", "cache_read_per_million", "cache_write_per_million"}
        if set(config.shared.model.prices) - valid_rates or any(v < 0 for v in config.shared.model.prices.values()):
            errors.append("invalid model price keys or negative rates")
    return {"status": "not_runnable" if errors else "runnable_with_limits" if warnings else "runnable", "errors": errors, "warnings": warnings, "tasks": [dataclasses.asdict(t) for t in tasks], "protocol": benchmark.protocol, "versions": versions, "capabilities": {v: dataclasses.asdict(a.capabilities) | {"controls": sorted(a.capabilities.controls), "evidence": sorted(a.capabilities.evidence), "inputs": sorted(a.capabilities.inputs)} for v, a in agents.items()}}


async def plan(store: Store, config: ExperimentConfig) -> dict:
    if config.benchmark.backend != "plugin":
        from .native import plan as plan_native
        return plan_native(store, config)
    checked = await validate(config)
    if checked["errors"]:
        raise ValueError("Experiment cannot run:\n" + "\n".join(checked["errors"]))
    frozen = config.model_dump(mode="json")
    # Resolve and freeze installed plugin versions; resume detects implementation drift.
    frozen["benchmark"]["version"] = checked["versions"]["benchmark"]["version"]
    for variant in frozen["variants"]:
        variant["agent"]["version"] = checked["versions"][variant["id"]]["version"]
    for metric in frozen["metrics"]:
        metric["version"] = checked["versions"]["metrics"][metric["plugin"]]["version"]
    experiment_id = identity("exp")
    experiment = {"id": experiment_id, "name": config.name, "status": "planned", "created_at": time.time(), "config": frozen, "tasks": checked["tasks"], "task_digest": digest(checked["tasks"]), "protocol": checked["protocol"], "versions": checked["versions"], "capabilities": checked["capabilities"], "environment_external_side_effects": getattr(create("benchmarks", config.benchmark), "external_side_effects", True), "limitations": checked["warnings"], "framework_version": __version__, "engine_version": importlib.metadata.version("inspect_ai"), "python": sys.version, "host": {"system": platform.platform(), "machine": platform.machine(), "processor": platform.processor()}, "cancel_requested": False}
    experiment["framework_source_sha256"] = framework_source()
    experiment["dependencies"] = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata.get("Name")}
    trials = []
    for variant in config.variants:
        for repetition in range(config.execution.repetitions):
            for task in checked["tasks"]:
                key = [variant.id, task["id"], repetition]
                trial_id = f"trial_{digest([experiment_id, key])[:20]}"
                sequence = f"{variant.id}:{repetition}:{task['sequence']}" if config.shared.state_policy == "inherit_per_sequence" else trial_id
                trials.append({"id": trial_id, "experiment_id": experiment_id, "task_id": task["id"], "variant_id": variant.id, "repetition": repetition, "sequence": sequence, "position": task["position"], "status": "pending", "selected_attempt": None, "created_at": time.time()})
    random.Random(config.execution.seed).shuffle(trials)
    # Random dispatch order is frozen. Dependencies still determine sequence order.
    for order, trial in enumerate(trials):
        trial["dispatch_order"] = order
    # A crash cannot expose a partially expanded experiment as its full plan.
    with store.connection() as connection:
        connection.execute("INSERT INTO records VALUES(?,?,?,?)", ("experiment", experiment_id, None, canonical(experiment)))
        connection.executemany("INSERT INTO records VALUES(?,?,?,?)", [("trial", trial["id"], experiment_id, canonical(trial)) for trial in trials])
    write_json(store.directory(experiment_id) / "experiment.json", experiment)
    return experiment


def check_versions(experiment: dict):
    if experiment.get("framework_source_sha256") and framework_source() != experiment["framework_source_sha256"]:
        raise ValueError("framework implementation changed since planning; restore the recorded version or create a new experiment")
    if importlib.metadata.version("inspect_ai") != experiment["engine_version"]:
        raise ValueError("Inspect version changed since planning")
    config = experiment["config"]
    expected = experiment["versions"]
    current = {"benchmark": plugin_identity(create("benchmarks", config["benchmark"]))}
    current.update({v["id"]: plugin_identity(create("agents", v["agent"])) for v in config["variants"]})
    for key, value in current.items():
        if value != expected[key]:
            raise ValueError(f"plugin implementation changed since planning: {key}; create a new experiment")
