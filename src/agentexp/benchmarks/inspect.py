"""Discover Inspect Evals and preserve supported upstream task protocols."""
from __future__ import annotations

import ast
import base64
import copy
import importlib
import importlib.metadata
import inspect
import json
import subprocess
from functools import lru_cache, partial
from pathlib import Path

from inspect_ai import Epochs, Task, task
from inspect_ai._util.registry import _instantiate_registry_object, registry_info, registry_params, registry_lookup
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver._chain import Chain
from inspect_ai.util import SandboxEnvironmentSpec, sandboxenv
from inspect_ai.util._sandbox.docker.docker import DockerSandboxEnvironment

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
def upstream_task(params, agent, agent_params, tools, frozen_data, runtime, sample_limit=None):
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
        base = restore_task(frozen, run_dir=runtime.get("run_dir"))
        recipe = frozen["task_restore"]
    else:
        base = load_task(params["source"], params["task_params"])
        if sample_limit:
            base.dataset = MemoryDataset(list(base.dataset)[:sample_limit], name=base.dataset.name)
        recipe = freeze_task(base)
        base.sandbox = restore_sandbox(recipe["sandbox"], runtime.get("run_dir"))
        from agentexp.agents.media import freeze_images
        for index, sample in enumerate(base.dataset):
            raw = {"input": sample.input if isinstance(sample.input, str) else [m.model_dump(mode="json") for m in sample.input]}
            freeze_images(raw)
            sample.input = Sample.model_validate(raw).input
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






FORMATS = {"inspect_ai/prompt_template", "inspect_ai/system_message", "inspect_ai/assistant_message",
           "inspect_evals/answer_lines", "inspect_evals/stages_user_prompt_modifier",
           "inspect_evals/truncate_input_solver"}
GENERATORS = {"inspect_ai/generate", "inspect_ai/multiple_choice", "inspect_evals/mmlu_multiple_choice",
              "inspect_evals/docvqa_solver", "inspect_evals/bbh_solver", "inspect_evals/multiple_choice_or_freeform",
              "inspect_evals/bold_solver"}


def encode(function, kind, owner_module=None):
    info = registry_info(function)
    implementation = function
    while isinstance(implementation, partial):
        implementation = implementation.func
    path = inspect.getsourcefile(implementation)
    factory_module = owner_module if owner_module and component_factories(owner_module, kind, info.name) else implementation.__module__
    if not component_factories(factory_module, kind, info.name):
        # Some factories return a shared helper (e.g. match -> str_match_scorer).
        # Capture their factory module now, rather than looking it up on replay.
        factory = registry_lookup(kind, info.name)
        factory_module = factory.__module__
        if not component_factories(factory_module, kind, info.name):
            # Inspect's metric/reducer decorators do not preserve __module__.
            # Their closure retains the original factory callable.
            modules = {v.__module__ for v in inspect.getclosurevars(factory).nonlocals.values()
                       if inspect.isfunction(v) and component_factories(v.__module__, kind, info.name)}
            if len(modules) != 1:
                raise ConfigurationError(f"Cannot identify original factory: {info.name}")
            factory_module = modules.pop()
    factory_file = importlib.import_module(factory_module).__file__
    params = registry_params(function)
    callbacks = {}
    # Inspect's log-friendly registry parameters stringify plain functions.
    # Restore the actual importable callback, e.g. DROP's F1 answer extractor.
    captured = inspect.getclosurevars(implementation).nonlocals if inspect.isfunction(implementation) else {}
    for name in params:
        callback = captured.get(name)
        if inspect.isfunction(callback) and isinstance(params[name], str):
            module = importlib.import_module(callback.__module__)
            if getattr(module, callback.__name__, None) is not callback:
                raise ConfigurationError(f"{info.name}: callback {name} is not importable")
            source = inspect.getsourcefile(callback)
            callbacks[name] = {"module": callback.__module__, "name": callback.__name__,
                               "file": source, "sha256": file_hash(source)}
    try:
        json.dumps(params, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{info.name} has parameters which cannot be frozen") from exc
    return {"kind": kind, "name": info.name, "params": copy.deepcopy(params),
            "module": implementation.__module__, "file": path, "sha256": file_hash(path) if path else None,
            "qualname": implementation.__qualname__, "factory_module": factory_module,
            "factory_file": factory_file, "factory_sha256": file_hash(factory_file),
            "callbacks": callbacks}


def component_factories(module, kind, name):
    # Registry names are package-wide: HumanEval, MBPP and APPS all register
    # inspect_evals/verify. Resolve the factory in its original module so import
    # order cannot silently replace a frozen scorer or reporting metric.
    factories = {}
    for value in vars(importlib.import_module(module)).values():
        info = getattr(value, "__registry_info__", None)
        if callable(value) and info and info.type == kind and info.name == name:
            factories[id(value)] = value
    return factories


def create_component(module, kind, name, params):
    factories = component_factories(module, kind, name)
    if len(factories) != 1:
        raise ConfigurationError(f"Cannot uniquely restore {kind} {name} from {module}")
    return _instantiate_registry_object(next(iter(factories.values())), params)


def decode(spec):
    if not spec["file"] or file_hash(spec["file"]) != spec["sha256"]:
        raise ConfigurationError(f"Frozen component changed: {spec['name']}")
    if file_hash(spec["factory_file"]) != spec["factory_sha256"]:
        raise ConfigurationError(f"Frozen factory changed: {spec['name']}")
    importlib.import_module(spec["module"])
    params = copy.deepcopy(spec["params"])
    if spec["name"] == "inspect_evals/stages_user_prompt_modifier":
        from inspect_evals.sad.download_data import SAD
        params["task"] = SAD[params["task"]]
    for name, callback in spec["callbacks"].items():
        if file_hash(callback["file"]) != callback["sha256"]:
            raise ConfigurationError(f"Frozen callback changed: {callback['name']}")
        params[name] = getattr(importlib.import_module(callback["module"]), callback["name"])
    result = create_component(spec["factory_module"], spec["kind"], spec["name"], params)
    implementation = result
    while isinstance(implementation, partial):
        implementation = implementation.func
    if (implementation.__module__, implementation.__qualname__) != (spec["module"], spec["qualname"]):
        raise ConfigurationError(f"Frozen component implementation changed: {spec['name']}")
    return result


def solver_steps(value):
    if value is None:
        return []
    if isinstance(value, (list, Chain)):
        return [step for item in value for step in solver_steps(item)]
    return [value]


def metric_tree(value, restore=False, owner_module=None):
    if isinstance(value, list):
        return [metric_tree(v, restore, owner_module) for v in value]
    if isinstance(value, dict):
        if restore and value.get("kind") == "metric":
            return decode(value)
        return {k: metric_tree(v, restore, owner_module) for k, v in value.items()}
    return value if value is None else encode(value, "metric", owner_module)


# Keep argv and input out of the host command line. The official default image
# contains Python, and Inspect still owns cwd/env/user, timeouts and cleanup.
DOCKER_EXEC = """import base64,json,subprocess,sys
p=json.load(sys.stdin)
data=base64.b64decode(p['input']) if p['input'] is not None else None
r=subprocess.run(p['cmd'],input=data)
sys.exit(r.returncode if r.returncode >= 0 else 128-r.returncode)
"""


@sandboxenv(name="agentexp_docker")
class DefaultDockerSandbox(DockerSandboxEnvironment):
    """Native Docker lifecycle with stdin transport for oversized commands."""

    @classmethod
    async def sample_init(cls, *args, **kwargs):
        environments = await super().sample_init(*args, **kwargs)
        return {name: cls(env._service, env._project, env._working_dir) for name, env in environments.items()}

    async def exec(self, cmd, input=None, **kwargs):
        # Leave room for Compose arguments below Windows' 32767 UTF-16 limit.
        if len(subprocess.list2cmdline(cmd).encode("utf-16-le")) > 48000:
            data = input.encode("utf-8") if isinstance(input, str) else input
            input = json.dumps({"cmd": cmd, "input": base64.b64encode(data).decode("ascii") if data is not None else None})
            cmd = ["python", "-c", DOCKER_EXEC]
        return await super().exec(cmd, input=input, **kwargs)


def restore_sandbox(spec, run_dir):
    if spec is None:
        return None
    if run_dir is None:
        # Preparation freezes the configuration; only execution materializes it.
        return SandboxEnvironmentSpec(spec["type"])
    from agentexp.storage import atomic_json, digest, read_json
    path = Path(run_dir) / "sandbox" / f"{digest(spec)}.compose.yaml"
    if path.exists():
        if read_json(path) != spec["config"]:
            raise ConfigurationError("Frozen Docker scoring configuration changed")
    else:
        # JSON is valid YAML. A file preserves all native Compose fields and
        # can be read back from Inspect logs without a custom schema/provider.
        atomic_json(path, spec["config"])
    return SandboxEnvironmentSpec(spec["type"], str(path.resolve()))


def freeze_sandbox(task):
    from inspect_ai._eval.loader import resolve_task_sandbox
    from inspect_ai.util._sandbox.docker.config import COMPOSE_GENERIC_YAML
    import yaml

    sandbox = resolve_task_sandbox(task, None)
    if sandbox is None:
        return None
    if sandbox.type != "docker" or sandbox.config is not None:
        raise ConfigurationError("Custom sandbox protocol needs an additional bridge")
    config = yaml.safe_load(COMPOSE_GENERIC_YAML)
    service = config["services"]["default"]
    try:
        result = subprocess.run(["docker", "image", "inspect", service["image"], "--format", "{{json .RepoDigests}}"],
                                capture_output=True, text=True, check=True, timeout=30)
        digests = json.loads(result.stdout)
        if not digests:
            raise ValueError("Image has no repository digest")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ConfigurationError(f"Native Docker scoring requires a locally available {service['image']} image with a repository digest") from exc
    service["image"] = digests[0]
    return {"type": "agentexp_docker", "config": config}


def freeze_task(task: Task) -> dict:
    from inspect_ai.scorer._scorer import scorer_metrics
    # Environment and multi-step protocols require dedicated lifecycle bridges.
    for name in ("cleanup", "model", "model_roles", "checkpoint", "on_checkpoint", "on_resume", "approval", "early_stopping"):
        if getattr(task, name, None):
            raise ConfigurationError(f"Task protocol needs an additional bridge: {name}")
    # Experiment repetitions are authoritative, but native reduction semantics
    # must survive freezing, execution and report reconstruction.
    reducers = task.epochs_reducer or []
    for reducer in reducers:
        name, params = registry_info(reducer).name, registry_params(reducer)
        if name in {"mean", "max", "median", "mode"} and not params:
            continue
        if name == "inspect_ai/pass_at" and set(params) == {"k"} and type(params["k"]) is int and params["k"] > 0:
            continue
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
            isinstance(message.content, list) and any(part.type not in {"text", "image"} for part in message.content)
            for message in sample.input
        ):
            raise ConfigurationError("Upstream media inputs require an immutable resource bridge")
    scorers = [{**encode(s, "scorer"), "metrics": metric_tree(scorer_metrics(s), owner_module=s.__module__)} for s in task.scorer or []]
    return {"schema_version": 3, "protocol": "single_generation_v1", "setup": setup, "solver": steps,
            "sandbox": freeze_sandbox(task),
            "config": task.config.model_dump(mode="json", exclude_none=True), "epochs": task.epochs,
            "reducers": [encode(r, "score_reducer") for r in reducers],
            "scorers": scorers, "metrics": metric_tree(task.metrics), "version": task.version,
            "metadata": copy.deepcopy(task.metadata or {}),
            "policies": {k: getattr(task, k) for k in ("score_on_error", "fail_on_error", "continue_on_fail")},
            "limits": {k: getattr(task, k) for k in ("time_limit", "working_limit", "turn_limit", "message_limit", "token_limit", "cost_limit")}}


def restore_task(frozen, *, run_dir=None):
    from inspect_ai.model import GenerateConfig
    from inspect_ai.scorer._scorer import scorer_metrics
    spec = frozen["task_restore"]
    if spec.get("schema_version") != 3 or spec.get("protocol") != "single_generation_v1":
        raise ConfigurationError("Unsupported frozen upstream task protocol")
    task = Task(dataset=MemoryDataset([Sample.model_validate(s) for s in frozen["samples"]], name=frozen["name"]),
                setup=[decode(s) for s in spec["setup"]] or None,
                solver=[decode(s) for s in spec["solver"]],
                scorer=[decode(s) for s in spec["scorers"]] or None,
                metrics=metric_tree(spec["metrics"], True), metadata=copy.deepcopy(spec["metadata"]),
                config=GenerateConfig(**spec["config"]), version=spec["version"],
                sandbox=restore_sandbox(spec["sandbox"], run_dir),
                epochs=Epochs(spec["epochs"] or 1, [decode(r) for r in spec["reducers"]]) if spec["reducers"] else spec["epochs"],
                **spec["limits"], **spec["policies"])
    for scorer, saved in zip(task.scorer or [], spec["scorers"]):
        if metric_tree(scorer_metrics(scorer), owner_module=scorer.__module__) != saved["metrics"]:
            raise ConfigurationError(f"Scorer metric declarations changed: {saved['name']}")
    if spec["solver"][-1]["name"] == "inspect_evals/bbh_solver":
        # JSON serializes Enum values as integers. BBH's native solver AND
        # scorer branch on the enum, so restore the type before either runs.
        from inspect_evals.bbh.bbh import DatasetType
        for sample in task.dataset:
            sample.metadata["dataset_type"] = DatasetType(sample.metadata["dataset_type"])
    if any(s["name"] == "inspect_evals/instruction_following" for s in spec["scorers"]):
        # IFEval indexes per-instruction kwargs by integer; JSON object keys are strings.
        for sample in task.dataset:
            sample.metadata["kwargs"] = {int(k): v for k, v in sample.metadata["kwargs"].items()}
    return task
