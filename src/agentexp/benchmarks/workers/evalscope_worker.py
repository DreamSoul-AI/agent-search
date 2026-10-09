"""Standalone EvalScope component worker. It never runs a model or an Agent."""
from __future__ import annotations

import copy
from contextlib import closing
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys

# This interpreter has isolated EvalScope dependencies; share only the input
# resource utility with the main runtime, not its Inspect task implementation.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from agentexp.agents.media import freeze_images

VERSION = "1.12.0"
SANDBOXES = {"deep_swe": "pier", "terminal_bench_v2": "harbor", "terminal_bench_v2_1": "harbor"}
CODE_SANDBOXES = {"humaneval_plus", "mbpp_plus", "multiple_humaneval", "multiple_mbpp", "bigcodebench_hard", "live_code_bench"}


def cleanup_code_sandbox(owner):
    """Also works after a killed worker or a partially created native pool."""
    import docker
    if not re.fullmatch(r"[a-f0-9]{32}", owner):
        raise ValueError("Invalid scoring sandbox owner")
    marker = "AGENTEXP_SCORING_OWNER=" + owner
    with closing(docker.from_env(timeout=30)) as client:
        for container in client.containers.list(all=True, filters={"name": "sandbox-"}):
            if marker in container.attrs.get("Config", {}).get("Env", []):
                try:
                    container.remove(force=True)
                except docker.errors.NotFound:
                    pass
    return {"cleaned": owner}


def prepare_code_sandbox(adapter):
    """Use the upstream build recipe, then freeze an immutable local image ID."""
    import docker
    from evalscope.api.sandbox import prepare_docker_image
    from ms_enclave.sandbox.model import DockerSandboxConfig
    config = dict(adapter.benchmark_meta.sandbox_config or {})
    if config.get("volumes") or config.get("privileged") or config.get("ports"):
        raise ValueError("Code scoring requires an isolated container without host mounts or published ports")
    image_spec = adapter.get_sandbox_image_spec()
    build = prepare_docker_image(image_spec).model_dump() if image_spec else None
    image = build["image_tag"] if build else config.get("image", "python:3.11-slim")
    with closing(docker.from_env(timeout=600)) as client:
        try:
            resolved = client.images.get(image)
        except docker.errors.ImageNotFound:
            resolved = client.images.pull(image)
        config.update(image=resolved.id, network_enabled=False, remove_on_exit=True)
    return {"config": DockerSandboxConfig.model_validate(config).model_dump(mode="json"), "build": build}


def score_in_code_sandbox(adapter, state, recipe, owner):
    """Native scoring, with transport failures kept separate from wrong code."""
    import docker
    from evalscope.api.mixin.code_execution_sandbox_mixin import EnclaveCodeExecutionBackend
    from evalscope.api.sandbox import shutdown_sandbox_service
    from ms_enclave.sandbox.model import ExecutionStatus
    errors = []

    class CheckedBackend(EnclaveCodeExecutionBackend):
        def start(self):
            super().start()
            # The pinned local manager exposes sandbox instances. Observe native
            # command results before PythonExecutor discards their exit codes.
            for sandbox in self.manager._sandboxes.values():
                execute = sandbox.execute_command
                async def checked(*args, _execute=execute, **kwargs):
                    result = await _execute(*args, **kwargs)
                    if result.status == ExecutionStatus.ERROR and result.exit_code < 0:
                        errors.append(result.stderr or "Docker command transport failed")
                    return result
                sandbox.execute_command = checked

        def execute(self, *args, **kwargs):
            result = super().execute(*args, **kwargs)
            if result.get("status") == "error" and (
                not result.get("tool_name") or str(result.get("error", "")).startswith("Execution failed:")
            ):
                errors.append(result.get("error") or "Sandbox tool failed")
            return result

    config = copy.deepcopy(recipe["config"])
    with closing(docker.from_env(timeout=30)) as client:
        if client.images.get(config["image"]).id != config["image"]:
            raise ValueError("Frozen scoring image changed")
    config["env_vars"]["AGENTEXP_SCORING_OWNER"] = owner
    adapter._task_config.sandbox.default_config = config
    # Build resolution already happened during preparation; never rebuild or
    # substitute a mutable tag while scoring a frozen experiment.
    adapter._backend = CheckedBackend(adapter.benchmark_meta, adapter._task_config)
    try:
        adapter.ensure_sandbox_ready()
        score = adapter.calculate_metrics(state).score
        metadata = score.metadata or {}
        failure = metadata.get("error") or (metadata.get("detailed_results") or {}).get("error")
        if errors or failure:
            raise RuntimeError(f"Official scoring infrastructure failed: {errors or failure}")
        return score
    finally:
        adapter.sandbox_finalize()
        shutdown_sandbox_service()
        cleanup_code_sandbox(owner)


def dispatch(request):
    if request["action"] == "cleanup_code_sandbox":
        return cleanup_code_sandbox(request["owner"])
    dist = importlib.metadata.distribution("evalscope")
    if dist.version != VERSION:
        raise ValueError(f"EvalScope {VERSION} is required, found {dist.version}")
    if request["action"] == "catalog":
        root = Path(dist.locate_file("evalscope/benchmarks/_meta"))
        if not root.is_dir():
            raise ValueError("EvalScope benchmark catalog is unavailable")
        return {"version": VERSION, "benchmarks": sorted(p.stem for p in root.glob("*.json"))}
    versions = {d.metadata["Name"].lower(): d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}
    if request.get("versions", versions) != versions:
        raise ValueError("EvalScope environment changed since preparation")
    import evalscope  # registers the upstream components
    from evalscope.api.registry import BENCHMARK_REGISTRY, get_benchmark
    from evalscope.api.benchmark import DefaultDataAdapter
    from evalscope.api.dataset import Sample
    from evalscope.api.evaluator import TaskState
    from evalscope.api.metric import SampleScore, Score
    from evalscope.api.model import ModelOutput
    from evalscope.config import TaskConfig, SandboxTaskConfig
    name = request["source"]
    if name == "refcoco":
        from jdk4py import JAVA
        os.environ["PATH"] = str(JAVA.parent) + os.pathsep + os.environ.get("PATH", "")
    meta = BENCHMARK_REGISTRY[name]
    sandbox = SANDBOXES.get(name)
    if not sandbox and any(getattr(meta.data_adapter, method) is not getattr(DefaultDataAdapter, method)
                           for method in ("run_inference", "_on_inference", "_on_inference_start", "_on_inference_end")):
        raise ValueError(f"{name} requires an Agent/protocol bridge; its built-in Agent will not be run")
    from evalscope.api.mixin import CodeExecutionSandboxMixin
    code_sandbox = issubclass(meta.data_adapter, CodeExecutionSandboxMixin)
    if code_sandbox and name not in CODE_SANDBOXES:
        raise ValueError(f"{name} requires the native scoring sandbox bridge; host code execution is not enabled")
    params = copy.deepcopy(request.get("params", {}))
    hub = params.pop("dataset_hub", "modelscope")
    if set(params) - set(meta.__dataclass_fields__) or "data_adapter" in params:
        raise ValueError("Unknown EvalScope dataset parameters")
    config = TaskConfig(datasets=[name], dataset_args={name: params}, dataset_hub=hub,
                        limit=request.get("limit"), repeats=1, seed=0,
                        sandbox=SandboxTaskConfig(enabled=code_sandbox, engine="docker", pool_size=1))
    adapter = get_benchmark(name, config)
    if type(adapter).batch_match_score is not DefaultDataAdapter.batch_match_score:
        raise ValueError(f"{name} requires batch scoring; unsupported by the sample scorer")
    if adapter.use_llm_judge:
        raise ValueError(f"{name} requires a judge model bridge")
    if sandbox:
        allowed = {"task_ids", "languages", "categories", "sample_seed"} if sandbox == "pier" else set()
        if set(params.get("extra_params", {})) - allowed:
            raise ValueError("Sandbox inference options belong to the selected Agent and experiment, not EvalScope's built-in Agent")
        if params.get("shuffle"):
            raise ValueError("Sandbox shuffling requires a reproducible source protocol")
    if request["action"] == "describe":
        from evalscope.constants import DEFAULT_EVALSCOPE_CACHE_DIR
        if request.get("code_sandbox"):
            import docker
            image = request["code_sandbox"]["config"]["image"]
            with closing(docker.from_env(timeout=30)) as client:
                if client.images.get(image).id != image:
                    raise ValueError("Frozen scoring image changed")
        return {"versions": versions, "dataset_id": adapter.dataset_id, "dataset_revision": adapter.dataset_revision,
                "evaluation_version": adapter.benchmark_meta.evaluation_version, "sandbox": sandbox,
                "code_sandbox": code_sandbox,
                "cache_directory": str(DEFAULT_EVALSCOPE_CACHE_DIR)}
    if request["action"] == "prepare_code_sandbox" and code_sandbox:
        return prepare_code_sandbox(adapter)
    if request["action"] == "prepare":
        samples = []
        for subset, dataset in adapter.load_dataset().items():
            for sample in dataset:
                if any(getattr(sample, field, None) for field in ("tools", "files", "setup", "sandbox")):
                    raise ValueError("Sample requires an additional resource/tool bridge")
                raw = sample.model_dump(mode="json")
                raw["subset_key"] = raw.get("subset_key") or subset
                freeze_images(raw)
                samples.append(raw)
                if request.get("limit") and len(samples) >= request["limit"]:
                    return samples
        return samples
    if request["action"] == "score":
        sample = Sample.model_validate(request["sample"])
        if sandbox:
            result = request["result"]
            exception = result.get("exception_info")
            if exception and exception.get("exception_type") != "AgentTimeoutError":
                raise ValueError(f"Official verification failed: {exception}")
            reward = (result.get("verifier_result") or {}).get("rewards", {}).get("reward")
            if type(reward) not in (int, float) or reward not in (0, 1):
                raise ValueError("Missing or non-binary official reward")
            sample.metadata["result"] = {"trial_results": [result]} if sandbox == "pier" else result
        state = TaskState(model="agentexp", sample=sample, completed=True,
                          output=ModelOutput.from_content(model="agentexp", content=request["answer"]))
        score = (score_in_code_sandbox(adapter, state, request["code_sandbox"], request["owner"])
                 if code_sandbox else adapter.calculate_metrics(state).score)
        if not score.status.is_usable:
            raise ValueError(f"Official scoring unavailable: {score.model_dump(mode='json')}")
        return score.model_dump(mode="json")
    if request["action"] == "aggregate":
        scores = [SampleScore(score=Score.model_validate(s["score"]), sample_id=s["id"], group_id=s["id"],
                              generation_index=s["generation_index"],
                              sample_metadata=s.get("metadata")) for s in request["scores"]]
        result = {}
        for score in adapter.aggregate_scores(scores):
            key = score.metric_name
            if score.dimensions:
                key += ":" + json.dumps(score.dimensions, sort_keys=True, separators=(",", ":"))
            if key in result:
                raise ValueError(f"Ambiguous upstream aggregate metric: {key}")
            result[key] = score.score
        return result
    raise ValueError(f"Unknown component action: {request['action']}")


if __name__ == "__main__":
    wire = sys.stdout
    sys.stdout = sys.stderr
    try:
        result = {"result": dispatch(json.load(sys.stdin))}
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    wire.write(json.dumps(result, ensure_ascii=False, allow_nan=False))
