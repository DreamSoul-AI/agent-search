"""EvalScope data, prompts and scoring, with Inspect-owned Agent execution."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import anyio
import psutil

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, SampleScore, metric, scorer, score_reducer

from agentexp.config import ConfigurationError
from agentexp.models import stop_process
from agentexp.storage import CleanupError, digest

WORKER = Path(__file__).parent / "workers/evalscope_worker.py"


def default_python(environment=".evalscope-venv"):
    return str(Path(__file__).parents[3] / environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))


def command(python):
    if not Path(python).is_file():
        raise ConfigurationError(f"Missing EvalScope interpreter: {python}; install requirements/evalscope.txt")
    return [str(python), "-X", "utf8", str(WORKER)]


def decode(stdout, stderr, code):
    if code:
        raise ConfigurationError(f"EvalScope worker failed: {stderr[-2000:]}")
    result = json.loads(stdout)
    if "error" in result:
        raise ConfigurationError(result["error"])
    return result["result"]


def call(python, action, **request):
    with subprocess.Popen(command(python), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8") as process:
        identity = process_identity(process)
        try:
            stdout, stderr = process.communicate(json.dumps({"action": action, **request}), timeout=600)
            return decode(stdout, stderr, process.returncode)
        finally:
            if process.poll() is None:
                stop_process(identity) if identity else process.kill()
                process.wait()


def process_identity(process):
    try:
        return {"pid": process.pid, "created_at": psutil.Process(process.pid).create_time()}
    except psutil.NoSuchProcess:
        return None


async def call_async(python, action, **request):
    owner = uuid4().hex if request.get("code_sandbox") else None
    if owner:
        request["owner"] = owner
    process = await asyncio.create_subprocess_exec(*command(python), stdin=asyncio.subprocess.PIPE,
                                                  stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    identity = process_identity(process)
    try:
        async with asyncio.timeout(600 if owner else 120):
            stdout, stderr = await process.communicate(json.dumps({"action": action, **request}).encode("utf-8"))
        return decode(stdout.decode("utf-8"), stderr.decode("utf-8"), process.returncode)
    finally:
        with anyio.CancelScope(shield=True):
            try:
                if process.returncode is None:
                    if identity:
                        await asyncio.to_thread(stop_process, identity)
                    else:
                        process.kill()
                    await process.wait()
            finally:
                if owner:
                    try:
                        await asyncio.to_thread(call, python, "cleanup_code_sandbox", owner=owner)
                    except Exception as exc:
                        raise CleanupError(f"EvalScope scoring sandbox cleanup failed (owner={owner}): {exc}") from exc


@lru_cache(maxsize=4)
def discover(python):
    return call(python, "catalog")


@metric
def evalscope_metrics(python: str, source: str, params: dict, versions: dict):
    def compute(scores: list[SampleScore]):
        native = []
        for sample in scores:
            metadata = sample.score.metadata or {}
            for index, raw in enumerate(metadata.get("evalscope_rounds", [sample.score.model_dump(mode="json")])):
                score = Score.model_validate(raw)
                native.append({"id": sample.sample_id,
                    "generation_index": (score.metadata or {}).get("evalscope_epoch", index + 1) - 1,
                    "score": {**(score.metadata or {}).get("evalscope_score", {}), "value": score.value},
                    "metadata": (sample.sample_metadata or {}).get("evalscope_sample", {}).get("metadata")})
        return call(python, "aggregate", source=source, params=params, versions=versions,
                    scores=native)
    return compute


@score_reducer
def evalscope_rounds():
    """Carry each official score to its native aggregator without averaging it."""
    def reduce(scores):
        return Score(value={}, metadata={"evalscope_rounds": [s.model_dump(mode="json") for s in scores]})
    return reduce


@scorer(metrics=[])
def evalscope_score(python: str, source: str, params: dict, versions: dict, code_sandbox: dict | None = None):
    async def score(state, target):
        if "sandbox_id" in state.metadata:
            from .sandbox import verify_result
            await verify_result(state)
        original = copy.deepcopy(state.metadata["evalscope_sample"])
        original["input"] = state.input if isinstance(state.input, str) else [m.model_dump(mode="json") for m in state.input]
        result = await call_async(python, "score", source=source, params=params, versions=versions,
                                  sample=original, answer=state.output.completion, result=state.metadata.get("sandbox_result"),
                                  code_sandbox=code_sandbox)
        return Score(value=result["value"], answer=result.get("extracted_prediction"), explanation=result.get("explanation"),
                     metadata={"evalscope_score": result, "evalscope_epoch": state.epoch})
    return score


@task(name="evalscope_task")
def upstream_task(params, agent, agent_params, tools, frozen_data, runtime, sample_limit=None):
    from . import bind_task, read_frozen_dataset
    if set(params) != {"source", "version", "task_params", "python_path", "pier_python_path"}:
        raise ConfigurationError("Invalid EvalScope source parameters")
    if params["version"] != "1.12.0":
        raise ConfigurationError("EvalScope source version changed")
    name, python, options = params["source"], params["python_path"], params["task_params"]
    frozen = read_frozen_dataset(frozen_data) if frozen_data else None
    resources = frozen.get("evalscope_resources") if frozen else None
    description = call(python, "describe", source=name, params=options, code_sandbox=resources)
    if frozen_data:
        samples = [Sample.model_validate(s) for s in frozen["samples"]]
        if bool(resources) != description["code_sandbox"]:
            raise ConfigurationError("Frozen EvalScope scoring resources do not match the native protocol")
    else:
        prepared = call(python, "prepare", source=name, params=options, limit=sample_limit, versions=description["versions"])
        samples = []
        for index, row in enumerate(prepared):
            raw = copy.deepcopy(row)
            input = raw.pop("input")
            metadata = raw.get("metadata") or {}
            sid = metadata.get("task_id") or metadata.get("id") or f"{raw.get('subset_key', 'test')}:{raw.get('id', index)}"
            resource = {}
            if description["sandbox"]:
                from .sandbox import describe_sample
                input, resource = describe_sample(row, description["sandbox"], python, params["pier_python_path"])
                sid = resource["task_id"]
            if isinstance(input, list):
                # Upstream message IDs are random transport IDs, not question content.
                for message_index, message in enumerate(input):
                    message["id"] = digest([name, sid, message_index])[:24]
            samples.append(Sample(id=sid, input=input, target=raw.get("target", ""), choices=raw.get("choices"),
                                  metadata={"evalscope_sample": raw, **resource}))
        if description["code_sandbox"]:
            resources = call(python, "prepare_code_sandbox", source=name, params=options, versions=description["versions"])
    base = Task(dataset=MemoryDataset(samples), version=description["evaluation_version"],
                epochs=Epochs(1, evalscope_rounds()),
                scorer=evalscope_score(python, name, options, description["versions"], resources),
                metrics=[evalscope_metrics(python, name, options, description["versions"])],
                metadata={"source": f"evalscope/{name}", **description})
    required_tools, sandbox_versions = [], {}
    if description["sandbox"]:
        from .sandbox import bind_sandbox
        required_tools, sandbox_versions = bind_sandbox(base, description["sandbox"], python, params["pier_python_path"], runtime)
    binary = description["code_sandbox"] or name in {"mmmu_pro", "deep_swe", "terminal_bench_v2", "terminal_bench_v2_1"}
    bound = bind_task(base, agent=agent, agent_params=agent_params, tools=tools, frozen_data=None, runtime=runtime,
                      required_tools=required_tools,
                      success_values=({"acc": 1}, {"accuracy": 1}) if binary else (),
                      failure_values=({"acc": 0}, {"accuracy": 0}) if binary else (),
                      metric_semantics={"evalscope_metrics": {"unit": "ratio", "direction": "maximize"}} if binary else {})
    bound.metadata["agentexp"].update(source=f"evalscope/{name}", source_version=params["version"],
                                     worker_versions=description["versions"], sandbox_versions=sandbox_versions)
    if resources:
        bound.metadata["evalscope_resources"] = resources
        bound.metadata["agentexp"]["scoring_sandbox"] = resources
    if description["sandbox"] and runtime:
        from .sandbox import official_agent_limit
        bound.solver = official_agent_limit(bound.solver)
    return bound
