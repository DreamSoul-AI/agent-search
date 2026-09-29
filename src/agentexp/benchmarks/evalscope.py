"""EvalScope data, prompts and scoring, with Inspect-owned Agent execution."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, SampleScore, metric, scorer

from agentexp.config import ConfigurationError
from agentexp.storage import digest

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
    result = subprocess.run(command(python), input=json.dumps({"action": action, **request}),
                            capture_output=True, text=True, encoding="utf-8", timeout=600)
    return decode(result.stdout, result.stderr, result.returncode)


async def call_async(python, action, **request):
    process = await asyncio.create_subprocess_exec(*command(python), stdin=asyncio.subprocess.PIPE,
                                                  stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        async with asyncio.timeout(120):
            stdout, stderr = await process.communicate(json.dumps({"action": action, **request}).encode("utf-8"))
        return decode(stdout.decode("utf-8"), stderr.decode("utf-8"), process.returncode)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


@lru_cache(maxsize=4)
def discover(python):
    return call(python, "catalog")


@metric
def evalscope_metrics(python: str, source: str, params: dict, versions: dict):
    def compute(scores: list[SampleScore]):
        return call(python, "aggregate", source=source, params=params, versions=versions,
                    scores=[{"id": s.sample_id, "value": s.score.value,
                             "metadata": (s.sample_metadata or {}).get("evalscope_sample", {}).get("metadata")} for s in scores])
    return compute


@scorer(metrics=[])
def evalscope_score(python: str, source: str, params: dict, versions: dict):
    async def score(state, target):
        if "sandbox_id" in state.metadata:
            from .sandbox import verify_result
            await verify_result(state)
        original = copy.deepcopy(state.metadata["evalscope_sample"])
        original["input"] = state.input if isinstance(state.input, str) else [m.model_dump(mode="json") for m in state.input]
        result = await call_async(python, "score", source=source, params=params, versions=versions,
                                  sample=original, answer=state.output.completion, result=state.metadata.get("sandbox_result"))
        return Score(value=result["value"], answer=result.get("extracted_prediction"), explanation=result.get("explanation"),
                     metadata={"evalscope_score": result})
    return score


@task(name="evalscope_task")
def upstream_task(params, agent, agent_params, tools, frozen_data, runtime, sample_limit=None):
    from . import bind_task, read_frozen_dataset
    if set(params) != {"source", "version", "task_params", "python_path", "pier_python_path"}:
        raise ConfigurationError("Invalid EvalScope source parameters")
    if params["version"] != "1.12.0":
        raise ConfigurationError("EvalScope source version changed")
    name, python, options = params["source"], params["python_path"], params["task_params"]
    description = call(python, "describe", source=name, params=options)
    if frozen_data:
        frozen = read_frozen_dataset(frozen_data)
        samples = [Sample.model_validate(s) for s in frozen["samples"]]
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
    base = Task(dataset=MemoryDataset(samples), version=description["evaluation_version"],
                scorer=evalscope_score(python, name, options, description["versions"]),
                metrics=[evalscope_metrics(python, name, options, description["versions"])],
                metadata={"source": f"evalscope/{name}", **description})
    required_tools, sandbox_versions = [], {}
    if description["sandbox"]:
        from .sandbox import bind_sandbox
        required_tools, sandbox_versions = bind_sandbox(base, description["sandbox"], python, params["pier_python_path"], runtime)
    binary = name in {"mmmu_pro", "deep_swe", "terminal_bench_v2", "terminal_bench_v2_1"}
    bound = bind_task(base, agent=agent, agent_params=agent_params, tools=tools, frozen_data=None, runtime=runtime,
                      required_tools=required_tools,
                      success_values=({"acc": 1}, {"accuracy": 1}) if binary else (),
                      failure_values=({"acc": 0}, {"accuracy": 0}) if binary else (),
                      metric_semantics={"evalscope_metrics": {"unit": "ratio", "direction": "maximize"}} if binary else {})
    bound.metadata["agentexp"].update(source=f"evalscope/{name}", source_version=params["version"],
                                     worker_versions=description["versions"], sandbox_versions=sandbox_versions)
    if description["sandbox"] and runtime:
        from .sandbox import official_agent_limit
        bound.solver = official_agent_limit(bound.solver)
    return bound
