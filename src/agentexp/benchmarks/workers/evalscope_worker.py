"""Standalone EvalScope component worker. It never runs a model or an Agent."""
from __future__ import annotations

import copy
import importlib.metadata
import json
from pathlib import Path
import sys

VERSION = "1.12.0"
SANDBOXES = {"deep_swe": "pier", "terminal_bench_v2": "harbor", "terminal_bench_v2_1": "harbor"}


def dispatch(request):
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
    from evalscope.config import TaskConfig
    name = request["source"]
    meta = BENCHMARK_REGISTRY[name]
    sandbox = SANDBOXES.get(name)
    if not sandbox and meta.data_adapter._on_inference is not DefaultDataAdapter._on_inference:
        raise ValueError(f"{name} requires an Agent/protocol bridge; its built-in Agent will not be run")
    params = copy.deepcopy(request.get("params", {}))
    hub = params.pop("dataset_hub", "modelscope")
    if set(params) - set(meta.__dataclass_fields__) or "data_adapter" in params:
        raise ValueError("Unknown EvalScope dataset parameters")
    config = TaskConfig(datasets=[name], dataset_args={name: params}, dataset_hub=hub,
                        limit=request.get("limit"), repeats=1, seed=0)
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
        return {"versions": versions, "dataset_id": adapter.dataset_id, "dataset_revision": adapter.dataset_revision,
                "evaluation_version": adapter.benchmark_meta.evaluation_version, "sandbox": sandbox,
                "cache_directory": str(DEFAULT_EVALSCOPE_CACHE_DIR)}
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
        score = adapter.calculate_metrics(state).score
        if not score.status.is_usable:
            raise ValueError(f"Official scoring unavailable: {score.model_dump(mode='json')}")
        return score.model_dump(mode="json")
    if request["action"] == "aggregate":
        scores = [SampleScore(score=Score(value=s["value"]), sample_id=s["id"], group_id=s["id"],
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


def freeze_images(sample):
    """Freeze the upstream-prepared input, without rewriting its prompt."""
    import mimetypes
    import base64
    import requests
    if isinstance(sample["input"], str):
        return
    for message in sample["input"]:
        if isinstance(message["content"], str):
            continue
        for part in message["content"]:
            if part["type"] == "text":
                continue
            if part["type"] != "image":
                raise ValueError("Only text/image inputs have an immutable resource bridge")
            uri = part["image"]
            if uri.startswith("data:"):
                continue
            if uri.startswith(("https://", "http://")):
                response = requests.get(uri, timeout=60)
                response.raise_for_status()
                data, mime = response.content, response.headers.get("Content-Type", "").split(";")[0]
            else:
                path = Path(uri)
                data, mime = path.read_bytes(), mimetypes.guess_type(path.name)[0]
            if not mime or not mime.startswith("image/"):
                raise ValueError(f"Unknown image content type: {uri}")
            part["image"] = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


if __name__ == "__main__":
    wire = sys.stdout
    sys.stdout = sys.stderr
    try:
        result = {"result": dispatch(json.load(sys.stdin))}
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    wire.write(json.dumps(result, ensure_ascii=False, allow_nan=False))
