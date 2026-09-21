"""Run an installed EvalScope benchmark without replacing its execution protocol.

This module deliberately has no eager EvalScope imports: callers can execute it
in a separate Python environment when provider dependencies conflict. Native
prediction/review files remain the source of truth; unavailable evidence is not
filled with invented zeros. The parent process owns cancellation and the ledger.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import time
from pathlib import Path
from typing import Any


_OWNED_OPTIONS = frozenset({
    "datasets", "dataset_args", "model", "model_id", "api_url", "generation_config",
    "work_dir", "no_timestamp", "use_cache", "rerun_review", "repeats", "seed",
    "eval_batch_size", "agent_config", "eval_backend", "evalscope_version",
})
_TIMEOUT_LIMITATION = (
    "execution.timeout_seconds is not mapped to a per-sample wall-clock limit by the EvalScope bridge. "
    "Configure shared.model.generation.timeout for model requests, agent.parameters.agent_config.timeout "
    "for external runners, or the benchmark's native time limits; these are not a universal hard timeout guarantee."
)


def _task_options(request: dict, output_dir: Path) -> tuple[dict, list[str]]:
    config, variant = request["config"], request["variant"]
    benchmark = config["benchmark"]
    options = copy.deepcopy(benchmark.get("options", {}))
    conflicting = _OWNED_OPTIONS.intersection(options)
    if conflicting:
        raise ValueError(f"EvalScope options cannot override framework fields: {sorted(conflicting)}")
    imports = options.pop("imports", [])
    if variant["agent"]["plugin"] != "native":
        raise ValueError("EvalScope agents use plugin='native' with parameters.agent_config; "
                         "register custom AgentRunner/AgentStrategy modules through parameters.imports")
    parameters = copy.deepcopy(variant["agent"].get("parameters", {}))
    if variant.get("initial_state"):
        raise ValueError("EvalScope native runs do not consume framework initial_state; use a native Agent configuration that declares its own state policy")
    unknown = set(parameters) - {"agent_config", "imports"}
    if unknown:
        raise ValueError(f"Unknown EvalScope agent parameters: {sorted(unknown)}")
    agent_imports = parameters.pop("imports", [])
    if not isinstance(imports, list) or not isinstance(agent_imports, list):
        raise ValueError("EvalScope imports must be lists of Python module names")
    imports = imports + agent_imports
    if any(not isinstance(name, str) or not name for name in imports):
        raise ValueError("EvalScope imports must contain nonempty Python module names")
    model = config["shared"]["model"]
    execution = config["execution"]
    dataset_args = copy.deepcopy(benchmark.get("parameters", {}))
    # 'evaluation' is our neutral default, not an upstream split name.
    split = benchmark.get("split", "evaluation")
    if split != "evaluation":
        if "eval_split" in dataset_args and dataset_args["eval_split"] != split:
            raise ValueError("benchmark.split and parameters.eval_split disagree")
        dataset_args["eval_split"] = split
    options.update(
        datasets=[benchmark["plugin"]], dataset_args={benchmark["plugin"]: dataset_args},
        model=model["id"], model_id=variant["id"],
        generation_config=copy.deepcopy(model.get("generation", {})),
        repeats=execution["repetitions"], seed=execution["seed"],
        eval_batch_size=execution["concurrency"], work_dir=str(output_dir.resolve()),
        no_timestamp=True, eval_backend="Native",
    )
    if model.get("base_url"):
        options["api_url"] = model["base_url"]
    api = model.get("api", "auto")
    if api != "auto":
        eval_type = "openai_responses_api" if api == "responses" else "openai_api"
        if options.get("eval_type", eval_type) != eval_type:
            raise ValueError("shared.model.api and EvalScope options.eval_type disagree")
        options["eval_type"] = eval_type
    elif model["id"].startswith("mockllm/"):
        options.setdefault("eval_type", "mock_llm")
    # Secrets stay in the child environment, not persisted experiment config.
    api_key_env = options.pop("api_key_env", None)
    if api_key_env:
        if "api_key" in options:
            raise ValueError("Use only one of EvalScope api_key_env or api_key")
        if not isinstance(api_key_env, str) or api_key_env not in os.environ:
            raise ValueError(f"EvalScope API key environment variable is not set: {api_key_env}")
        options["api_key"] = os.environ[api_key_env]
    if "agent_config" in parameters:
        options["agent_config"] = parameters["agent_config"]
    return options, imports


def _check_agent_override(adapter: Any, agent_config: Any) -> None:
    """Reject a requested agent when the installed adapter bypasses that hook.

    This checks upstream class contracts, never benchmark names. Bespoke loops
    are still runnable unchanged when no replacement agent was requested.
    """
    if agent_config is None:
        return
    from evalscope.api.benchmark import DefaultDataAdapter
    from evalscope.api.benchmark.adapters.agent_adapter import AgentLoopAdapter

    adapter_type = type(adapter)
    if (adapter_type.run_inference is not DefaultDataAdapter.run_inference or
            adapter_type._on_inference not in {
                DefaultDataAdapter._on_inference, AgentLoopAdapter._on_inference,
            }):
        raise ValueError(
            f"{adapter.name} uses {adapter_type.__module__}.{adapter_type.__name__}'s own "
            "inference loop and does not expose EvalScope's generic agent_config hook. "
            "Use its documented native agent entry point; the requested agent will not be silently ignored."
        )


def catalog() -> list[dict]:
    """Discover the installed upstream registry, including its version metadata."""
    import evalscope  # noqa: F401 -- imports upstream registry contributors
    from evalscope.api.registry import BENCHMARK_REGISTRY

    return [{"name": name, "version": meta.evaluation_version,
             "description": meta.pretty_name} for name, meta in sorted(BENCHMARK_REGISTRY.items())]


def _prepare(request: dict, output_dir: Path) -> tuple[Any, Any, list[str]]:
    options, modules = _task_options(request, output_dir)
    from evalscope import TaskConfig
    from evalscope.api.registry import get_agent_tool, get_benchmark, get_model_api, get_strategy

    for module in modules:
        importlib.import_module(module)
    unknown = set(options) - set(TaskConfig.model_fields)
    if unknown:
        raise ValueError(f"Unknown installed EvalScope TaskConfig options: {sorted(unknown)}")
    task_config = TaskConfig(**options)
    agent_version = request["variant"]["agent"].get("version")
    if agent_version and agent_version != importlib.metadata.version("evalscope"):
        raise ValueError(f"Native Agent version must match installed EvalScope {importlib.metadata.version('evalscope')}")
    get_model_api(task_config.eval_type)
    if task_config.agent_config is not None and task_config.agent_config.mode == "native":
        get_strategy(task_config.agent_config.strategy)
        for tool in task_config.agent_config.tools:
            get_agent_tool(tool)
    benchmark = request["config"]["benchmark"]
    adapter = get_benchmark(benchmark["plugin"], task_config)
    actual_version = adapter.benchmark_meta.evaluation_version
    if benchmark.get("version") and actual_version != benchmark["version"]:
        raise ValueError(f"EvalScope {benchmark['plugin']} evaluation version is {actual_version}, requested {benchmark['version']}")
    _check_agent_override(adapter, task_config.agent_config)
    return task_config, adapter, modules


def _capabilities(adapter: Any) -> dict:
    from evalscope.api.benchmark import DefaultDataAdapter
    from evalscope.api.benchmark.adapters.agent_adapter import AgentLoopAdapter

    standard_loop = (type(adapter).run_inference is DefaultDataAdapter.run_inference and
                     type(adapter)._on_inference in {DefaultDataAdapter._on_inference, AgentLoopAdapter._on_inference})
    agent_config = getattr(getattr(adapter, "_task_config", None), "agent_config", None)
    external = agent_config is not None and agent_config.mode == "external"
    observable = standard_loop and not external
    limitations = ["Native telemetry coverage depends on the upstream adapter; missing values remain unavailable."]
    if external:
        limitations.append("External runners may call models outside the bridge; recorded model usage is partial and model control is not guaranteed.")
    return {"controls": ["model"] if observable else [],
            "evidence": ["score", "output", "token_usage"] if observable else ["score", "output"],
            "inputs": ["native"], "state": False, "checkpoint": False,
            "external_side_effects": True,
            "limitations": limitations}


def check(request: dict) -> dict:
    """Validate installed interfaces without loading datasets or calling models."""
    errors, warnings, capabilities, variants = [], [], {}, {}
    version = importlib.metadata.version("evalscope")
    versions = {"evalscope": version, "variants": variants}
    for variant in request["config"]["variants"]:
        try:
            task_config, adapter, modules = _prepare({**request, "variant": variant}, Path.cwd() / "check-only")
            capabilities[variant["id"]] = _capabilities(adapter)
            sources = {}
            for module in modules:
                path = getattr(importlib.import_module(module), "__file__", None)
                sources[module] = hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
            benchmark_sources = {name: sources[name] for name in request["config"]["benchmark"].get("options", {}).get("imports", [])}
            versions["benchmark"] = {
                "adapter": f"{type(adapter).__module__}.{type(adapter).__qualname__}",
                "evaluation_version": adapter.benchmark_meta.evaluation_version,
                "imports": benchmark_sources,
                "local_data": _local_data_identity(request["config"]["benchmark"].get("parameters", {}).get("local_path")),
            }
            variants[variant["id"]] = {
                "agent_config": _plain(task_config.agent_config),
                "imports": {name: sources[name] for name in variant["agent"].get("parameters", {}).get("imports", [])},
            }
            if not capabilities[variant["id"]]["controls"]:
                reason = ("external runner can bypass the model bridge" if
                          task_config.agent_config is not None and task_config.agent_config.mode == "external" else
                          "benchmark owns a bespoke inference loop")
                warnings.append(f"{variant['id']}: {reason}; model/tool control cannot be guaranteed. "
                                "Use requirements.controlled_variables: [] only for an explicitly uncontrolled run.")
        except Exception as exc:
            errors.append(f"{variant['id']}: {type(exc).__name__}: {exc}")
    warnings.append("EvalScope task data, optional benchmark dependencies and sandbox availability are resolved by the native runtime at execution.")
    warnings.append("EvalScope caches agent transcripts rather than original Sample inputs. Remote dataset contents are not frozen by this bridge; pin upstream dataset_revision for reproducibility.")
    warnings.append(_TIMEOUT_LIMITATION)
    return {"errors": errors, "warnings": warnings, "versions": versions, "capabilities": capabilities}


def _local_data_identity(value: str | None) -> dict | None:
    if not value:
        return None
    path = Path(value).resolve()
    if not path.exists():
        raise ValueError(f"EvalScope local_path does not exist: {path}")
    files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
    entries = {}
    for file in files:
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        entries[file.name if path.is_file() else file.relative_to(path).as_posix()] = digest.hexdigest()
    return {"path": str(path), "sha256": hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(), "files": entries}


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported EvalScope result type: {type(value).__name__}")


def _rows(directory: Path, benchmark: str) -> dict[tuple[str, int], dict]:
    rows = {}
    for path in sorted(directory.rglob(f"{benchmark}_*.jsonl")):
        subset = path.stem[len(benchmark) + 1:]
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            index = row.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError(f"Missing EvalScope sample index in {path}:{line_number}")
            key = subset, index
            if key in rows:
                raise ValueError(f"Duplicate EvalScope sample identity: {key}")
            rows[key] = row
    return rows


def _usage(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    result = {}
    for field, short in (("input_tokens", "input"), ("output_tokens", "output"), ("total_tokens", "total")):
        value = raw.get(field, raw.get(short))
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return None
        result[field] = value
    for field in ("input_tokens_cache_read", "input_tokens_cache_write", "reasoning_tokens"):
        if raw.get(field) is not None:
            result[field] = raw[field]
    return result


def _events(prediction: dict, review: dict, configured_model: str) -> list[dict]:
    events = []
    messages = prediction.get("messages") or review.get("messages") or []
    trace = prediction.get("agent_trace") or review.get("agent_trace") or {}
    output = prediction.get("model_output") or {}
    by_id = {message.get("id"): message for message in messages if message.get("id")}
    model_events = [event for event in trace.get("events", []) if event.get("type") == "model_generate"]
    for index, event in enumerate(trace.get("events", [])):
        events.append({"kind": "native_trace", "source": "evalscope", "data": event})
        if event.get("type") == "model_generate":
            message = by_id.get(event.get("message_id"), {})
            usage = _usage(event.get("token_usage"))
            events.append({"kind": "model_call", "source": "model", "data": {
                "call_id": f"evalscope:{index}", "owner": "agent", "status": "completed",
                "model": configured_model, "actual_model": message.get("model") or None,
                "usage": usage, "usage_status": "available" if usage is not None else "unavailable",
                "usage_basis": "evalscope_native", "output": message,
                "duration_seconds": event["latency_ms"] / 1000 if event.get("latency_ms") is not None else None,
            }})
    if not model_events:
        if trace.get("framework") not in {None, "native"} or (output.get("metadata") or {}).get("source") == "agent.external":
            # The external adapter constructs this terminal envelope using the
            # configured model name. It is not evidence of a provider call.
            events.append({"kind": "native_model_output", "source": "evalscope", "data": output})
            events.append({"kind": "native_transcript", "source": "evalscope", "data": {"messages": messages}})
            return events
        output_ids = {choice.get("message", {}).get("id") for choice in output.get("choices", [])}
        output_ids.discard(None)
        assistant_messages = [message for message in messages if message.get("role") == "assistant" and
                              (message.get("source") == "generate" or message.get("perf_metrics") is not None or
                               message.get("id") in output_ids)]
        # Multi-turn adapters may expose per-request perf on each assistant
        # message even without AgentTrace. Never count final ModelOutput twice.
        for index, message in enumerate(assistant_messages):
            perf = message.get("perf_metrics") or {}
            last = index == len(assistant_messages) - 1
            usage = _usage(output.get("usage")) if last else None
            if usage is None and "input_tokens" in perf and "output_tokens" in perf:
                usage = _usage({**perf, "total_tokens": perf["input_tokens"] + perf["output_tokens"]})
            events.append({"kind": "model_call", "source": "model", "data": {
                "call_id": f"evalscope:message:{index}", "owner": "agent", "status": "completed",
                "model": configured_model, "actual_model": message.get("model") or (output.get("model") if last else None),
                "usage": usage, "usage_status": "available" if usage is not None else "unavailable",
                "usage_basis": "evalscope_native", "output": message,
                "duration_seconds": perf.get("latency"),
            }})
        if not assistant_messages:
            usage = _usage(output.get("usage"))
            events.append({"kind": "model_call", "source": "model", "data": {
                "call_id": "evalscope:output", "owner": "agent", "status": "completed",
                "model": configured_model, "actual_model": output.get("model"),
                "usage": usage, "usage_status": "available" if usage is not None else "unavailable",
                "usage_basis": "evalscope_native", "output": output,
                "duration_seconds": output.get("time"),
            }})
    events.append({"kind": "native_transcript", "source": "evalscope", "data": {"messages": messages}})
    return events


def collect_results(output_dir: Path, benchmark: str, model: str, repetitions: int = 1) -> dict:
    """Import durable upstream artifacts, also usable after a partial failure."""
    predictions = _rows(output_dir / "predictions", benchmark)
    reviews = _rows(output_dir / "reviews", benchmark)
    samples, limitations = [], []
    for subset, index in sorted(predictions.keys() | reviews.keys()):
        prediction = predictions.get((subset, index), {})
        review = reviews.get((subset, index), {})
        sample_score = review.get("sample_score") or {}
        raw_score = sample_score.get("score") or {}
        values = raw_score.get("value") or {}
        key = raw_score.get("main_score_name")
        if key is None and len(values) == 1:
            key = next(iter(values), None)
        elif key not in values:
            key = None
        scalar_reason = None
        if key is None and values:
            scalar_reason = "Native sample metrics have no valid main_score_name; all metrics are retained without selecting an arbitrary total score."
            limitations.append(scalar_reason)
        value = values.get(key)
        usable = raw_score.get("status", "success") in {"success", "fallback", "degraded"}
        if not usable or not isinstance(value, (int, float)) or not math.isfinite(value):
            value = None
        score = {"value": float(value) if value is not None else None,
                 "explanation": raw_score.get("explanation") or "",
                 "details": sample_score, "metric": key}
        if scalar_reason:
            score["unavailable_reason"] = scalar_reason
        group = sample_score.get("group_id")
        repetition = sample_score.get("generation_index")
        if group is None:
            group = f"unmapped-index-{index}" if repetitions > 1 else index
        if repetition is None:
            repetition = 0
            if repetitions > 1:
                limitations.append("An unscored sample has no upstream repeat identity; its original index is retained without guessing a group.")
        native_output = prediction.get("model_output") or {}
        choices = native_output.get("choices") or []
        output = (choices[0].get("message") or {}).get("content", "") if choices else ""
        if not isinstance(output, str):
            output = json.dumps(output, ensure_ascii=False)
        status = "error" if native_output.get("error") else ("completed" if usable and review else "scoring_error")
        trace = prediction.get("agent_trace") or review.get("agent_trace") or {}
        end_events = [event for event in trace.get("events", []) if event.get("type") == "run_end"]
        runtime = end_events[-1].get("payload", {}).get("wall_time") if end_events else None
        if end_events and end_events[-1].get("payload", {}).get("timed_out"):
            status = "timeout"
        samples.append({
            "task_id": f"{benchmark}/{subset}/{group}", "repetition": repetition,
            "status": status, "output": output, "score": score,
            "events": _events(prediction, review, model), "runtime_seconds": runtime,
            "task_snapshot": {"dataset": benchmark, "subset": subset, "group_id": group,
                              "target": review.get("target"), "input": None,
                              "input_status": "Original Sample input is not retained separately from the agent transcript by EvalScope."},
            "native": {"backend": "evalscope", "dataset": benchmark, "subset": subset,
                       "index": index, "group_id": sample_score.get("group_id"),
                       "generation_index": sample_score.get("generation_index"),
                       "prediction": prediction, "review": review},
        })
    reports = {str(path.relative_to(output_dir)): json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((output_dir / "reports").rglob("*.json"))}
    artifacts = [{"path": str(path.resolve()), "kind": "evalscope_" + path.relative_to(output_dir).parts[0]}
                 for path in sorted(output_dir.rglob("*")) if path.is_file()]
    selected_reports = [report for report in reports.values() if report.get("dataset_name") == benchmark]
    counts = [(report.get("execution_summary") or {}).get("requested") for report in selected_reports]
    planned = counts[0] if len(counts) == 1 and isinstance(counts[0], int) else None
    return {"samples": samples, "official": reports, "artifacts": artifacts, "planned_samples": planned,
            "limitations": sorted(set(limitations))}


def evaluate(request: dict, output_dir: Path) -> dict:
    """Execute one variant with the complete native task / grading pipeline."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).exists() for name in ("predictions", "reviews", "reports")):
        raise ValueError("EvalScope output directory already contains a run; use a fresh attempt directory")
    from evalscope import run_task

    task_config, adapter, modules = _prepare(request, output_dir)
    benchmark_name = request["config"]["benchmark"]["plugin"]
    actual_version = adapter.benchmark_meta.evaluation_version
    model_id = request["config"]["shared"]["model"]["id"]
    provenance = {"backend": "evalscope", "version": importlib.metadata.version("evalscope"),
                  "benchmark": benchmark_name, "evaluation_version": actual_version,
                  "adapter": f"{type(adapter).__module__}.{type(adapter).__qualname__}",
                  "model": model_id, "agent_config": _plain(task_config.agent_config),
                  "imports": modules}
    started = time.time()
    error = None
    official = None
    try:
        official = _plain(run_task(task_config))
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    result = collect_results(output_dir, benchmark_name, model_id, task_config.repeats)
    result["official"] = {"run_task": official, "reports": result["official"]}
    if task_config.agent_config is not None:
        from evalscope.api.registry import get_runner, get_strategy

        agent_config = task_config.agent_config
        external = agent_config.mode == "external"
        expected_framework = get_runner(agent_config.framework).framework if external else "native"
        expected_strategy = None if external else get_strategy(agent_config.strategy).name
        for sample in result["samples"]:
            native = sample["native"]
            trace = native["prediction"].get("agent_trace") or native["review"].get("agent_trace") or {}
            # 1.12.0 leaves framework unset on native AgentLoop traces. The
            # registered strategy and preflight loop contract identify that path.
            matches = (trace.get("framework") == expected_framework if external else
                       trace.get("framework") in {None, "native"} and trace.get("strategy") == expected_strategy)
            if not matches:
                sample["status"] = "error"
                sample["conditions_valid"] = False
                error = {"type": "AgentIdentityMismatch", "message": "Native result did not confirm the requested Agent framework"}
    incomplete = any(sample["status"] != "completed" for sample in result["samples"])
    for report in result["official"]["reports"].values():
        incomplete |= bool((report.get("execution_summary") or {}).get("incomplete"))
    result.update(status="error" if error else ("incomplete" if incomplete or not result["samples"] else "completed"),
                  error=error, provenance=provenance, started_at=started, finished_at=time.time())
    result["capabilities"] = _capabilities(adapter)
    result["limitations"].extend([
        "EvalScope retains native task loops and grading; per-sample runtime is unavailable unless upstream records it.",
        "Human intervention and judge/tool/environment costs are not inferred from missing upstream telemetry.",
        _TIMEOUT_LIMITATION,
    ])
    return result
