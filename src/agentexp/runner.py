"""One Inspect eval per variant × benchmark; Inspect owns sample scheduling."""
from __future__ import annotations

import copy
import importlib.metadata
import os
import signal
import time
from pathlib import Path

import psutil
from inspect_ai import Epochs, eval as inspect_eval, eval_retry
from inspect_ai.log import read_eval_log
from inspect_ai.model import GenerateConfig, get_model

from .benchmarks import apply_execution_limits, build_benchmark, scorer_spec
from .config import ConfigurationError, Manifest, load_manifest, validate_entries
from .models import ModelService, ModelServiceError, local_server, owned_process, recover_services
from .solvers import check_adapter
from .observations import active_index
from .storage import (CleanupError, atomic_json, digest, entry_fingerprint, file_hash,
                      manifest_lock, read_json, redact, tree_hash, unique_directory)


def versions():
    return {d.metadata["Name"].lower(): d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}


def generation_config(manifest, variant):
    config = { "temperature": 0.0, "max_tokens": 2048, **variant.generation,
                              "cache": False, "max_retries": manifest.execution.request_retries,
                              "timeout": variant.model.request_timeout_seconds or manifest.execution.request_timeout_seconds,
                              "max_connections": manifest.execution.concurrency}
    if variant.model.type == "llama_cpp":
        config["extra_body"] = {**config.get("extra_body", {}), "cache_prompt": variant.model.cache_prompt}
        if variant.model.stream:
            config["extra_body"]["stream_options"] = {"include_usage": True}
        if config.get("top_k") is not None:
            config["extra_body"]["top_k"] = config.pop("top_k")
    return GenerateConfig(**config).model_dump(mode="json", exclude_none=True)


def prepare(manifest: Manifest):
    """Prepare and compare protocol/data once, without launching inference."""
    manifest = manifest.model_copy(deep=True)
    for variant in manifest.variants:
        if variant.model.type == "llama_cpp":
            variant.model.server_path = local_server(variant.model.server_path)
    validate_entries(manifest)
    plan = {"schema_version": 1, "manifest": manifest.model_dump(), "versions": versions(),
            "framework_sha256": framework_hash(), "entries": {}, "benchmarks": {}, "variants": {}}
    datasets = {}
    for variant in manifest.variants:
        adapter = check_adapter(variant.agent, variant.agent_params)
        info = {"generation": generation_config(manifest, variant), "capabilities": adapter.evidence_capabilities,
                "adapter_fingerprints": adapter.fingerprints() if hasattr(adapter, "fingerprints") else {},
                "model_sha256": file_hash(variant.model.model_path) if variant.model.model_path else None,
                "mmproj_sha256": file_hash(variant.model.mmproj_path) if variant.model.mmproj_path else None,
                "benchmarks": {}}
        if variant.model.type == "llama_cpp":
            from .models import server_arguments
            info["server_sha256"] = file_hash(variant.model.server_path)
            info["server_arguments"] = server_arguments(variant.model, variant.model.server_path)
        plan["variants"][variant.id] = info
        for entry in (variant.agent, variant.tools.factory):
            plan["entries"][entry] = entry_fingerprint(entry)
        for benchmark in manifest.benchmarks:
            task = build_benchmark(benchmark, variant)
            apply_execution_limits(task, manifest.execution)
            samples = list(task.dataset)
            for sample in samples:
                if isinstance(sample.input, list):
                    for message in sample.input:
                        if isinstance(message.content, list):
                            media = {c.type for c in message.content if c.type in {"image", "audio", "video"}}
                            if media - set(variant.model.modalities):
                                raise ConfigurationError(f"{variant.id}: model does not declare sample modalities {sorted(media)}")
            if any(s.id is None for s in samples) or len({str(s.id) for s in samples}) != len(samples):
                raise ConfigurationError("Each benchmark must provide unique stable sample IDs")
            if benchmark.limit:
                samples = samples[:benchmark.limit]
            if not samples:
                raise ConfigurationError("Empty benchmark selection")
            dataset = {"name": benchmark.name, "samples": [s.model_dump(mode="json") for s in samples]}
            if task.metadata.get("agentexp_restore"):
                dataset["task_restore"] = copy.deepcopy(task.metadata["agentexp_restore"])
            fingerprint = digest(dataset)
            if benchmark.name in datasets and digest(datasets[benchmark.name]) != fingerprint:
                raise ConfigurationError("Variants must use exactly the same frozen dataset")
            datasets[benchmark.name] = dataset
            plan["benchmarks"][benchmark.name] = {"sample_ids": [s.id for s in samples], "sha256": fingerprint}
            spec = scorer_spec(task, benchmark.score)
            spec["task_metadata"] = copy.deepcopy({k: v for k, v in task.metadata.items() if k != "agentexp"})
            spec["sandbox"] = str(task.sandbox) if task.sandbox else None
            info["benchmarks"][benchmark.name] = spec
            plan["entries"][benchmark.factory] = entry_fingerprint(benchmark.factory)
    for custom in manifest.metrics.custom:
        plan["entries"][custom.function] = entry_fingerprint(custom.function)
    if manifest.intervention.function:
        plan["entries"][manifest.intervention.function] = entry_fingerprint(manifest.intervention.function)
    plan["initial_snapshot_sha256"] = tree_hash(manifest.state_policy.initial_snapshot) if manifest.state_policy.initial_snapshot else None
    plan["billing"] = read_json(manifest.cost.billing_file) if manifest.cost.billing_file else None
    if plan["billing"]:
        billing = plan["billing"]
        if not {"currency", "version", "models"}.issubset(billing):
            raise ConfigurationError("Billing file requires currency, version and models")
        for rates in billing["models"].values():
            import math
            if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in rates.values()):
                raise ConfigurationError("Billing rates must be nonnegative numbers per million tokens")
    for group in manifest.comparisons:
        baseline = plan["variants"][group.baseline]
        for vid in group.variants:
            item = plan["variants"][vid]
            for control, evidence in [("model", "model_calls"), ("tools", "tool_events"), ("intervention", "intervention")]:
                if control in group.controlled and item["capabilities"].get(evidence) != "complete":
                    raise ConfigurationError(f"{vid} cannot support controlled {control}: incomplete {evidence}")
            if "generation" in group.controlled and item["generation"] != baseline["generation"]:
                raise ConfigurationError("Effective generation settings differ")
            for benchmark in manifest.benchmarks:
                spec = item["benchmarks"][benchmark.name]
                base = baseline["benchmarks"][benchmark.name]
                if "tools" in group.controlled and spec["protocol"]["tools"] != base["protocol"]["tools"]:
                    raise ConfigurationError("Effective benchmark tools differ between controlled variants")
                def benchmark_conditions(value):
                    return {**value, "protocol": {k: v for k, v in value["protocol"].items() if k != "tools"}}
                if "benchmarks" in group.controlled and benchmark_conditions(spec) != benchmark_conditions(base):
                    raise ConfigurationError("Benchmark scoring/protocol conditions differ")
    return plan, datasets


def framework_hash():
    root = Path(__file__).parent
    return digest({str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*.py"))})


def check_snapshot(plan, run_dir=None):
    if plan["framework_sha256"] != framework_hash() or plan["versions"] != versions():
        raise ConfigurationError("Framework or dependency versions changed; original run cannot be resumed")
    for entry, fingerprint in plan["entries"].items():
        if fingerprint != entry_fingerprint(entry):
            raise ConfigurationError(f"Plugin changed: {entry}")
    manifest = Manifest.model_validate(plan["manifest"])
    validate_entries(manifest)
    snapshot = run_dir / "initial_state" if run_dir else manifest.state_policy.initial_snapshot
    if manifest.state_policy.initial_snapshot and (not Path(snapshot).is_dir() or tree_hash(snapshot) != plan["initial_snapshot_sha256"]):
        raise ConfigurationError("Initial state snapshot changed")
    for variant in manifest.variants:
        adapter = check_adapter(variant.agent, variant.agent_params)
        fingerprints = adapter.fingerprints() if hasattr(adapter, "fingerprints") else {}
        if fingerprints != plan["variants"][variant.id].get("adapter_fingerprints", {}):
            raise ConfigurationError("Agent source dependencies changed")
        if variant.model.model_path and file_hash(variant.model.model_path) != plan["variants"][variant.id]["model_sha256"]:
            raise ConfigurationError("Model weights changed")
        if variant.model.mmproj_path and file_hash(variant.model.mmproj_path) != plan["variants"][variant.id]["mmproj_sha256"]:
            raise ConfigurationError("Visual projection weights changed")
        if variant.model.type == "llama_cpp" and file_hash(local_server(variant.model.server_path)) != plan["variants"][variant.id]["server_sha256"]:
            raise ConfigurationError("llama-server executable changed")
    return manifest


def log_paths(run_dir, unit):
    paths = sorted((run_dir / "logs" / unit["variant"] / unit["benchmark"]).glob("*.eval"), key=lambda p: p.stat().st_mtime_ns)
    return paths


def _execute(run_dir: Path, plan, index):
    from .progress import progress
    progress(f"Run directory: {run_dir}")
    manifest = Manifest.model_validate(plan["manifest"])
    index.update(ended=False, exit_code=None, owner={"pid": os.getpid(), "created_at": psutil.Process().create_time()})
    atomic_json(run_dir / "run.json", index)
    service = ModelService(run_dir)
    secret_envs = {v.model.api_key_env for v in manifest.variants if v.model.api_key_env}
    secrets = [os.environ.get(k) for k in secret_envs]
    previous_noauth = os.environ.get("AGENTEXP_NO_AUTH")
    os.environ["AGENTEXP_NO_AUTH"] = "EMPTY"
    code = 0
    fatal = None
    active_unit = None
    try:
        for variant in manifest.variants:
            units = [u for u in index["units"] if u["variant"] == variant.id and not u["ended"]]
            if not units:
                continue
            try:
                progress(f"Model service: {variant.id}")
                base_url, service_ref = service.prepare(variant.model, plan["variants"][variant.id]["model_sha256"])
                if variant.model.type == "litellm":
                    from . import litellm_provider  # registers the Inspect provider
                    model_name = f"agentexp_litellm/{variant.model.model_name}"
                    model_args = {"api_key_var": variant.model.api_key_env, "stream": variant.model.stream}
                else:
                    model_name = f"openai-api/agentexp/{variant.model.model_name}"
                    model_args = {"api_key_var": variant.model.api_key_env or "AGENTEXP_NO_AUTH", "responses_api": False,
                                  "stream": variant.model.stream}
                model = get_model(model_name, base_url=base_url, **model_args,
                                  config=GenerateConfig(**plan["variants"][variant.id]["generation"]))
                for unit in units:
                    progress(f"Benchmark: {unit['benchmark']} / {variant.id}")
                    active_unit = unit
                    benchmark = next(b for b in manifest.benchmarks if b.name == unit["benchmark"])
                    runtime = {"run_id": run_dir.name, "run_dir": str(run_dir), "variant": variant.id,
                               "benchmark": benchmark.name, "initial_snapshot": str(run_dir / "initial_state") if manifest.state_policy.initial_snapshot else None,
                               "generation": plan["variants"][variant.id]["generation"],
                               "model": model_name,
                               "execution": manifest.execution.model_dump(),
                               "context_size": variant.model.context_size if variant.model.type == "llama_cpp" else variant.model.context_window,
                               "required_evidence": sorted({evidence for group in manifest.comparisons if variant.id in group.variants
                                   for control, evidence in (("model", "model_calls"), ("generation", "model_calls"), ("tools", "tool_events"), ("intervention", "intervention")) if control in group.controlled}),
                               "intervention": manifest.intervention.model_dump(), "credential_envs": sorted(secret_envs)}
                    frozen = {"path": str(run_dir / "data" / f"{benchmark.name}.json"),
                              "sha256": plan["benchmarks"][benchmark.name]["sha256"]}
                    old_logs = log_paths(run_dir, unit)
                    recovering = unit["status"] == "running"
                    if recovering and not old_logs:
                        raise ConfigurationError("Interrupted unit has no recoverable Inspect log")
                    unit.update(status="running", service=service_ref, started_at=unit.get("started_at", time.time()))
                    segment = {"started_at": time.time(), "ended_at": None, "recovery": recovering}
                    unit["segments"].append(segment)
                    atomic_json(run_dir / "run.json", index)
                    try:
                        task = build_benchmark(benchmark, variant, frozen_data=frozen, runtime=runtime)
                        apply_execution_limits(task, manifest.execution)
                        if scorer_spec(task, benchmark.score)["protocol"] != plan["variants"][variant.id]["benchmarks"][benchmark.name]["protocol"]:
                            raise ConfigurationError("Effective task protocol changed after freezing")
                        options = dict(log_dir=str(run_dir / "logs" / variant.id / benchmark.name),
                                       max_samples=manifest.execution.concurrency, max_connections=manifest.execution.concurrency,
                                       retry_on_error=0, fail_on_error=True, continue_on_fail=True,
                                       log_realtime=False, log_buffer=1, log_model_api=True, log_images=True,
                                       display="none", score_display=False, ctl_server=False)
                        token = active_index.set((run_dir, index, unit))
                        try:
                            if recovering:
                                logs = eval_retry(str(old_logs[-1]), **options)
                            else:
                                logs = inspect_eval(task, model=model, sample_id=plan["benchmarks"][benchmark.name]["sample_ids"],
                                                    epochs=Epochs(manifest.execution.repetitions, benchmark.score.reducer),
                                                    **options)
                        finally:
                            active_index.reset(token)
                        if len(logs) != 1:
                            raise RuntimeError("Expected exactly one Inspect log for an execution unit")
                        log = logs[0]
                        if any(s.metadata.get("agentexp_configuration_error") for s in log.samples or []):
                            raise ConfigurationError("Required runtime evidence incomplete; see Inspect logs")
                        if any(s.metadata.get("agentexp_cleanup_error") for s in log.samples or []):
                            raise CleanupError("Sample cleanup failed; see Inspect logs")
                        if log.status == "cancelled":
                            raise KeyboardInterrupt()
                        unit.update(status="completed" if log.status == "success" else "error", ended=True)
                        if log.error:
                            unit["error"] = redact(log.error.message, secrets)
                    except (ConfigurationError, CleanupError, KeyboardInterrupt):
                        raise
                    except Exception as exc:
                        if recovering:
                            raise ConfigurationError(f"Inspect recovery failed: {exc}") from exc
                        unit.update(status="error", ended=True, error=redact(str(exc), secrets))
                    finally:
                        segment["ended_at"] = time.time()
                        unit["logs"] = [str(p.relative_to(run_dir)) for p in log_paths(run_dir, unit)]
                        atomic_json(run_dir / "run.json", index)
                    if not service.healthy():
                        raise ModelServiceError("Owned model service became unavailable")
                active_unit = None
            except ModelServiceError as exc:
                index.setdefault("variant_errors", []).append({"variant": variant.id, "error": str(exc)})
                service.close()
                if not manifest.execution.continue_on_variant_error:
                    break
        code = 1 if any(u["status"] != "completed" for u in index["units"]) else 0
    except KeyboardInterrupt:
        code = 130
        if active_unit:
            active_unit.update(status="running", ended=False, stop_reason="cancelled")
    except (ConfigurationError, CleanupError) as exc:
        code, fatal = 2, redact(str(exc), secrets)
    except Exception as exc:
        code, fatal = 2, redact(f"{type(exc).__name__}: {exc}", secrets)
    finally:
        try:
            service.close()
        except Exception as exc:
            code, fatal = 2, f"Model cleanup failed: {exc}"
        if previous_noauth is None:
            os.environ.pop("AGENTEXP_NO_AUTH", None)
        else:
            os.environ["AGENTEXP_NO_AUTH"] = previous_noauth
        index.update(ended=True, ended_at=time.time(), exit_code=code, reason=fatal,
                     needs_attention=code in {2, 130})
        atomic_json(run_dir / "run.json", index)
        try:
            from .reporter import generate_report
            report = generate_report([run_dir])
            index["report"] = str(report)
        except Exception as exc:
            index["report_error"] = redact(str(exc), secrets)
            if code == 0:
                code = 1
            index["exit_code"] = code
        atomic_json(run_dir / "run.json", index)
    return run_dir, code


def run_experiment(path: str | Path):
    source = Path(path).resolve()
    with manifest_lock(source):
        return _new_run(source)


def _new_run(source):
    from .progress import progress
    progress("Preparing experiment and freezing configuration/data")
    manifest = load_manifest(source)
    plan, datasets = prepare(manifest)
    run_dir = unique_directory(Path(manifest.output.root))
    plan["source"] = str(source)
    for name, dataset in datasets.items():
        atomic_json(run_dir / "data" / f"{name}.json", dataset)
    if manifest.state_policy.initial_snapshot:
        import shutil
        shutil.copytree(manifest.state_policy.initial_snapshot, run_dir / "initial_state")
        if tree_hash(run_dir / "initial_state") != plan["initial_snapshot_sha256"]:
            raise ConfigurationError("Initial state changed during freezing")
    atomic_json(run_dir / "manifest.lock.json", plan)
    index = {"schema_version": 1, "run_id": run_dir.name, "source": str(source), "created_at": time.time(),
             "ended": False, "exit_code": None, "needs_attention": False, "resume_count": 0,
             "units": [{"variant": v.id, "benchmark": b.name, "status": "not_started", "ended": False,
                        "logs": [], "segments": []} for v in manifest.variants for b in manifest.benchmarks]}
    return _execute(run_dir, plan, index)


def resume_experiment(path: str | Path):
    run_dir = Path(path).resolve()
    plan = read_json(run_dir / "manifest.lock.json")
    with manifest_lock(plan["source"]):
        return _resume_run(run_dir, plan)


def _resume_run(run_dir, plan):
    index = read_json(run_dir / "run.json")
    check_snapshot(plan, run_dir)
    if not index["ended"] and index.get("owner") and owned_process(index["owner"]) is not None:
        raise ConfigurationError("Previous Runner is still alive")
    recover_services(run_dir)
    # Only this run's disposable workspaces; evidence has separate ownership.
    import shutil
    root = (run_dir / "workspaces").resolve()
    if root.exists():
        for path in root.iterdir():
            if not path.resolve().is_relative_to(root) or path.is_symlink():
                raise CleanupError("Cannot safely clean an interrupted workspace")
            if path.is_dir():
                shutil.rmtree(path)
    if all(u["ended"] for u in index["units"]):
        return run_dir, index["exit_code"] or 0
    index["resume_count"] += 1
    index["needs_attention"] = False
    return _execute(run_dir, plan, index)
