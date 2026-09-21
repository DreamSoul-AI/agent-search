"""Isolated upstream evaluator entry point. No application environment is loaded."""
from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import sys
import traceback
from pathlib import Path


async def execute(request: dict, directory: Path) -> dict:
    config, variant = request["config"], request["variant"]
    benchmark = config["benchmark"]
    if benchmark["backend"] == "evalscope":
        from .evalscope_backend import evaluate
        result = evaluate(request, directory)
        return await result if inspect.isawaitable(result) else result

    from . import inspect_backend
    options = dict(benchmark.get("options", {}))
    reserved = {"tasks", "task_args", "model", "model_base_url", "model_args", "solver", "log_dir", "metadata", "epochs", "max_samples", "time_limit", "token_limit"}
    conflict = reserved & options.keys()
    if conflict:
        raise ValueError(f"Inspect options are owned by framework configuration: {sorted(conflict)}")
    options.update(epochs=config["execution"]["repetitions"], max_samples=config["execution"]["concurrency"],
                   time_limit=config["execution"]["timeout_seconds"])
    if config["execution"]["budget"].get("max_tokens_per_trial"):
        options["token_limit"] = config["execution"]["budget"]["max_tokens_per_trial"]
    agent = variant["agent"]
    settings = {}
    if agent["plugin"] == "native":
        if agent.get("parameters"):
            raise ValueError("Inspect native agent preserves the task solver; put task parameters in benchmark.parameters or select an inspect solver explicitly.")
    elif agent["plugin"] == "inspect":
        parameters = dict(agent.get("parameters", {}))
        settings["solver_reference"] = parameters.pop("solver")
        settings["solver_args"] = parameters.pop("args", {})
        if parameters:
            raise ValueError(f"Unknown inspect agent parameters: {sorted(parameters)}")
        if settings["solver_reference"] == "react":
            settings = {"native_react": settings["solver_args"]}
    else:
        from .plugins import create
        settings["agent_factory"] = lambda: create("agents", agent)
        settings["initial_state"] = variant.get("initial_state", {})
    model = dict(config["shared"]["model"])
    model["generation"] = {"seed": config["execution"]["seed"], **model.get("generation", {})}
    logs = await inspect_backend.evaluate(task=benchmark["plugin"], task_args=benchmark.get("parameters", {}),
                model=model, log_dir=directory / "logs", options=options,
                tool_specs=config["shared"]["tools"].get("inspect", []),
                metadata={"agentexp_experiment_id": request["experiment_id"], "agentexp_native_run_id": request["native_run_id"],
                          "agentexp_variant_id": variant["id"]}, **settings)
    return inspect_backend.normalize(logs)


def main():
    operation, request_path, output_path = sys.argv[1:]
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    output = Path(output_path)
    try:
        backend = importlib.import_module(f"agentexp.{request['config']['benchmark']['backend']}_backend")
        if operation == "check":
            result = backend.check(request)
        elif operation == "catalog":
            if request["config"]["benchmark"]["backend"] == "inspect":
                source = request["config"]["benchmark"].get("plugin")
                if not source:
                    raise ValueError("Specify an Inspect provider package or task directory, e.g. catalog inspect inspect_evals")
                result = {"benchmarks": backend.catalog(source)}
            else:
                result = {"benchmarks": backend.catalog()}
        elif operation == "run":
            result = asyncio.run(execute(request, output.parent))
        else:
            raise ValueError(f"Unknown worker operation: {operation}")
    except Exception as exc:
        traceback.print_exc()
        result = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "samples": [],
                  "artifacts": [{"path": str(output.parent / "worker.log"), "kind": "worker_log"}]}
    # The result only becomes visible when complete. The parent never interprets
    # an unfinished file as evidence that external execution completed.
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
    return 1 if result.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
