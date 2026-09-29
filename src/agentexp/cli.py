from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agentexp.config import ConfigurationError, load_manifest, manifest_from_mapping
from agentexp.storage import BusyError


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agentexp")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "run", "resume"):
        command = commands.add_parser(name)
        command.add_argument("path", nargs="?" if name != "resume" else None)
        if name != "resume":
            command.add_argument("--agents", nargs="+")
            command.add_argument("--models", nargs="+")
            command.add_argument("--benchmarks", nargs="+")
            command.add_argument("--limit", type=int)
            command.add_argument("--repetitions", type=int)
            command.add_argument("--output-root")
        if name in ("run", "resume"):
            command.add_argument("--quiet", action="store_true", help="Hide terminal progress (logs are still recorded)")
    report = commands.add_parser("report")
    report.add_argument("paths", nargs="+")
    report.add_argument("--output")
    report.add_argument("--pareto", nargs="+", metavar="METRIC")
    models = commands.add_parser("models", help="List only LLM/VLM variants in a DreamArk catalog")
    models.add_argument("path")
    benchmarks = commands.add_parser("benchmarks", help="Discover installed upstream tasks without loading datasets")
    benchmarks.add_argument("--query", default="")
    args = parser.parse_args(argv)
    try:
        if args.command == "benchmarks":
            import yaml
            from agentexp.config import default_registry_directory, resolve_params
            from agentexp.benchmarks import benchmark_sources
            path = default_registry_directory() / "benchmarks.yaml"
            registry = resolve_params(yaml.safe_load(path.read_text(encoding="utf-8")), path.parent)
            entries = {}
            for source, version, catalog in benchmark_sources(registry):
                for name in catalog:
                    entries.setdefault(name, {"source": source, "version": version})
            for name, entry in sorted(entries.items()):
                if args.query.casefold() in name.casefold():
                    print(f"{name}\t{entry['source']}\t{entry['version']}\tnot_checked")
            return 0
        if args.command == "models":
            from agentexp.models.catalog import catalog_models
            for name, item in catalog_models(args.path).items():
                print(f"{name}\t{item['kind']}\t{item['variant']['runtime_type']}")
            return 0
        from agentexp.runner import prepare, run_experiment, resume_experiment, run_request
        request = None
        if args.command in {"run", "validate"}:
            names = (args.agents, args.models, args.benchmarks)
            if args.path and (any(names) or args.limit is not None or args.repetitions is not None or args.output_root):
                raise ConfigurationError("Choose a manifest path or name-based arguments; do not mix them")
            if not args.path:
                if not all(names):
                    raise ConfigurationError("Provide a manifest path or --agents, --models and --benchmarks")
                request = {"name": "agent-evaluation", "matrix": dict(zip(("agents", "models", "benchmarks"), names)),
                           "output": {"root": args.output_root or str(Path(__file__).resolve().parents[2] / "eval_results")}}
                if args.limit is not None:
                    request["benchmark_overrides"] = {b: {"limit": args.limit} for b in args.benchmarks}
                if args.repetitions is not None:
                    request["execution"] = {"repetitions": args.repetitions}
        if args.command == "validate":
            plan, _ = prepare(manifest_from_mapping(request, Path.cwd()) if request else load_manifest(args.path))
            print(f"Validated {len(plan['variants'])} variants and {len(plan['benchmarks'])} benchmarks; run a small pilot to verify adapter behavior.")
            return 0
        if args.command == "report":
            from agentexp.reporter import generate_report
            print(generate_report(args.paths, args.output, args.pareto))
            return 0
        from agentexp.progress import progress_output
        with progress_output(not args.quiet):
            path, code = run_request(request) if request else (run_experiment if args.command == "run" else resume_experiment)(args.path)
        print(path)
        print(f"Frozen questions: {path / 'datasets'}")
        return code
    except BusyError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
