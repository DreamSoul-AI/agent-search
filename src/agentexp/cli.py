from __future__ import annotations

import argparse
import sys

from .config import load_manifest
from .storage import BusyError


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agentexp")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "run", "resume"):
        command = commands.add_parser(name)
        command.add_argument("path")
    report = commands.add_parser("report")
    report.add_argument("paths", nargs="+")
    report.add_argument("--output")
    report.add_argument("--pareto", nargs="+", metavar="METRIC")
    args = parser.parse_args(argv)
    try:
        from .runner import prepare, run_experiment, resume_experiment
        if args.command == "validate":
            plan, _ = prepare(load_manifest(args.path))
            print(f"Validated {len(plan['variants'])} variants and {len(plan['benchmarks'])} benchmarks; run a small pilot to verify adapter behavior.")
            return 0
        if args.command == "report":
            from .reporter import generate_report
            print(generate_report(args.paths, args.output, args.pareto))
            return 0
        path, code = (run_experiment if args.command == "run" else resume_experiment)(args.path)
        print(path)
        return code
    except BusyError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
