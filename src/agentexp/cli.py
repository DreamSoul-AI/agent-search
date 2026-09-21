import argparse
import json
import sys

from .api import Framework
from .plugins import discover
from .scheduling import serve


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agentexp")
    parser.add_argument("--root", default=".agentexp", help="experiment ledger and artifact directory")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list")
    listing.add_argument("kind", choices=["agents", "benchmarks", "metrics"])
    catalog = commands.add_parser("catalog", help="list benchmarks registered by an installed native backend")
    catalog.add_argument("backend", choices=["inspect", "evalscope"])
    catalog.add_argument("source", nargs="?", help="Inspect provider package or task directory")
    catalog.add_argument("--python", help="Python executable of the isolated backend environment")
    for name in ("validate", "run", "plan"):
        command = commands.add_parser(name)
        command.add_argument("config")
    for name in ("status", "cancel", "resume", "report"):
        command = commands.add_parser(name)
        command.add_argument("experiment_id")
        if name == "report":
            command.add_argument("--metric", action="append", help="recompute named metrics using existing evidence")
    compare = commands.add_parser("compare")
    compare.add_argument("experiment_a")
    compare.add_argument("experiment_b")
    respond = commands.add_parser("respond")
    respond.add_argument("human_id")
    respond.add_argument("response")
    schedule = commands.add_parser("schedule").add_subparsers(dest="action", required=True)
    schedule.add_parser("create").add_argument("config")
    for name in ("status", "pause", "resume"):
        schedule.add_parser(name).add_argument("schedule_id")
    daemon = schedule.add_parser("serve", help="run the persistent scheduler; install as an OS service for unattended use")
    daemon.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            print(json.dumps(sorted(discover(args.kind)), ensure_ascii=False, indent=2))
            return 0
        if args.command == "catalog":
            from .native import probe
            result = probe({"benchmark": {"backend": args.backend, "python": args.python, "plugin": args.source}}, "catalog")
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        framework = Framework(args.root)
        if args.command in {"run", "plan", "validate"}:
            result = getattr(framework, args.command)(args.config)
        elif args.command == "compare":
            result = framework.compare(args.experiment_a, args.experiment_b)
        elif args.command == "respond":
            result = framework.respond(args.human_id, args.response)
        elif args.command == "schedule":
            if args.action == "serve":
                result = serve(framework.store, once=args.once)
            elif args.action == "create":
                result = framework.schedule_create(args.config)
            else:
                result = getattr(framework, f"schedule_{args.action}")(args.schedule_id)
        elif args.command == "report":
            result = framework.report(args.experiment_id, [{"plugin": m} for m in args.metric] if args.metric else None)
        else:
            result = getattr(framework, args.command)(args.experiment_id)
        displayed = result
        if args.command in {"run", "resume", "plan"}:
            reports = framework.store.list("report", result["id"])
            displayed = {"experiment_id": result["id"], "status": result["status"], "report": reports[-1]["paths"] if reports else None}
        elif args.command == "validate":
            displayed = {k: v for k, v in result.items() if k != "tasks"} | {"task_count": result.get("task_count", len(result["tasks"]))}
        elif args.command == "report":
            displayed = {k: result[k] for k in ("id", "experiment_id", "experiment_status", "counts", "paths")}
        print(json.dumps(displayed, ensure_ascii=False, indent=2, default=str))
        return 2 if args.command == "validate" and result["errors"] else 0
    except (ValueError, KeyError, ImportError, OSError) as exc:
        print(f"agentexp: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
