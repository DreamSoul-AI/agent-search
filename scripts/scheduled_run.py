"""Configure the OS scheduler to call this script using the project venv."""
import argparse
import sys

from agentexp.scheduling import scheduled_run
from agentexp.storage import BusyError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--max-resumes", type=int, default=3)
    parser.add_argument("--output-root", help="Fixed discovery directory, independent of later manifest edits")
    args = parser.parse_args()
    try:
        path, code = scheduled_run(args.manifest, max_resumes=args.max_resumes, output_root=args.output_root)
        print(path)
        return code
    except BusyError:
        return 3
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
