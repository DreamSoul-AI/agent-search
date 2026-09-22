"""Dependency-isolated entry point for official Harbor."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    sys.argv.insert(1, "harbor")
    runpy.run_path(str(Path(__file__).parents[1] / "_sandbox/worker.py"), run_name="__main__")
