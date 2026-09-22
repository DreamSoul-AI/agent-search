"""Dependency-isolated entry point for the pinned official DeepSWE runner."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    sys.argv.insert(1, "pier")
    runpy.run_path(str(Path(__file__).parents[1] / "_sandbox/worker.py"), run_name="__main__")
