"""DeepSWE transport, retaining the existing public entry point."""
from pathlib import Path

from .._sandbox.client import WorkerClient


class PierClient(WorkerClient):
    worker_path = Path(__file__).with_name("worker.py")
    label = "DeepSWE"
    framework = "Pier"
