"""Terminal-Bench transport using official Harbor in an isolated environment."""
from pathlib import Path

from .._sandbox.client import WorkerClient


class HarborClient(WorkerClient):
    worker_path = Path(__file__).with_name("worker.py")
    label = "Terminal-Bench"
    framework = "Harbor"
