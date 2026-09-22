import os
import socket
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

from agentexp import models
from agentexp.config import ModelConfig
from agentexp.storage import read_json


def test_model_service_restart_and_owned_cleanup(tmp_path, monkeypatch):
    real_popen = subprocess.Popen

    def launch(args, **kwargs):
        return real_popen([sys.executable, str(Path(__file__).with_name("fake_model_server.py")), *args[1:]], **kwargs)

    monkeypatch.setattr(models, "local_server", lambda server_path=None: sys.executable)
    monkeypatch.setattr(models.subprocess, "Popen", launch)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = ModelConfig(type="llama_cpp", model_name="fixture", model_path=str(tmp_path / "unused.gguf"), port=port)
    service = models.ModelService(tmp_path)
    try:
        url, record_path = service.prepare(config, "fixture-hash")
        record = read_json(tmp_path / record_path)
        assert record["load_seconds"] >= 0 and service.healthy()
        first = record["pid"]
        service.prepare(config, "fixture-hash")
        assert not psutil.pid_exists(first)
        assert read_json(tmp_path / record_path)["stopped_at"] is not None
        assert service.prepare(ModelConfig(type="openai_compatible", model_name="external", base_url="http://127.0.0.1:9/v1"), None) == ("http://127.0.0.1:9/v1", None)
        assert service.process is None
    finally:
        service.close()
    assert all(read_json(p)["stopped_at"] is not None for p in (tmp_path / "services").glob("*.json"))


def test_reused_pid_is_not_owned():
    current = psutil.Process()
    assert models.owned_process({"pid": current.pid, "created_at": current.create_time() - 100}) is None
    models.stop_process({"pid": current.pid, "created_at": current.create_time() - 100})
    assert current.is_running()
