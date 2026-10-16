import socket
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

from agentexp import models
from agentexp.config import ModelConfig
from agentexp.storage import read_json


@pytest.mark.parametrize("parallel, reported_context", [(1, None), (4, None), (-1, None), (-1, 8192)])
def test_model_service_restart_and_owned_cleanup(tmp_path, monkeypatch, parallel, reported_context):
    real_popen = subprocess.Popen

    def launch(args, **kwargs):
        override = [] if reported_context is None else ["--ctx-size", str(reported_context)]
        return real_popen([sys.executable, str(Path(__file__).with_name("fake_model_server.py")), *args[1:], *override], **kwargs)

    monkeypatch.setattr(models, "local_server", lambda server_path=None: sys.executable)
    monkeypatch.setattr(models.subprocess, "Popen", launch)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = ModelConfig(type="llama_cpp", model_name="fixture", model_path=str(tmp_path / "unused.gguf"), port=port, context_size=4096, runtime_options={"parallel": parallel})
    service = models.ModelService(tmp_path)
    try:
        if reported_context is not None:
            with pytest.raises(models.ModelServiceError, match="context size could not be verified"):
                service.prepare(config, "fixture-hash")
            assert service.process is None
            assert all(read_json(p)["stopped_at"] is not None for p in (tmp_path / "services").glob("*.json"))
            return
        url, record_path = service.prepare(config, "fixture-hash")
        record = read_json(tmp_path / record_path)
        assert record["arguments"][record["arguments"].index("--parallel") + 1] == str(parallel)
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


@pytest.mark.parametrize("parallel", [0, -2, True, 1.5, "-1", None])
def test_invalid_parallel_options_are_rejected(parallel):
    with pytest.raises(ValueError, match="Invalid integer for llama.cpp parallel"):
        ModelConfig(type="llama_cpp", model_name="fixture", model_path="unused.gguf",
                    runtime_options={"parallel": parallel})
