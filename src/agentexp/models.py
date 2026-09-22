"""Lifecycle of the one owned llama-server; existing endpoints are never stopped."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil

from .config import ConfigurationError, ModelConfig
from .storage import CleanupError, atomic_json, digest, file_hash, read_json


class ModelServiceError(RuntimeError):
    pass


def owned_process(record):
    try:
        process = psutil.Process(record["pid"])
        if abs(process.create_time() - record["created_at"]) < 0.01:
            return process
    except psutil.NoSuchProcess:
        return None
    except (KeyError, psutil.AccessDenied) as exc:
        raise CleanupError("Cannot confirm ownership of an execution process") from exc
    return None  # PID has been reused; never terminate the new process.


def stop_process(record):
    process = owned_process(record)
    if process is None:
        return
    try:
        children = process.children(recursive=True)
        for item in reversed(children):
            try:
                item.terminate()
            except psutil.NoSuchProcess:
                pass
        process.terminate()
        _, alive = psutil.wait_procs([*children, process], timeout=5)
        for item in alive:
            item.kill()
        _, alive = psutil.wait_procs(alive, timeout=5)
        if alive:
            raise CleanupError("Owned execution processes did not exit")
    except psutil.NoSuchProcess:
        return
    except psutil.AccessDenied as exc:
        raise CleanupError("Cannot terminate owned execution process") from exc


def recover_services(run_dir: Path):
    for path in (run_dir / "services").glob("*.json"):
        record = read_json(path)
        if record.get("stopped_at") is None:
            stop_process(record)
            record["stopped_at"] = time.time()
            record["recovered_cleanup"] = True
            atomic_json(path, record)


def local_server(server_path: str | None = None) -> str:
    executable = server_path or os.environ.get("AGENTEXP_LLAMA_SERVER") or os.environ.get("DREAMARK_LLAMA_SERVER_BIN") or shutil.which("llama-server")
    if not executable or not Path(executable).is_file():
        raise ConfigurationError("Set AGENTEXP_LLAMA_SERVER to an installed llama-server executable")
    return str(Path(executable).resolve())


def server_arguments(model: ModelConfig, executable: str) -> list[str]:
    from .llama_options import option_arguments
    options = {"cache-reuse": 0, "parallel": 1, "warmup": False, **model.runtime_options}
    arguments = [executable, "--model", model.model_path, "--alias", model.model_name,
                 "--n-gpu-layers", str(model.n_gpu_layers), "--ctx-size", str(model.context_size),
                 "--port", str(model.port), "--host", "127.0.0.1", *option_arguments(options)]
    if model.mmproj_path:
        arguments.extend(["--mmproj", model.mmproj_path])
    return arguments


class ModelService:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.process: subprocess.Popen | None = None
        self.record = None
        self.record_path: Path | None = None
        self.stream = None
        self.key = None
        self.url = None

    def healthy(self):
        if self.process is None:
            return True
        if self.process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=2) as response:
                return response.status == 200
        except (OSError, urllib.error.URLError):
            return False

    def prepare(self, model: ModelConfig, weight_hash: str | None):
        if model.type != "llama_cpp":
            self.close()
            return model.base_url, None
        executable = local_server(model.server_path)
        arguments = server_arguments(model, executable)
        key = digest({"args": arguments, "weight": weight_hash, "server": file_hash(executable),
                      "mmproj": file_hash(model.mmproj_path) if model.mmproj_path else None})
        # Restart between variants: a portable, reproducible cold-start policy.
        # Reuse is an optional optimization, not required for experiment correctness.
        self.close()
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", model.port))
            except OSError as exc:
                raise ModelServiceError(f"Model port {model.port} is occupied") from exc
        folder = self.run_dir / "services"
        folder.mkdir(exist_ok=True)
        identifier = f"{time.time_ns()}-{key[:8]}"
        self.stream = (folder / f"{identifier}.log").open("w", encoding="utf-8")
        started = time.time()
        try:
            self.process = subprocess.Popen(arguments, stdout=self.stream, stderr=subprocess.STDOUT,
                                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except OSError as exc:
            self.stream.close()
            self.stream = None
            raise ModelServiceError(f"Cannot start llama-server: {exc}") from exc
        self.record = {"pid": self.process.pid, "created_at": psutil.Process(self.process.pid).create_time(),
                       "started_at": started, "stopped_at": None, "configuration_hash": key,
                       "server_sha256": file_hash(executable), "arguments": arguments, "load_seconds": None,
                       "cache_policy": {"process": "fresh per variant", "cache_prompt": model.cache_prompt,
                                        "warmup": model.runtime_options.get("warmup", False)}}
        self.record_path = folder / f"{identifier}.json"
        atomic_json(self.record_path, self.record)
        self.url = f"http://127.0.0.1:{model.port}"
        try:
            deadline = time.monotonic() + 180
            while not self.healthy():
                if self.process.poll() is not None or time.monotonic() >= deadline:
                    raise ModelServiceError(f"llama-server did not become ready; see {identifier}.log")
                time.sleep(0.2)
            with urllib.request.urlopen(f"{self.url}/props", timeout=5) as response:
                import json
                self.record["properties"] = json.load(response)
            with urllib.request.urlopen(f"{self.url}/v1/models", timeout=5) as response:
                identities = json.load(response)
            if model.model_name not in [m.get("id") for m in identities.get("data", [])]:
                raise ModelServiceError("llama-server model identity differs from the requested alias")
            actual_context = self.record["properties"].get("default_generation_settings", {}).get("n_ctx")
            if actual_context != model.context_size // model.runtime_options.get("parallel", 1):
                raise ModelServiceError("llama-server context size could not be verified against the manifest")
            self.record["models"] = identities
            self.record["load_seconds"] = time.time() - started
            atomic_json(self.record_path, self.record)
        except (OSError, urllib.error.URLError) as exc:
            self.close()
            raise ModelServiceError(f"llama-server readiness check failed: {exc}") from exc
        except BaseException:
            self.close()
            raise
        self.key = key
        return self.url + "/v1", str(self.record_path.relative_to(self.run_dir))

    def close(self):
        if self.process is not None:
            stop_process(self.record)
            self.process.wait(timeout=5)
            self.record["stopped_at"] = time.time()
            atomic_json(self.record_path, self.record)
            self.process = None
        if self.stream is not None:
            self.stream.close()
            self.stream = None
