"""Async transport to dependency-isolated official sandbox runners."""
from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from uuid import uuid4

import anyio
from inspect_ai.solver import solver
from inspect_ai.tool import ToolError, tool
from inspect_ai.util import store, time_limit

from agentexp.config import ConfigurationError
from agentexp.progress import activity, progress
from agentexp.storage import CleanupError, tree_hash


class WorkerClient:
    worker_path = Path(__file__).parent / "workers/worker.py"
    label = "Sandbox"
    framework = "Sandbox"

    def __init__(self, process, log):
        self.process = process
        self.log = log
        self.pending = {}
        self.sequence = 0
        self.reader = asyncio.create_task(self._read())

    @classmethod
    async def create(cls, python: str, log_path: Path, framework: str):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("wb")
        try:
            process = await asyncio.create_subprocess_exec(
                python, "-X", "utf8", "-u", str(cls.worker_path), framework,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log,
                limit=4 * 1024 * 1024,
            )
        except BaseException:
            log.close()
            raise
        return cls(process, log)

    async def _read(self):
        error = RuntimeError(f"{self.framework} worker stopped; inspect the worker log")
        try:
            while line := await self.process.stdout.readline():
                result = json.loads(line)
                if result["id"] == 0:
                    raise RuntimeError(result["error"])
                future = self.pending.pop(result["id"], None)
                if future is not None and not future.done():
                    if "error" in result:
                        future.set_exception(RuntimeError(result["error"]))
                    else:
                        future.set_result(result["result"])
        except Exception as exc:
            error = exc
        finally:
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(error)
            self.pending.clear()

    async def call(self, method, **params):
        identity = Path(self.log.name).parent.name
        label = {"start": "environment setup", "verify": "official verification", "exec": "bash"}.get(method, method)
        if method == "exec":
            label += f" (timeout={params['timeout_seconds']}s)"
        async with activity(f"{self.label} {identity}: {label}"):
            result = await self._call(method, **params)
        if method == "exec":
            progress(f"{self.label} {identity}: bash exit={result['return_code']}, timed_out={result.get('timed_out', False)}")
        return result

    async def _call(self, method, **params):
        if self.reader.done():
            raise RuntimeError(f"{self.framework} worker is no longer running")
        self.sequence += 1
        request_id = self.sequence
        future = asyncio.get_running_loop().create_future()
        self.pending[request_id] = future
        try:
            self.process.stdin.write((json.dumps({"id": request_id, "method": method, **params}) + "\n").encode())
            await self.process.stdin.drain()
            if method == "exec":
                # The container enforces execution + cleanup. This separate
                # transport deadline catches a stuck Docker CLI/worker as an
                # infrastructure error, never as a recoverable command timeout.
                try:
                    async with asyncio.timeout(params["timeout_seconds"] + 15):
                        return await future
                except TimeoutError as exc:
                    raise RuntimeError(f"{self.framework} command transport timed out; container cleanup is required") from exc
            return await future
        finally:
            self.pending.pop(request_id, None)

    async def close(self):
        try:
            if self.process.returncode is None:
                try:
                    self.process.stdin.write(b'{"id":0,"method":"cancel"}\n')
                    await self.process.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                try:
                    await asyncio.wait_for(self.process.wait(), 90)
                except TimeoutError as exc:
                    self.process.kill()
                    await self.process.wait()
                    raise CleanupError(f"{self.framework} cleanup timed out; inspect the recorded trial for remaining containers") from exc
            await self.reader
        finally:
            self.log.close()

_clients: dict[str, WorkerClient] = {}


def probe(python, framework, *args):
    result = subprocess.run([str(python), "-X", "utf8", str(WorkerClient.worker_path), framework, *args],
                            capture_output=True, text=True, encoding="utf-8", timeout=600 if "--task-info" in args else 60)
    if result.returncode:
        raise ConfigurationError(f"{framework} worker unavailable: {result.stderr[-2000:]}")
    return json.loads(result.stdout)


def describe_sample(sample, framework, evalscope_python, pier_python):
    reference = str(sample["metadata"]["task_path"]) if framework == "pier" else json.dumps(sample["metadata"])
    info = probe(pier_python if framework == "pier" else evalscope_python, framework, "--task-info", reference)
    path = Path(info["path"]).resolve()
    config = info["config"]
    if config.get("steps") or config.get("environment", {}).get("os", "linux") != "linux":
        raise ConfigurationError("Sandbox bridge requires single-task Linux environments")
    if any(b"\r\n" in script.read_bytes() for script in path.rglob("*.sh")):
        raise ConfigurationError("Upstream Linux task scripts contain CRLF line endings")
    identity = sample["metadata"].get("task_id") or (sample["metadata"].get("name") or path.name).rsplit("/", 1)[-1]
    return info["instruction"], {"task_id": identity, "sandbox_path": str(path), "sandbox_sha256": tree_hash(path),
                                 "sandbox_verifier_mode": info.get("verifier_mode", "shared"),
                                 "sandbox_agent_timeout": config["agent"]["timeout_sec"],
                                 "sandbox_verifier_timeout": config["verifier"]["timeout_sec"]}


@tool
def bash():
    async def execute(command: str, timeout_seconds: int = 120, max_output_chars: int = 32000) -> str:
        """Run a shell command in the task's isolated Linux environment.

        Args:
            command: Bash command to inspect/edit files or run tests in the task workspace.
            timeout_seconds: Command runtime limit, 1 to 600 seconds; its process group is stopped on timeout.
            max_output_chars: Characters retained per stream, 1 to 200000; truncation is marked explicitly.
        """
        if not 1 <= timeout_seconds <= 600:
            raise ToolError("timeout_seconds must be between 1 and 600")
        if not 1 <= max_output_chars <= 200000:
            raise ToolError("max_output_chars must be between 1 and 200000")
        result = await _clients[store().get("sandbox_id")].call("exec", command=command,
                    timeout_seconds=timeout_seconds, max_output_chars=max_output_chars)
        content = json.dumps(result, ensure_ascii=False)
        if result["timed_out"] or result["return_code"] != 0:
            raise ToolError(content)
        return content
    return execute


@solver
def start_task(python: str, framework: str, runtime: dict):
    async def setup(state, generate):
        path = Path(state.metadata["sandbox_path"])
        if tree_hash(path) != state.metadata["sandbox_sha256"]:
            raise ConfigurationError("Sandbox task files changed since preparation")
        key = "ab-" + uuid4().hex[:20]
        state.metadata["sandbox_id"] = key
        store().set("sandbox_id", key)
        root = Path(runtime["run_dir"]) / "artifacts" / key
        client = await WorkerClient.create(python, root / "worker.log", framework)
        _clients[key] = client
        ready = await client.call("start", task_path=str(path), trial_name=key, trials_dir=str(root),
                                  model_name=runtime["model"], agent_timeout=runtime["execution"]["timeout_seconds_per_task"])
        if ready["instruction"] != state.input_text:
            raise ConfigurationError("Official task instruction differs from frozen input")
        directory = ready["working_directory"]
        state.metadata["agentexp_environment"] = {
            "working_directory": directory, "grounding_tools": ["bash"],
            "description": f"Execution environment: Linux container.\nWorkspace: {directory}\nShell: bash.\n"
                           "Use the benchmark bash tool to read/edit task files and run commands in this container. "
                           "The host Agent state directory is separate and is not a command workspace.",
        }
        state.metadata["sandbox_artifacts"] = str(root.relative_to(runtime["run_dir"]))
        return state
    return setup


async def verify_result(state):
    state.metadata["sandbox_result"] = await _clients[state.metadata["sandbox_id"]].call("verify")


async def cleanup_task(state):
    client = _clients.pop(state.metadata.pop("sandbox_id", ""), None)
    if client:
        with anyio.CancelScope(shield=True):
            await client.close()


@solver
def official_agent_limit(agent):
    async def solve(state, generate):
        with time_limit(state.metadata.get("sandbox_agent_timeout")):
            return await agent(state, generate)
    return solve


def bind_sandbox(task, framework, evalscope_python, pier_python, runtime):
    python = pier_python if framework == "pier" else evalscope_python
    versions = probe(python, framework, "--describe")
    package, version = ("datacurve-pier", "0.3.1") if framework == "pier" else ("harbor", "0.23.0")
    if versions.get(package) != version:
        raise ConfigurationError(f"Sandbox bridge requires {package}=={version}")
    task.setup = start_task(python, framework, runtime)
    task.cleanup = cleanup_task
    return [bash()], versions
