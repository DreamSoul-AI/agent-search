"""Standalone official runner worker. Run with its own Python; no Inspect imports.

JSON lines on stdin/stdout carry commands and results. The official runner
owns container lifecycle, collect hooks, and the task's verification protocol.
"""
from __future__ import annotations

import asyncio
import json
import importlib.metadata
import shlex
import sys
from pathlib import Path
from uuid import uuid4

FRAMEWORK = sys.argv[1]
if FRAMEWORK not in {"pier", "harbor"}:
    raise ValueError("Expected pier or harbor")
BaseAgent = importlib.import_module(f"{FRAMEWORK}.agents.base").BaseAgent
TrialConfig = importlib.import_module(f"{FRAMEWORK}.models.trial.config").TrialConfig
Trial = importlib.import_module(f"{FRAMEWORK}.trial.trial").Trial

WIRE = sys.stdout
sys.stdout = sys.stderr
sys.modules["agentexp_sandbox_worker"] = sys.modules[__name__]


class BridgeAgent(BaseAgent):
    ready: asyncio.Future
    finished: asyncio.Event

    @staticmethod
    def name():
        return "agentexp-inspect"

    def version(self):
        return "1"

    async def setup(self, environment):
        # Harbor task images can intentionally be bare Ubuntu/Debian. Install
        # the command tool's runtime during agent setup, before its task clock.
        # Existing Python installations and the Pier environment are unchanged.
        if FRAMEWORK != "harbor":
            return
        result = await environment.exec(command="command -v python3", timeout_sec=30)
        if result.return_code == 0:
            return
        result = await environment.exec(
            command="timeout --kill-after=2s 180s sh -c " + shlex.quote(
                "set -eu; command -v apt-get >/dev/null; "
                "apt-get -o Acquire::Retries=2 -o Acquire::http::Timeout=30 update; "
                "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3; "
                "python3 --version"),
            timeout_sec=190)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "command-runtime-setup.json").write_text(json.dumps({
            "runtime": "python3", "return_code": result.return_code,
            "stdout": result.stdout, "stderr": result.stderr,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        if result.return_code != 0:
            raise RuntimeError("Cannot provision command runtime; see agent/command-runtime-setup.json")

    async def run(self, instruction, environment, context):
        BridgeAgent.ready.set_result((environment, instruction))
        await BridgeAgent.finished.wait()


def send(request_id, **payload):
    WIRE.write(json.dumps({"id": request_id, **payload}, ensure_ascii=False) + "\n")
    WIRE.flush()


async def main():
    first = json.loads(await asyncio.to_thread(sys.stdin.readline))
    if first.pop("method") != "start":
        raise ValueError("First command must be start")
    request_id = first.pop("id")
    BridgeAgent.ready = asyncio.get_running_loop().create_future()
    BridgeAgent.finished = asyncio.Event()
    config = TrialConfig(
        task={"path": first["task_path"]},
        trial_name=first["trial_name"], trials_dir=Path(first["trials_dir"]),
        agent={"import_path": "agentexp_sandbox_worker:BridgeAgent",
               "model_name": first["model_name"], "max_timeout_sec": first["agent_timeout"]},
        environment={"type": "docker", "delete": True},
    )
    trial = await Trial.create(config)
    run = asyncio.create_task(trial.run())
    pending = set()
    verification = None
    try:
        done, _ = await asyncio.wait([run, BridgeAgent.ready], return_when=asyncio.FIRST_COMPLETED)
        if run in done:
            result = run.result()
            raise RuntimeError(f"{FRAMEWORK} setup failed: {result.exception_info}")
        environment, instruction = BridgeAgent.ready.result()
        directory = await environment.exec(command="pwd", timeout_sec=30)
        if directory.return_code != 0:
            raise RuntimeError("Cannot determine task working directory")
        supervisor = f"/tmp/agentexp-command-{uuid4().hex}.py"
        await environment.upload_file(Path(__file__).with_name("command.py"), supervisor)
        check = await environment.exec(command=f"python3 {supervisor} --check", timeout_sec=30)
        if check.return_code != 0 or (check.stdout or "").strip() != "agentexp-command-v1":
            raise RuntimeError("Command supervision requires Python 3 standard library and Linux /proc: "
                               f"{check.stdout} {check.stderr}")
        send(request_id, result={"instruction": instruction, "working_directory": directory.stdout.strip()})

        async def execute(request):
            try:
                payload = {key: request[key] for key in ("command", "timeout_seconds", "max_output_chars")}
                result = await environment.exec(
                    command=f"python3 {supervisor} {shlex.quote(json.dumps(payload))}",
                    timeout_sec=request["timeout_seconds"] + 10)
                if result.return_code != 0:
                    raise RuntimeError(f"Command supervision failed: {result.stdout} {result.stderr}")
                send(request["id"], result=json.loads(result.stdout))
            except Exception as exc:
                send(request["id"], error=f"{type(exc).__name__}: {exc}")

        while True:
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line:
                break
            request = json.loads(line)
            method = request["method"]
            if method == "exec":
                if verification is not None:
                    send(request["id"], error="Agent environment is closed for verification")
                    continue
                task = asyncio.create_task(execute(request))
                pending.add(task)
                task.add_done_callback(pending.discard)
            elif method == "verify":
                if verification is not None:
                    send(request["id"], error="Verification already started")
                    continue
                async def verify(request_id, commands):
                    try:
                        await asyncio.gather(*commands)
                        BridgeAgent.finished.set()
                        result = await run
                        send(request_id, result=result.model_dump(mode="json"))
                    except Exception as exc:
                        send(request_id, error=f"{type(exc).__name__}: {exc}")
                # Keep reading EOF/cancel while the official verifier runs.
                verification = asyncio.create_task(verify(request["id"], tuple(pending)))
            elif method == "cancel":
                break
            else:
                send(request["id"], error=f"Unknown method: {method}")
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if not run.done():
            run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        if verification is not None:
            await asyncio.gather(verification, return_exceptions=True)


if __name__ == "__main__":
    if sys.argv[2:3] == ["--task-info"]:
        Task = importlib.import_module(f"{FRAMEWORK}.models.task.task").Task
        if FRAMEWORK == "harbor":
            from harbor.models.trial.config import TaskConfig
            from harbor.tasks.client import TaskClient
            config = TaskConfig.model_validate(json.loads(sys.argv[3]))
            downloaded = asyncio.run(TaskClient().download_tasks(task_ids=[config.get_task_id()],
                                      overwrite=config.overwrite, output_dir=config.download_dir))
            path = downloaded.results[0].path
        else:
            path = Path(sys.argv[3])
        task = Task(task_dir=path)
        info = {"path": str(path), "instruction": task.instruction, "config": task.config.model_dump(mode="json")}
        if FRAMEWORK == "pier":
            from pier.models.task.verifier_mode import resolve_task_verifier_mode
            info["verifier_mode"] = resolve_task_verifier_mode(task.config).value
        WIRE.write(json.dumps(info))
        WIRE.flush()
        sys.exit(0)
    if sys.argv[2:] == ["--describe"]:
        WIRE.write(json.dumps({d.metadata["Name"].lower(): d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}))
        WIRE.flush()
        sys.exit(0)
    try:
        asyncio.run(main())
    except Exception as exc:
        send(0, error=f"{type(exc).__name__}: {exc}")
        raise
