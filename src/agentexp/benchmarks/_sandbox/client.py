"""Async transport to dependency-isolated official sandbox runners."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ...storage import CleanupError
from ...progress import activity, progress


class WorkerClient:
    worker_path: Path
    label: str
    framework: str
    def __init__(self, process, log):
        self.process = process
        self.log = log
        self.pending = {}
        self.sequence = 0
        self.reader = asyncio.create_task(self._read())

    @classmethod
    async def create(cls, python: str, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("wb")
        try:
            process = await asyncio.create_subprocess_exec(
                python, "-X", "utf8", "-u", str(cls.worker_path),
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
