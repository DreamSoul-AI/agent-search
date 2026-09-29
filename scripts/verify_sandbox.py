"""Check official scoring, command deadlines, or cancellation without a model."""
from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import time
from pathlib import Path
from uuid import uuid4

from agentexp.benchmarks.evalscope import call
from agentexp.benchmarks.sandbox import WorkerClient, describe_sample
from agentexp.config import load_manifest
from agentexp.storage import atomic_json


async def verify(args):
    manifest = load_manifest(args.experiment)
    benchmark = next((b for b in manifest.benchmarks if b.name == args.benchmark), None)
    if benchmark is None or benchmark.factory != "agentexp.benchmarks.evalscope:upstream_task":
        raise ValueError("Select an EvalScope sandbox benchmark")
    params = benchmark.params
    request = {"source": params["source"], "params": params["task_params"]}
    description = call(params["python_path"], "describe", **request)
    framework = description["sandbox"]
    if not framework:
        raise ValueError("Benchmark does not use a sandbox")
    samples = call(params["python_path"], "prepare", **request, versions=description["versions"])
    sample = next((s for s in samples if (s["metadata"].get("task_id") or s["metadata"].get("name", "").rsplit("/", 1)[-1]) == args.task), None)
    if sample is None:
        raise ValueError("Unknown upstream task ID")
    # Resolve/download only the selected native task, not every catalog entry.
    _, metadata = describe_sample(sample, framework, params["python_path"], params["pier_python_path"])
    task_path = Path(metadata["sandbox_path"])
    name = "ab-check-" + uuid4().hex[:12]
    root = Path(manifest.output.root) / name
    root.mkdir(parents=True)
    python = benchmark.params["pier_python_path" if framework == "pier" else "python_path"]
    client = await WorkerClient.create(python, root / "worker.log", framework)
    operation = None
    result = {}
    try:
        await client.call("start", task_path=str(task_path), trial_name=name,
                          trials_dir=str(root), model_name="environment-check", agent_timeout=None)
        if args.mode == "cancel":
            # A marker proves the command started before requesting cancellation.
            operation = asyncio.create_task(client.call("exec", command="touch /tmp/agentexp-cancel-started; sleep 60",
                                                        timeout_seconds=90, max_output_chars=1000))
            async with asyncio.timeout(15):
                while True:
                    marker = await client.call("exec", command="test -f /tmp/agentexp-cancel-started",
                                               timeout_seconds=5, max_output_chars=1000)
                    if marker["return_code"] == 0:
                        break
                    await asyncio.sleep(.1)
            result = {"mode": "cancel", "command_started": True}
        elif args.mode == "timeout":
            # Both pipeline children ignore TERM, so the supervisor must KILL
            # them. A late marker detects work surviving a returned timeout.
            command = "trap '' TERM; echo $$ > /tmp/agentexp-timeout-parent; echo partial; (trap '' TERM; echo $BASHPID > /tmp/agentexp-timeout-child; sleep 8; touch /tmp/agentexp-timeout-leaked) | cat"
            started = time.monotonic()
            timed = await client.call("exec", command=command, timeout_seconds=2, max_output_chars=1000)
            elapsed = time.monotonic() - started
            assert timed["timed_out"] and timed["return_code"] == 124, timed
            assert "partial" in timed["stdout"], timed
            assert elapsed < 10, elapsed
            followup = await client.call("exec", command="sleep 5; test ! -f /tmp/agentexp-timeout-leaked && echo recovered", timeout_seconds=10, max_output_chars=1000)
            assert followup["return_code"] == 0 and "recovered" in followup["stdout"], followup
            probe = "python3 -c " + shlex.quote(
                "from pathlib import Path; import json; "
                "pids=[Path('/tmp/agentexp-timeout-'+k).read_text().strip() for k in ('parent','child')]; "
                "print(json.dumps({pid: Path('/proc/'+pid+'/stat').read_text().rsplit(')',1)[1].split()[0] "
                "if Path('/proc/'+pid+'/stat').exists() else 'absent' for pid in pids}))")
            processes = await client.call("exec", command=probe, timeout_seconds=5, max_output_chars=1000)
            states = json.loads(processes["stdout"])
            assert all(state in ("absent", "Z", "X") for state in states.values()), states
            nonzero = await client.call("exec", command="echo diagnostic >&2; exit 7", timeout_seconds=5, max_output_chars=1000)
            assert nonzero["return_code"] == 7 and not nonzero["timed_out"] and "diagnostic" in nonzero["stderr"], nonzero
            truncated = await client.call("exec", command="python3 -c 'import sys; print(\"字\"*10000); print(\"x\"*10000, file=sys.stderr)'",
                                          timeout_seconds=5, max_output_chars=10)
            assert truncated['truncated'] and truncated['stdout'] == '字' * 10 and truncated['stderr'] == 'x' * 10, truncated
            exit124 = await client.call("exec", command="exit 124", timeout_seconds=5, max_output_chars=10)
            assert exit124['return_code'] == 124 and not exit124['timed_out'], exit124
            background = await client.call("exec", command="sleep 30 </dev/null >/dev/null 2>&1 & echo $! > /tmp/agentexp-background-pid",
                                           timeout_seconds=5, max_output_chars=1000)
            assert background['return_code'] == 0 and not background['timed_out'], background
            background_check = await client.call("exec", command='pid=$(cat /tmp/agentexp-background-pid); kill -0 "$pid" && kill "$pid"',
                                                 timeout_seconds=5, max_output_chars=1000)
            assert background_check['return_code'] == 0, background_check
            result = {"mode": "timeout", "elapsed_seconds": elapsed, "timeout": timed,
                      "followup": followup, "process_states": states, "nonzero": nonzero,
                      "truncated": truncated, "exit124": exit124, "background_preserved": True}
        else:
            result = await client.call("verify")
            atomic_json(root / "check.json", result)
            if result.get("exception_info"):
                raise RuntimeError(f"Official verification failed: {result['exception_info']}")
            reward = (result.get("verifier_result") or {}).get("rewards", {}).get("reward")
            if reward != args.expected_reward:
                raise RuntimeError(f"Expected reward {args.expected_reward}, got {reward}")
    finally:
        try:
            await client.close()
        finally:
            if operation:
                await asyncio.gather(operation, return_exceptions=True)
    if client.process.returncode != 0:
        raise RuntimeError(f"Worker exit: {client.process.returncode}")
    atomic_json(root / "check.json", {**result, "worker_exit": client.process.returncode})
    print(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="Matrix experiment; no model requests are made")
    parser.add_argument("--task", required=True, help="Official task directory name")
    parser.add_argument("--benchmark", default="deep_swe")
    parser.add_argument("--mode", choices=("verify", "cancel", "timeout"), default="verify")
    parser.add_argument("--expected-reward", type=int, choices=(0, 1), default=0)
    asyncio.run(verify(parser.parse_args()))


if __name__ == "__main__":
    main()
