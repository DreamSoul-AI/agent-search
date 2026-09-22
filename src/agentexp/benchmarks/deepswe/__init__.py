"""DeepSWE v1.1 via official Pier, with Inspect-owned Agent execution."""
from __future__ import annotations

import asyncio
import json
import re
import subprocess
import tomllib
from pathlib import Path
from uuid import uuid4

import anyio
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, mean, scorer
from inspect_ai.solver import solver
from inspect_ai.util import store, time_limit
from inspect_ai.tool import ToolError, tool

from .. import bind_task, use_frozen_dataset
from ...config import ConfigurationError
from ...storage import tree_hash
from .client import PierClient

_clients: dict[str, PierClient] = {}


@tool
def bash():
    async def execute(command: str, timeout_seconds: int = 120, max_output_chars: int = 32000) -> str:
        """Run a shell command in the task's isolated Linux code environment.

        Args:
            command: Bash command; use this to inspect/edit files and run tests. The default directory is the task repository.
            timeout_seconds: Maximum command runtime, from 1 to 600 seconds. On timeout its process group is stopped, with up to 2 extra seconds before forced termination; partial output is returned as a tool error.
            max_output_chars: Maximum characters retained per output stream, from 1 to 200000. Longer output is explicitly marked truncated.
        """
        if not 1 <= timeout_seconds <= 600:
            raise ToolError("timeout_seconds must be between 1 and 600")
        if not 1 <= max_output_chars <= 200000:
            raise ToolError("max_output_chars must be between 1 and 200000")
        key = store().get("agentexp_pier_id")
        result = await _clients[key].call("exec", command=command, timeout_seconds=timeout_seconds,
                                         max_output_chars=max_output_chars)
        content = json.dumps(result, ensure_ascii=False)
        if result["timed_out"] or result["return_code"] != 0:
            raise ToolError(content)
        return content
    return execute


@scorer(metrics=[mean()])
def deepswe_reward():
    async def score(state, target):
        client = _clients[state.metadata["agentexp_pier_id"]]
        result = await client.call("verify")
        state.metadata["deepswe_result"] = result
        exception = result.get("exception_info")
        # Pier may reach its native deadline just before Inspect's matching
        # Agent scope exits. Its completed official verification is still valid.
        if exception and exception.get("exception_type") != "AgentTimeoutError":
            raise RuntimeError(f"DeepSWE infrastructure/verification failure: {result['exception_info']}")
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        value = rewards.get("reward")
        if type(value) not in {int, float} or value not in (0, 1):
            raise RuntimeError(f"Missing or non-binary official reward: {rewards}")
        return Score(value=value, explanation="Official DeepSWE isolated verification", metadata={"rewards": rewards})
    return score


@solver
def start_task(pier_python: str, runtime: dict):
    async def setup(state, generate):
        task_path = Path(state.metadata["deepswe_task_path"])
        if tree_hash(task_path) != state.metadata["deepswe_sha256"]:
            raise ConfigurationError("DeepSWE task files changed since experiment preparation")
        key = "ab-" + uuid4().hex[:20]
        state.metadata["agentexp_pier_id"] = key
        store().set("agentexp_pier_id", key)
        root = Path(runtime["run_dir"]) / "artifacts" / key
        client = await PierClient.create(pier_python, root / "pier-worker.log")
        _clients[key] = client
        ready = await client.call("start", task_path=str(task_path), trial_name=key,
                                  trials_dir=str(root), model_name=runtime["model"],
                                  agent_timeout=runtime["execution"]["timeout_seconds_per_task"])
        if ready["instruction"] != state.input_text:
            raise ConfigurationError("Official Pier instruction differs from frozen task input")
        directory = ready["working_directory"]
        state.metadata["agentexp_environment"] = {
            "working_directory": directory, "grounding_tools": ["bash"],
            "description": f"Execution environment: Linux container.\nWorkspace: {directory}\nShell: bash.\n"
                           "Use the benchmark bash tool to read/edit task files and run commands; commands execute in this container. "
                           "The host Agent state directory is separate and is not a command workspace.",
        }
        state.metadata["deepswe_artifacts"] = str(root.relative_to(runtime["run_dir"]))
        return state
    return setup


async def cleanup_task(state):
    client = _clients.pop(state.metadata.pop("agentexp_pier_id", ""), None)
    if client:
        with anyio.CancelScope(shield=True):
            await client.close()


@solver
def official_agent_limit(agent):
    async def solve(state, generate):
        # Per-task deadlines belong to the benchmark. Keep them when the
        # experiment supplies no additional cap; do not include verifier time.
        with time_limit(state.metadata.get("deepswe_agent_timeout")):
            return await agent(state, generate)
    return solve


def _instruction(path: Path) -> str:
    # Match Pier's leading provenance-comment removal, retaining the task text.
    lines = path.read_text(encoding="utf-8").split("\n")
    while lines and re.match(r"^(<!--.*canary.*-->|#.*canary.*)$", lines[0].strip(), re.I):
        lines.pop(0)
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines)


@task
def deepswe(params, agent, agent_params, tools, frozen_data, runtime):
    if set(params) - {"path", "revision", "task_ids", "pier_python_path"}:
        raise ConfigurationError("DeepSWE accepts path, revision, task_ids, pier_python_path")
    root = Path(params["path"]).resolve()
    revision = params.get("revision", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ConfigurationError("DeepSWE requires a pinned 40-character Git revision")
    actual = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if actual != revision:
        raise ConfigurationError("DeepSWE checkout does not match the configured revision")
    python = Path(params["pier_python_path"])
    if not python.is_file():
        raise ConfigurationError("Missing isolated Pier Python; install the deepswe worker requirements")
    probe = subprocess.run([str(python), "-X", "utf8", str(Path(__file__).with_name("worker.py")), "--describe"],
                           capture_output=True, text=True, encoding="utf-8", timeout=60)
    if probe.returncode:
        raise ConfigurationError(f"Pier worker dependencies are unavailable: {probe.stderr[-2000:]}")
    worker_versions = json.loads(probe.stdout)
    if worker_versions.get("datacurve-pier") != "0.3.1":
        raise ConfigurationError("DeepSWE adapter requires datacurve-pier==0.3.1")
    samples = []
    selected = params.get("task_ids") or sorted(p.name for p in (root / "tasks").iterdir() if p.is_dir())
    if len(selected) != len(set(selected)):
        raise ConfigurationError("Duplicate DeepSWE task IDs")
    for name in selected:
        path = (root / "tasks" / name).resolve()
        if path.parent != root / "tasks" or not (path / "task.toml").is_file():
            raise ConfigurationError(f"Unknown DeepSWE task: {name}")
        config = tomllib.loads((path / "task.toml").read_text(encoding="utf-8"))
        if config.get("steps") or config.get("verifier", {}).get("environment_mode") != "separate":
            raise ConfigurationError("DeepSWE adapter requires v1.1 single-task, separate verification")
        if any(b"\r\n" in script.read_bytes() for script in path.rglob("*.sh")):
            raise ConfigurationError("DeepSWE Linux scripts have CRLF line endings; clone with git -c core.autocrlf=false")
        samples.append(Sample(id=name, input=_instruction(path / "instruction.md"),
                              metadata={"deepswe_task_path": str(path), "deepswe_sha256": tree_hash(path),
                                        "deepswe_agent_timeout": config.get("agent", {}).get("timeout_sec"),
                                        "deepswe_verifier_timeout": config.get("verifier", {}).get("timeout_sec")}))
    base = Task(dataset=MemoryDataset(samples), scorer=deepswe_reward(),
                setup=start_task(str(python), runtime), cleanup=cleanup_task, version=revision,
                metadata={"deepswe_revision": revision, "pier_version": "0.3.1", "verification": "official-separate"})
    # Re-check frozen files before setup. No verifier data is passed to the Agent.
    use_frozen_dataset(base, frozen_data)
    bound = bind_task(base, agent=agent, agent_params=agent_params, tools=tools,
                     frozen_data=frozen_data, runtime=runtime, required_tools=[bash()],
                     success_values=(1,), failure_values=(0,),
                     metric_semantics={"mean": {"unit": "ratio", "direction": "maximize"}})
    bound.metadata["agentexp"]["worker_versions"] = worker_versions
    if runtime:
        bound.solver = official_agent_limit(bound.solver)
    return bound
