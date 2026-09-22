"""Terminal-Bench 2.1 tasks and official Harbor verification under Inspect."""
from __future__ import annotations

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
from inspect_ai.tool import ToolError, tool
from inspect_ai.util import store, time_limit

from .. import bind_task, use_frozen_dataset
from ...config import ConfigurationError
from ...storage import tree_hash
from .client import HarborClient

_clients: dict[str, HarborClient] = {}


@tool
def bash():
    async def execute(command: str, timeout_seconds: int = 120, max_output_chars: int = 32000) -> str:
        """Execute Bash in this task's Linux container; files persist between calls.

        Args:
            command: Shell command to inspect or modify the task environment. Each call starts in the task's default working directory.
            timeout_seconds: Command deadline from 1 to 600 seconds. A timed-out process group is terminated with at most 2 seconds of grace before forced termination.
            max_output_chars: Characters retained per output stream, from 1 to 200000. Excess output is marked truncated.
        """
        if not 1 <= timeout_seconds <= 600 or not 1 <= max_output_chars <= 200000:
            raise ToolError("timeout_seconds must be 1..600 and max_output_chars must be 1..200000")
        client = _clients[store().get("agentexp_harbor_id")]
        result = await client.call("exec", command=command, timeout_seconds=timeout_seconds,
                                   max_output_chars=max_output_chars)
        content = json.dumps(result, ensure_ascii=False)
        if result["timed_out"] or result["return_code"] != 0:
            raise ToolError(content)
        return content
    return execute


@scorer(metrics=[mean()])
def terminal_bench_reward():
    async def score(state, target):
        result = await _clients[state.metadata["agentexp_harbor_id"]].call("verify")
        state.metadata["terminal_bench_result"] = result
        exception = result.get("exception_info")
        if exception and exception.get("exception_type") != "AgentTimeoutError":
            raise RuntimeError(f"Terminal-Bench infrastructure/verification failure: {exception}")
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        value = rewards.get("reward")
        if type(value) not in {int, float} or value not in (0, 1):
            raise RuntimeError(f"Missing or non-binary official reward: {rewards}")
        return Score(value=value, explanation="Official Terminal-Bench 2.1 Harbor verification",
                     metadata={"rewards": rewards})
    return score


@solver
def start_task(harbor_python: str, runtime: dict):
    async def setup(state, generate):
        path = Path(state.metadata["terminal_bench_task_path"])
        if tree_hash(path) != state.metadata["terminal_bench_sha256"]:
            raise ConfigurationError("Terminal-Bench task files changed since preparation")
        key = "ab-tb-" + uuid4().hex[:16]
        state.metadata["agentexp_harbor_id"] = key
        store().set("agentexp_harbor_id", key)
        root = Path(runtime["run_dir"]) / "artifacts" / key
        client = await HarborClient.create(harbor_python, root / "harbor-worker.log")
        _clients[key] = client
        ready = await client.call("start", task_path=str(path), trial_name=key, trials_dir=str(root),
                                  model_name=runtime["model"],
                                  agent_timeout=runtime["execution"]["timeout_seconds_per_task"])
        if ready["instruction"] != state.input_text:
            raise ConfigurationError("Harbor instruction differs from frozen task input")
        directory = ready["working_directory"]
        state.metadata["agentexp_environment"] = {
            "working_directory": directory, "grounding_tools": ["bash"],
            "description": f"Execution environment: Linux container.\nWorkspace: {directory}\nShell: bash.\n"
                           "Use the benchmark bash tool to operate on task files. The host Agent state directory is separate. "
                           "The official verifier checks the task environment after submission.",
            "submission_instructions": "Complete the requested changes in the task container before finish_task. "
                                       "No Git commit is required unless the task instruction asks for one.",
        }
        state.metadata["terminal_bench_artifacts"] = str(root.relative_to(runtime["run_dir"]))
        return state
    return setup


async def cleanup_task(state):
    client = _clients.pop(state.metadata.pop("agentexp_harbor_id", ""), None)
    if client:
        with anyio.CancelScope(shield=True):
            await client.close()


@solver
def official_agent_limit(agent):
    async def solve(state, generate):
        with time_limit(state.metadata["terminal_bench_agent_timeout"]):
            return await agent(state, generate)
    return solve


@task
def terminal_bench(params, agent, agent_params, tools, frozen_data, runtime):
    if set(params) - {"path", "revision", "task_ids", "harbor_python_path"}:
        raise ConfigurationError("Terminal-Bench accepts path, revision, task_ids, harbor_python_path")
    root = Path(params["path"]).resolve()
    revision = params.get("revision", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ConfigurationError("Terminal-Bench requires a pinned 40-character Git revision")
    actual = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if actual != revision:
        raise ConfigurationError("Terminal-Bench checkout does not match the configured revision")
    python = Path(params["harbor_python_path"])
    if not python.is_file():
        raise ConfigurationError("Missing isolated Harbor Python; install requirements-terminal-bench.txt")
    probe = subprocess.run([str(python), "-X", "utf8", str(Path(__file__).with_name("worker.py")), "--describe"],
                           capture_output=True, text=True, encoding="utf-8", timeout=60)
    if probe.returncode:
        raise ConfigurationError(f"Harbor worker dependencies unavailable: {probe.stderr[-2000:]}")
    versions = json.loads(probe.stdout)
    if versions.get("harbor") != "0.23.0":
        raise ConfigurationError("Terminal-Bench adapter requires harbor==0.23.0")
    selected = params.get("task_ids")
    if selected is None:
        selected = sorted(p.name for p in (root / "tasks").iterdir() if (p / "task.toml").is_file())
    if not isinstance(selected, list) or not selected or any(not isinstance(n, str) for n in selected) or len(selected) != len(set(selected)):
        raise ConfigurationError("task_ids must be a nonempty list of unique task names")
    samples = []
    for name in selected:
        path = (root / "tasks" / name).resolve()
        if path.parent != root / "tasks" or not (path / "task.toml").is_file():
            raise ConfigurationError(f"Unknown Terminal-Bench task: {name}")
        config = tomllib.loads((path / "task.toml").read_text(encoding="utf-8"))
        if config.get("steps") or config.get("environment", {}).get("os", "linux") != "linux":
            raise ConfigurationError("Terminal-Bench 2.1 adapter supports single-task Linux environments")
        if any(b"\r\n" in script.read_bytes() for script in path.rglob("*.sh")):
            raise ConfigurationError("Terminal-Bench scripts have CRLF; clone with git -c core.autocrlf=false")
        lines = (path / "instruction.md").read_text(encoding="utf-8").split("\n")
        while lines and re.match(r"^(<!--.*canary.*-->|#.*canary.*)$", lines[0].strip(), re.I):
            lines.pop(0)
        while lines and not lines[0].strip():
            lines.pop(0)
        samples.append(Sample(id=name, input="\n".join(lines), metadata={
            "terminal_bench_task_path": str(path), "terminal_bench_sha256": tree_hash(path),
            "terminal_bench_agent_timeout": config.get("agent", {}).get("timeout_sec"),
            "terminal_bench_verifier_timeout": config.get("verifier", {}).get("timeout_sec", 600),
            "terminal_bench_category": config.get("metadata", {}).get("category"),
            "terminal_bench_difficulty": config.get("metadata", {}).get("difficulty"),
        }))
    base = Task(dataset=MemoryDataset(samples), scorer=terminal_bench_reward(),
                setup=start_task(str(python), runtime), cleanup=cleanup_task, version=revision,
                metadata={"terminal_bench_version": "2.1", "terminal_bench_revision": revision,
                          "harbor_version": "0.23.0", "verification": "official-harbor"})
    use_frozen_dataset(base, frozen_data)
    bound = bind_task(base, agent=agent, agent_params=agent_params, tools=tools, frozen_data=frozen_data,
                     runtime=runtime, required_tools=[bash()], success_values=(1,), failure_values=(0,),
                     metric_semantics={"mean": {"unit": "ratio", "direction": "maximize"}})
    bound.metadata["agentexp"]["worker_versions"] = versions
    if runtime:
        bound.solver = official_agent_limit(bound.solver)
    return bound
