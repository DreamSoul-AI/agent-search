import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentexp.benchmarks.deepswe import _clients, deepswe, deepswe_reward, official_agent_limit, start_task
from agentexp.config import ConfigurationError


@pytest.mark.parametrize("result, fails", [
    ({"stdout": "partial", "stderr": "", "timed_out": True, "return_code": 124}, True),
    ({"stdout": "", "stderr": "compiler error", "timed_out": False, "return_code": 1}, True),
    ({"stdout": "", "stderr": "", "timed_out": False, "return_code": 124}, True),
    ({"stdout": "ok", "stderr": "", "timed_out": False, "return_code": 0}, False),
])
async def test_bash_reports_only_command_failures_as_tool_errors(monkeypatch, result, fails):
    from agentexp.benchmarks.deepswe import bash
    from inspect_ai.tool import ToolError
    class Client:
        async def call(self, method, **kwargs):
            return result
    monkeypatch.setattr('agentexp.benchmarks.deepswe.store', lambda: {'agentexp_pier_id': 'test-tool'})
    monkeypatch.setitem(_clients, 'test-tool', Client())
    if fails:
        with pytest.raises(ToolError) as error:
            await bash()('test')
        assert json.loads(str(error.value)) == result
    else:
        assert json.loads(await bash()('test')) == result


async def test_bash_preserves_infrastructure_errors_and_cancellation(monkeypatch):
    import asyncio
    from agentexp.benchmarks.deepswe import bash
    class Client:
        async def call(self, method, **kwargs):
            raise error
    monkeypatch.setattr('agentexp.benchmarks.deepswe.store', lambda: {'agentexp_pier_id': 'test-tool'})
    monkeypatch.setitem(_clients, 'test-tool', Client())
    for error in (RuntimeError('Docker unavailable'), asyncio.CancelledError()):
        with pytest.raises(type(error)):
            await bash()('test')


async def test_command_transport_deadline_is_fatal_and_clears_pending(monkeypatch):
    import asyncio
    from agentexp.benchmarks.deepswe.client import PierClient
    class Input:
        def write(self, data):
            pass
        async def drain(self):
            pass
    client = PierClient.__new__(PierClient)
    client.process = SimpleNamespace(stdin=Input())
    client.pending, client.sequence = {}, 0
    client.reader = asyncio.get_running_loop().create_future()
    original = asyncio.timeout
    limits = []
    def timeout(seconds):
        limits.append(seconds)
        return original(.01)
    monkeypatch.setattr(asyncio, 'timeout', timeout)
    with pytest.raises(RuntimeError, match='transport timed out'):
        await client._call('exec', command='sleep 10', timeout_seconds=2, max_output_chars=1000)
    assert limits == [17]
    assert not client.pending


@pytest.mark.parametrize("rewards", [{"reward": 0, "pass_fraction": .5}, {"reward": 1}])
async def test_official_binary_reward_is_not_replaced_by_partial_score(rewards):
    class Client:
        async def call(self, method):
            assert method == "verify"
            return {"verifier_result": {"rewards": rewards}, "exception_info": None}
    _clients["test-score"] = Client()
    try:
        state = SimpleNamespace(metadata={"agentexp_pier_id": "test-score"})
        score = await deepswe_reward()(state, None)
        assert score.value == rewards["reward"]
    finally:
        _clients.pop("test-score")


@pytest.mark.parametrize("result", [
    {"exception_info": {"exception_type": "EnvironmentStartError"}},
    {"verifier_result": {"rewards": {"pass_fraction": .7}}},
    {"verifier_result": {"rewards": {"reward": .7}}},
])
async def test_verifier_failures_and_missing_rewards_are_errors(result):
    class Client:
        async def call(self, method):
            return result
    _clients["test-error"] = Client()
    try:
        with pytest.raises(RuntimeError):
            await deepswe_reward()(SimpleNamespace(metadata={"agentexp_pier_id": "test-error"}), None)
    finally:
        _clients.pop("test-error")


async def test_task_freezing_and_agent_input_exclude_verifier(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    path = root / "tasks" / "one"
    path.mkdir(parents=True)
    (path / "task.toml").write_text('[verifier]\nenvironment_mode = "separate"\n', encoding="utf-8")
    (path / "instruction.md").write_text('<!-- canary marker -->\n\nFix the task.\n', encoding="utf-8")
    (path / "tests").mkdir()
    (path / "tests" / "test.sh").write_text("HELD_OUT_SECRET", encoding="utf-8")
    python = tmp_path / "python.exe"
    python.touch()
    revision = "a" * 40
    def run(args, **kwargs):
        return SimpleNamespace(returncode=0, stderr="", stdout=revision if args[0] == "git" else json.dumps({"datacurve-pier": "0.3.1"}))
    monkeypatch.setattr("agentexp.benchmarks.deepswe.subprocess.run", run)
    task = deepswe(params={"path": str(root), "revision": revision, "pier_python_path": str(python)},
                    agent="agentexp.agents.react:create_agent", agent_params={},
                    tools={"factory": "agentexp.tools:empty"}, frozen_data=None, runtime={})
    sample = list(task.dataset)[0]
    assert sample.input == "Fix the task.\n"
    assert "HELD_OUT_SECRET" not in sample.model_dump_json()
    assert task.metadata["agentexp"]["worker_versions"] == {"datacurve-pier": "0.3.1"}
    (path / "tests" / "test.sh").write_text("changed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="changed"):
        await start_task(str(python), {})(SimpleNamespace(metadata=sample.metadata), None)


async def test_official_deadline_stops_agent_without_experiment_cap():
    import asyncio
    from inspect_ai.util import LimitExceededError
    closed = []
    async def agent(state, generate):
        try:
            await asyncio.sleep(10)
        finally:
            closed.append(True)
    with pytest.raises(LimitExceededError) as exc:
        await official_agent_limit(agent)(SimpleNamespace(metadata={"deepswe_agent_timeout": .02}), None)
    assert exc.value.type == "time"
    assert closed == [True]


async def test_official_timeout_can_keep_a_completed_verifier_score():
    class Client:
        async def call(self, method):
            return {"exception_info": {"exception_type": "AgentTimeoutError"},
                    "verifier_result": {"rewards": {"reward": 0}}}
    _clients["test-timeout"] = Client()
    try:
        result = await deepswe_reward()(SimpleNamespace(metadata={"agentexp_pier_id": "test-timeout"}), None)
        assert result.value == 0
    finally:
        _clients.pop("test-timeout")
