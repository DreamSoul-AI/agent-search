import json
from types import SimpleNamespace

import pytest

from agentexp.benchmarks.sandbox import _clients, official_agent_limit, start_task
from agentexp.config import ConfigurationError


@pytest.mark.parametrize("framework", ["pier", "harbor"])
@pytest.mark.parametrize("verifier_mode", ["shared", "separate"])
async def test_native_input_and_task_fingerprint(tmp_path, monkeypatch, framework, verifier_mode):
    from agentexp.benchmarks.sandbox import describe_sample
    path = tmp_path / "one"
    path.mkdir()
    (path / "instruction.md").write_text("Public question", encoding="utf-8")
    secret = path / "test.sh"
    secret.write_text("PRIVATE_VERIFIER", encoding="utf-8")
    monkeypatch.setattr("agentexp.benchmarks.sandbox.probe", lambda *args: {
        "path": str(path), "instruction": "Public question", "verifier_mode": verifier_mode, "config": {"agent": {"timeout_sec": 60},
        "verifier": {"timeout_sec": 30}}})
    input, metadata = describe_sample({"metadata": {"task_path" if framework == "pier" else "path": str(path)}},
                                      framework, "evalscope-python", "pier-python")
    assert input == "Public question" and "PRIVATE_VERIFIER" not in repr(metadata)
    assert metadata["sandbox_agent_timeout"] == 60
    assert metadata["sandbox_verifier_mode"] == verifier_mode
    secret.write_text("Changed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="changed"):
        await start_task("python", framework, {})(SimpleNamespace(metadata=metadata), None)


@pytest.mark.parametrize("result, fails", [
    ({"stdout": "partial", "stderr": "", "timed_out": True, "return_code": 124}, True),
    ({"stdout": "", "stderr": "compiler error", "timed_out": False, "return_code": 1}, True),
    ({"stdout": "", "stderr": "", "timed_out": False, "return_code": 124}, True),
    ({"stdout": "ok", "stderr": "", "timed_out": False, "return_code": 0}, False),
])
async def test_bash_reports_only_command_failures_as_tool_errors(monkeypatch, result, fails):
    from agentexp.benchmarks.sandbox import bash
    from inspect_ai.tool import ToolError
    class Client:
        async def call(self, method, **kwargs):
            return result
    monkeypatch.setattr('agentexp.benchmarks.sandbox.store', lambda: {'sandbox_id': 'test-tool'})
    monkeypatch.setitem(_clients, 'test-tool', Client())
    if fails:
        with pytest.raises(ToolError) as error:
            await bash()('test')
        assert json.loads(str(error.value)) == result
    else:
        assert json.loads(await bash()('test')) == result


async def test_bash_preserves_infrastructure_errors_and_cancellation(monkeypatch):
    import asyncio
    from agentexp.benchmarks.sandbox import bash
    class Client:
        async def call(self, method, **kwargs):
            raise error
    monkeypatch.setattr('agentexp.benchmarks.sandbox.store', lambda: {'sandbox_id': 'test-tool'})
    monkeypatch.setitem(_clients, 'test-tool', Client())
    for error in (RuntimeError('Docker unavailable'), asyncio.CancelledError()):
        with pytest.raises(type(error)):
            await bash()('test')


async def test_command_transport_deadline_is_fatal_and_clears_pending(monkeypatch):
    import asyncio
    from agentexp.benchmarks.sandbox import WorkerClient
    class Input:
        def write(self, data):
            pass
        async def drain(self):
            pass
    client = WorkerClient.__new__(WorkerClient)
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
        await official_agent_limit(agent)(SimpleNamespace(metadata={"sandbox_agent_timeout": .02}), None)
    assert exc.value.type == "time"
    assert closed == [True]
