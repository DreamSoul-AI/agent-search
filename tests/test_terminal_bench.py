import json
from types import SimpleNamespace

import pytest

from agentexp.benchmarks.terminal_bench import _clients, terminal_bench, terminal_bench_reward, official_agent_limit, start_task
from agentexp.config import ConfigurationError


@pytest.mark.parametrize('result, expected', [
    ({'verifier_result': {'rewards': {'reward': 0}}}, 0),
    ({'verifier_result': {'rewards': {'reward': 1}}}, 1),
    ({'verifier_result': {'rewards': {'reward': 0}}, 'exception_info': {'exception_type': 'AgentTimeoutError'}}, 0),
    ({'verifier_result': {'rewards': {'reward': 0}}, 'exception_info': {'exception_type': 'EnvironmentError'}}, None),
    ({'verifier_result': {'rewards': {'reward': .5}}}, None),
    ({'verifier_result': {'rewards': {}}}, None),
])
async def test_official_reward_or_infrastructure_error(monkeypatch, result, expected):
    class Client:
        async def call(self, method):
            assert method == 'verify'
            return result
    monkeypatch.setitem(_clients, 'test', Client())
    state = SimpleNamespace(metadata={'agentexp_harbor_id': 'test'})
    if expected is None:
        with pytest.raises(RuntimeError):
            await terminal_bench_reward()(state, None)
    else:
        assert (await terminal_bench_reward()(state, None)).value == expected


async def test_all_tasks_selection_freezing_and_limits(tmp_path, monkeypatch):
    root = tmp_path / 'dataset'
    for name in ('one', 'two'):
        path = root / 'tasks' / name
        path.mkdir(parents=True)
        (path / 'task.toml').write_text('[agent]\ntimeout_sec = 900\n[verifier]\ntimeout_sec = 60\n', encoding='utf-8')
        (path / 'instruction.md').write_text('<!-- canary marker -->\n\nTask instruction\n', encoding='utf-8')
        (path / 'tests').mkdir()
        (path / 'tests/test.sh').write_text('HELD_OUT_SECRET', encoding='utf-8')
    python = tmp_path / 'python.exe'
    python.touch()
    revision = 'b' * 40
    monkeypatch.setattr('agentexp.benchmarks.terminal_bench.subprocess.run', lambda args, **kwargs:
                        SimpleNamespace(returncode=0, stderr='', stdout=revision if args[0] == 'git' else json.dumps({'harbor': '0.23.0'})))
    params = {'path': str(root), 'revision': revision, 'harbor_python_path': str(python)}
    kwargs = dict(agent='agentexp.agents.react:create_agent', agent_params={}, tools={'factory': 'agentexp.tools:empty'}, frozen_data=None, runtime={})
    task = terminal_bench(params=params, **kwargs)
    assert [s.id for s in task.dataset] == ['one', 'two']
    sample = task.dataset[0]
    assert sample.input == 'Task instruction\n'
    assert 'HELD_OUT_SECRET' not in sample.model_dump_json()
    assert sample.metadata['terminal_bench_agent_timeout'] == 900
    assert len(terminal_bench(params={**params, 'task_ids': ['two']}, **kwargs).dataset) == 1
    for ids in ([], ['one', 'one'], ['../one'], 'one'):
        with pytest.raises(ConfigurationError):
            terminal_bench(params={**params, 'task_ids': ids}, **kwargs)
    (root / 'tasks/one/tests/test.sh').write_text('changed', encoding='utf-8')
    with pytest.raises(ConfigurationError, match='changed'):
        await start_task(str(python), {})(SimpleNamespace(metadata=sample.metadata), None)


async def test_official_deadline_is_retained():
    import asyncio
    from inspect_ai.util import LimitExceededError
    async def agent(state, generate):
        await asyncio.sleep(10)
    with pytest.raises(LimitExceededError):
        await official_agent_limit(agent)(SimpleNamespace(metadata={'terminal_bench_agent_timeout': .02}), None)
