import json

import pytest

from agentexp.builtins import CounterBenchmark, GSM8KBenchmark, JsonlBenchmark
from agentexp.contracts import AgentResult


async def test_gsm8k_original_answer_protocol_and_reference_separation(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps({"question": "Synthetic protocol fixture: how many?", "answer": "hidden reasoning\n#### 1,234"}), encoding="utf-8")
    benchmark = GSM8KBenchmark(str(path), revision="synthetic-fixture")
    task = (await benchmark.tasks("test"))[0]
    assert not hasattr(task.public(), "reference")
    assert "hidden reasoning" not in task.public().prompt
    for answer, expected in [("work\n#### 1234", 1), ("#### 1,234", 1), ("1234", 0), ("#### 1234.0", 0), ("#### 0\n#### 1234", 0)]:
        score = await benchmark.score(task, AgentResult(answer), {})
        assert score.value == expected
    assert not benchmark.allows_state
    assert (await benchmark.tasks("test"))[0].id == task.id


async def test_counter_scores_terminal_state_and_restores_checkpoint(tmp_path):
    benchmark = CounterBenchmark(targets=[2])
    task = (await benchmark.tasks("evaluation"))[0]
    environment = await benchmark.environment(task, tmp_path)
    assert (await benchmark.score(task, AgentResult("I succeeded"), await environment.snapshot())).value == 0
    await environment.act("add", {"amount": 2})
    snapshot = await environment.snapshot()
    assert (await benchmark.score(task, AgentResult("anything"), snapshot)).value == 1
    restored = await benchmark.environment(task, tmp_path)
    await restored.restore(snapshot)
    assert await restored.snapshot() == {"value": 2}
    with pytest.raises(ValueError):
        await restored.act("add", {"amount": True})


async def test_jsonl_filters_split_and_preserves_positions(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text('\n'.join(json.dumps(row) for row in [{"id": "a", "input": "x", "target": "y", "sequence": "s", "position": 4}, {"id": "b", "input": "z", "target": "t", "split": "train"}]), encoding="utf-8")
    benchmark = JsonlBenchmark(str(path))
    tasks = await benchmark.tasks("evaluation")
    assert len(tasks) == 1 and tasks[0].position == 4 and tasks[0].sequence == "s"
    assert (await benchmark.score(tasks[0], AgentResult(" y "), {})).value == 1
