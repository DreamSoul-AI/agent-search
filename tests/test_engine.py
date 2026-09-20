from dataclasses import asdict
from types import SimpleNamespace

import pytest
from inspect_ai.model import ModelOutput, ModelUsage, get_model
from inspect_ai.tool import ToolCall

from agentexp.config import ExperimentConfig
from agentexp.contracts import AgentResult, Capabilities, InfrastructureError, Score, TaskSpec
from agentexp.engine import ExecutionContext, run_attempt
from agentexp.storage import Store


class Environment:
    def __init__(self):
        self.value = 0
        self.closed = False

    async def observe(self):
        return {"value": self.value}

    async def act(self, name, arguments):
        self.value += arguments["amount"]
        return self.value

    async def snapshot(self):
        return {"value": self.value}

    async def close(self):
        self.closed = True


class Benchmark:
    def __init__(self):
        self.environments = []
        self.scoring_fails = False

    async def environment(self, task, workdir):
        environment = Environment()
        self.environments.append(environment)
        return environment

    async def score(self, task, result, environment):
        if self.scoring_fails:
            raise RuntimeError("scorer unavailable")
        return Score(float(environment["value"] == 2), details={"reference": task.reference})


class Agent:
    capabilities = Capabilities(controls=frozenset({"model", "tools"}), checkpoint=True)

    def __init__(self):
        self.runs = 0

    async def run(self, context):
        self.runs += 1
        assert not hasattr(context.task, "reference")
        await context.act("add", {"amount": 2})
        output = await context.generate([{"role": "user", "content": context.task.prompt}])
        return AgentResult(output, {"done": True})


def setup_attempt(tmp_path, monkeypatch, agent=None, **execution):
    agent, benchmark = agent or Agent(), Benchmark()
    monkeypatch.setattr("agentexp.engine.plugins.create", lambda kind, config: benchmark if kind == "benchmarks" else agent)
    config = ExperimentConfig.model_validate({"name": "engine-test", "benchmark": {"plugin": "test"}, "variants": [{"id": "a", "agent": {"plugin": "test"}}], "shared": {"tools": {"allowed": ["add"]}}, "execution": execution}).model_dump(mode="json")
    store = Store(tmp_path)
    store.put("experiment", "exp_test", {"id": "exp_test", "config": config, "tasks": [asdict(TaskSpec("task", "hello", "secret"))], "protocol": "test/1"})
    store.put("trial", "trial_test", {"id": "trial_test", "task_id": "task", "variant_id": "a", "repetition": 0}, "exp_test")
    store.put("attempt", "attempt_test", {"id": "attempt_test", "experiment_id": "exp_test", "trial_id": "trial_test", "status": "queued", "input_state": {}}, "trial_test")
    return store, agent, benchmark


async def test_inspect_runtime_logs_usage_and_official_score(tmp_path, monkeypatch):
    store, agent, benchmark = setup_attempt(tmp_path, monkeypatch)
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "completed", result
    assert result["score"]["value"] == 1
    assert result["output_state"] == {"done": True}
    assert benchmark.environments[0].closed
    assert result["finalized"] and result["cleanup_confirmed"]
    assert result["inspect_runs"][0]["sample_id"] == "task"
    assert result["inspect_runs"][0]["sample_uuid"]
    events = store.events("attempt_test")
    calls = [e["data"] for e in events if e["kind"] == "model_call"]
    assert len(calls) == 1 and calls[0]["usage"]["total_tokens"] > 0
    assert calls[0]["usage_basis"] == "input_includes_cache"
    execution_index = next(i for i, e in enumerate(events) if e["kind"] == "execution_completed")
    score_index = next(i for i, e in enumerate(events) if e["kind"] == "scoring_started")
    assert execution_index < score_index
    await run_attempt(store, "attempt_test")
    assert agent.runs == 1


async def test_scoring_recovery_does_not_reexecute_agent_or_environment(tmp_path, monkeypatch):
    store, agent, benchmark = setup_attempt(tmp_path, monkeypatch)
    benchmark.scoring_fails = True
    first = await run_attempt(store, "attempt_test")
    assert first["status"] == "scoring_error"
    assert first["result"]["output"] and first["final_environment"] == {"value": 2}
    benchmark.scoring_fails = False
    second = await run_attempt(store, "attempt_test")
    assert second["status"] == "completed"
    assert len(second["inspect_runs"]) == 2
    assert agent.runs == 1 and len(benchmark.environments) == 1
    assert len([e for e in store.events("attempt_test") if e["kind"] == "model_call"]) == 1


async def test_budget_is_reported_after_provider_usage(tmp_path, monkeypatch):
    store, _, benchmark = setup_attempt(tmp_path, monkeypatch, budget={"max_tokens_per_trial": 1})
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "budget_exceeded"
    assert "score" not in result
    assert benchmark.environments[0].closed
    assert any(e["kind"] == "model_call" and e["data"]["usage"] for e in store.events("attempt_test"))


class HumanAgent(Agent):
    async def run(self, context):
        self.runs += 1
        context.checkpoint({"phase": "approval"})
        answer = await context.ask_human("permission", "Continue?", category="approval")
        return AgentResult(answer, {"done": True})


async def test_human_continuation_consumes_response_once(tmp_path, monkeypatch):
    store, agent, _ = setup_attempt(tmp_path, monkeypatch, HumanAgent(), human_intervention="block_and_continue")
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "waiting_human"
    assert result["checkpoint_state"] == {"phase": "approval"}
    request = store.list("human", "trial_test")[0]
    store.update("human", request["id"], response="yes", responded_at=request["requested_at"] + 1)
    store.put("attempt", "attempt_next", {"id": "attempt_next", "experiment_id": "exp_test", "trial_id": "trial_test", "status": "queued", "input_state": result["checkpoint_state"], "previous_attempt": "attempt_test"}, "trial_test")
    completed = await run_attempt(store, "attempt_next")
    assert completed["status"] == "completed"
    assert completed["result"]["output"] == "yes"
    assert len([e for e in store.events("attempt_test") if e["kind"] == "human_request"]) == 1
    assert len([e for e in store.events("attempt_next") if e["kind"] == "human_response"]) == 1


async def test_forbidden_human_never_produces_score(tmp_path, monkeypatch):
    store, _, _ = setup_attempt(tmp_path, monkeypatch, HumanAgent())
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "forbidden_human"
    assert "score" not in result


class FailingAgent(Agent):
    async def run(self, context):
        raise InfrastructureError("temporary infrastructure outage")


class BoundaryAgent(Agent):
    async def run(self, context):
        assert context.budget["timeout_seconds"] == 600
        assert context.budget["max_tokens_per_trial"] is None
        assert not context.cancelled()
        with pytest.raises(RuntimeError, match="private environment snapshots"):
            await context.environment.snapshot()
        return AgentResult("done")


async def test_agent_context_exposes_controls_but_not_private_environment(tmp_path, monkeypatch):
    store, _, _ = setup_attempt(tmp_path, monkeypatch, BoundaryAgent())
    completed = await run_attempt(store, "attempt_test")
    assert completed["status"] == "completed"


async def test_infrastructure_failure_preserves_classification(tmp_path, monkeypatch):
    store, _, benchmark = setup_attempt(tmp_path, monkeypatch, FailingAgent())
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "infra_error"
    assert result["inspect_runs"][0]["status"] == "error"
    assert benchmark.environments[0].closed


class ToolAgent(Agent):
    async def run(self, context):
        reply = await context.complete([{"role": "user", "content": "Add two"}], tools=[{"type": "function", "function": {"name": "add", "description": "Increase the counter", "parameters": {"type": "object", "properties": {"amount": {"type": "integer"}}, "required": ["amount"]}}}])
        assert reply["tool_calls"] == [{"id": "tool1", "function": "add", "arguments": {"amount": 2}}]
        assert reply["finish_reason"] == "tool_calls"
        await context.act("add", reply["tool_calls"][0]["arguments"])
        return AgentResult("done")


async def test_native_tool_completion_uses_controlled_inspect_model(tmp_path, monkeypatch):
    store, _, _ = setup_attempt(tmp_path, monkeypatch, ToolAgent())
    seen = []
    def output(messages, tools, choice, config):
        seen.append(tools)
        result = ModelOutput.from_content("mockllm/model", "", stop_reason="tool_calls")
        result.message.tool_calls = [ToolCall(id="tool1", function="add", arguments={"amount": 2})]
        return result
    model = get_model("mockllm/model", custom_outputs=output, memoize=False)
    monkeypatch.setattr("agentexp.engine.get_model", lambda *args, **kwargs: model if args else get_model())
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "completed"
    assert seen[0][0].name == "add"
    assert result["inspect_active"]["sample_uuid"] == result["inspect_runs"][0]["sample_uuid"]


async def test_previous_attempt_usage_is_not_a_fresh_budget(tmp_path, monkeypatch):
    store, _, _ = setup_attempt(tmp_path, monkeypatch, budget={"max_tokens_per_trial": 10})
    store.put("attempt", "previous", {"id": "previous", "trial_id": "trial_test", "status": "infra_error"}, "trial_test")
    store.emit("previous", "model_call", {"call_id": "old", "status": "completed", "usage": {"total_tokens": 10}})
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "budget_exceeded"
    assert not any(e["kind"] == "model_call_started" for e in store.events("attempt_test"))


async def test_cleanup_failure_preserves_score_but_is_not_completed(tmp_path, monkeypatch):
    store, _, benchmark = setup_attempt(tmp_path, monkeypatch)
    original = benchmark.environment
    async def failing_environment(task, workdir):
        environment = await original(task, workdir)
        async def close():
            raise RuntimeError("cleanup not confirmed")
        environment.close = close
        return environment
    benchmark.environment = failing_environment
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "unknown"
    assert result["score"]["value"] == 1
    assert result["cleanup_error"]["type"] == "RuntimeError"
    assert result["finalized"] and not result["cleanup_confirmed"]


class ToolHumanAgent(Agent):
    async def run(self, context):
        await context.act("add", {"amount": 2})
        context.checkpoint({"phase": "approval"})
        await context.ask_human("permission", "Continue?", category="approval")
        return AgentResult("done")


async def test_human_pause_requires_restorable_environment_after_tool_effect(tmp_path, monkeypatch):
    store, _, _ = setup_attempt(tmp_path, monkeypatch, ToolHumanAgent(), human_intervention="block_and_continue")
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "error"
    assert "cannot restore tool effects" in result["error"]["message"]
    assert store.list("human", "trial_test")[0]["status"] == "unresumable"


class ResumableToolHumanAgent(Agent):
    async def run(self, context):
        if not context.state:
            await context.act("add", {"amount": 2})
        context.checkpoint({"phase": "approval"})
        answer = await context.ask_human("permission", "Continue?", category="approval")
        return AgentResult(answer)


async def test_human_continuation_restores_environment_without_repeating_tool(tmp_path, monkeypatch):
    store, _, benchmark = setup_attempt(tmp_path, monkeypatch, ResumableToolHumanAgent(), human_intervention="block_and_continue")
    original = benchmark.environment
    async def restorable_environment(task, workdir):
        environment = await original(task, workdir)
        async def restore(snapshot):
            environment.value = snapshot["value"]
        environment.restore = restore
        return environment
    benchmark.environment = restorable_environment
    paused = await run_attempt(store, "attempt_test")
    assert paused["status"] == "waiting_human"
    assert paused["checkpoint_environment"] == {"value": 2}
    request = store.list("human", "trial_test")[0]
    store.update("human", request["id"], response="yes", responded_at=request["requested_at"] + 1)
    store.put("attempt", "attempt_next", {"id": "attempt_next", "experiment_id": "exp_test", "trial_id": "trial_test", "status": "queued", "input_state": paused["checkpoint_state"], "previous_attempt": "attempt_test"}, "trial_test")
    completed = await run_attempt(store, "attempt_next")
    assert completed["status"] == "completed"
    assert completed["score"]["value"] == 1
    assert not any(e["kind"] == "tool_call" for e in store.events("attempt_next"))


async def test_experiment_budget_stops_next_call_across_trials(tmp_path, monkeypatch):
    store, _, _ = setup_attempt(tmp_path, monkeypatch, budget={"max_tokens_total": 10})
    store.put("trial", "other_trial", {"id": "other_trial"}, "exp_test")
    store.put("attempt", "other_attempt", {"id": "other_attempt", "status": "completed"}, "other_trial")
    store.emit("other_attempt", "model_call", {"call_id": "old", "status": "completed", "usage": {"total_tokens": 10}})
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "budget_exceeded"
    assert not any(e["kind"] == "model_call_started" for e in store.events("attempt_test"))


async def test_dreamark_agent_real_inspect_and_gsm8k_protocol(tmp_path, monkeypatch):
    pytest.importorskip("dreamark.backend.module.public.api.react_agent")
    from agentexp.builtins import GSM8KBenchmark
    config = ExperimentConfig.model_validate({"name": "dreamark-inspect-gsm8k", "benchmark": {"plugin": "gsm8k", "parameters": {"path": str(tmp_path / "unused.jsonl"), "revision": "synthetic-fixture-v1"}, "split": "test"}, "variants": [{"id": "a", "agent": {"plugin": "dreamark_react"}}]}).model_dump(mode="json")
    store = Store(tmp_path)
    task = TaskSpec("gsm8k-fixture", 'Two apples plus two apples? Give the final answer in the format "#### <answer>".', "2 + 2 = 4\n#### 4")
    store.put("experiment", "exp_test", {"id": "exp_test", "config": config, "tasks": [asdict(task)], "protocol": GSM8KBenchmark.protocol})
    store.put("trial", "trial_test", {"id": "trial_test", "task_id": task.id, "variant_id": "a", "repetition": 0}, "exp_test")
    store.put("attempt", "attempt_test", {"id": "attempt_test", "experiment_id": "exp_test", "trial_id": "trial_test", "status": "queued", "input_state": {}}, "trial_test")
    model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", "#### 4")], memoize=False)
    monkeypatch.setattr("agentexp.engine.get_model", lambda *args, **kwargs: model if args else get_model())
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "completed", result
    assert result["score"]["value"] == 1
    assert result["score"]["details"]["extracted"] == "4"
    calls = [e for e in store.events("attempt_test") if e["kind"] == "model_call"]
    assert len(calls) == 1 and calls[0]["data"]["usage"]["total_tokens"] > 0
    assert any(e["kind"] == "agent_trace" for e in store.events("attempt_test"))


async def test_judge_context_separates_usage_and_keeps_agent_output(tmp_path, monkeypatch):
    store, _, benchmark = setup_attempt(tmp_path, monkeypatch)
    async def judged_score(task, result, environment, *, context):
        judgement = await context.generate([{"role": "user", "content": "Return 1 for correct: " + result.output}])
        return Score(float(judgement))
    benchmark.score = judged_score
    model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", "agent answer"), ModelOutput.from_content("mockllm/model", "1")], memoize=False)
    monkeypatch.setattr("agentexp.engine.get_model", lambda *args, **kwargs: model if args else get_model())
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "completed", result
    assert result["score"]["value"] == 1
    assert result["result"]["output"] == "agent answer"
    owners = [e["data"]["owner"] for e in store.events("attempt_test") if e["kind"] == "model_call"]
    assert owners == ["agent", "judge"]
    from inspect_ai.log import read_eval_log
    assert read_eval_log(result["inspect_runs"][0]["log"]).samples[0].output.completion == "agent answer"


async def test_agent_cannot_relabel_own_calls_as_judge(tmp_path, monkeypatch):
    store, agent, _ = setup_attempt(tmp_path, monkeypatch)
    context = ExecutionContext(store, store.get("attempt", "attempt_test"), store.get("trial", "trial_test"), store.get("experiment", "exp_test")["config"], TaskSpec("task", "prompt"), Environment(), tmp_path, None, agent)
    with pytest.raises(ValueError, match="only by agent or state"):
        await context.generate([{"role": "user", "content": "hello"}], owner="judge")


async def test_score_only_cannot_infer_original_environment_cleanup(tmp_path, monkeypatch):
    store, agent, benchmark = setup_attempt(tmp_path, monkeypatch)
    store.update("attempt", "attempt_test", status="executed", result={"output": "answer", "state": {}}, final_environment={"value": 2})
    result = await run_attempt(store, "attempt_test")
    assert result["status"] == "unknown"
    assert not result.get("cleanup_confirmed")
    assert agent.runs == 0 and not benchmark.environments


@pytest.mark.parametrize("fallback", [None, {"model": "mockllm/model", "fallback_model": "mockllm/resolved"}])
async def test_fallback_invalidates_control_but_resolved_alias_does_not(tmp_path, monkeypatch, fallback):
    store, agent, _ = setup_attempt(tmp_path, monkeypatch)
    output = ModelOutput.from_content("mockllm/resolved", "answer")
    output.usage = ModelUsage(input_tokens=2, output_tokens=1, total_tokens=3)
    output = ModelOutput.model_validate(output.model_dump() | {"fallback": fallback})
    class Model:
        async def generate(self, *args, **kwargs):
            return output
    monkeypatch.setattr("agentexp.engine.get_model", lambda: Model())
    context = ExecutionContext(store, store.get("attempt", "attempt_test"), store.get("trial", "trial_test"), store.get("experiment", "exp_test")["config"], TaskSpec("task", "prompt"), Environment(), tmp_path, SimpleNamespace(messages=[], output=None), agent)
    reply = await context.complete([{"role": "user", "content": "hello"}])
    assert reply["actual_model"] == "mockllm/resolved"
    current = store.get("attempt", "attempt_test")
    assert current.get("conditions_valid", True) is (fallback is None)
    event = next(e for e in store.events("attempt_test") if e["kind"] == "model_call")
    assert event["data"]["actual_model"] == "mockllm/resolved"
    assert (event["data"]["fallback"] is None) is (fallback is None)
