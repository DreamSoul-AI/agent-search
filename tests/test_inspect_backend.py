import pytest
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, ModelUsage, get_model
from inspect_ai.scorer import Score, exact, includes, mean, scorer
from inspect_ai.tool import ToolCall

from agentexp.contracts import AgentResult, Capabilities
from agentexp.inspect_backend import catalog, check, describe, evaluate, normalize


TASK_FILE = '''from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ModelOutput
from inspect_ai.scorer import exact
from inspect_ai.solver import solver, use_tools
from inspect_ai.tool import tool

@tool
def echo():
    async def execute(text: str):
        """Repeat a string.

        Args:
            text: Text to repeat.
        """
        return text
    return execute

@solver
def prepare():
    async def solve(state, generate):
        state.messages.insert(0, ChatMessageSystem(content="Keep this setup instruction"))
        state.tools = [echo()]
        return state
    return solve

async def cleanup(state):
    state.store.set("cleanup_ran", True)

@solver
def fixed(answer: str = "WRONG"):
    async def solve(state, generate):
        state.output = ModelOutput.from_content(str(state.model), answer)
        return state
    return solve

@task
def first(count: int = 2, answer: str = "Default output from mockllm/model"):
    return Task(dataset=[Sample(id=str(n), input="Question", target=answer,
                                metadata={"private_reference": "SECRET"}) for n in range(count)],
                setup=prepare(), cleanup=cleanup, scorer=exact(), name="first", version="test-1")

@task
def second():
    return Task(dataset=[Sample(id="different", input="Another benchmark", target="another answer")],
                scorer=exact(), name="second", version="test-2")
'''


@pytest.fixture
def task_file(tmp_path):
    path = tmp_path / "native_tasks.py"
    path.write_text(TASK_FILE, encoding="utf-8")
    return path


async def test_native_file_tasks_keep_setup_cleanup_metrics_and_epoch_reduction(task_file, tmp_path):
    logs = await evaluate(task=f"{task_file}@first", task_args={"count": 3},
                          model={"id": "mockllm/model"}, log_dir=tmp_path / "logs",
                          options={"epochs": 2, "max_samples": 1})
    assert len(logs) == 1 and logs[0].status == "success"
    assert len(logs[0].samples) == 6
    assert all(sample.store["cleanup_ran"] for sample in logs[0].samples)
    assert all(sample.messages[0].content == "Keep this setup instruction" for sample in logs[0].samples)
    native = normalize(logs)
    assert native["status"] == "completed"
    assert native["planned_samples"] == 6
    assert all(sample["score"]["value"] == 1 for sample in native["samples"])
    assert {sample["repetition"] for sample in native["samples"]} == {0, 1}
    assert native["official"][0]["results"] == logs[0].results.model_dump(mode="json")
    assert native["official"][0]["reductions"]
    assert native["artifacts"][0]["path"] == logs[0].location
    calls = [event for event in native["samples"][0]["events"] if event["kind"] == "model_call"]
    assert len(calls) == 1 and calls[0]["data"]["usage"]["total_tokens"] > 0
    assert calls[0]["data"]["owner"] == "agent"
    assert native["samples"][0]["task_snapshot"] == native["samples"][3]["task_snapshot"]


async def test_switching_benchmark_and_parameterized_solver_needs_only_reference(task_file, tmp_path):
    logs = await evaluate(task=f"{task_file}@second", model={"id": "mockllm/model"},
                          solver_reference=f"{task_file}@fixed", solver_args={"answer": "another answer"},
                          log_dir=tmp_path / "logs")
    result = normalize(logs)
    assert result["samples"][0]["task_id"] == "second:different"
    assert result["samples"][0]["score"]["value"] == 1
    assert result["samples"][0]["output"] == "another answer"


@task(name="agentexp_native_registered_fixture")
def registered_fixture():
    return Task(dataset=[Sample(input="hello", target="Default output from mockllm/model")], scorer=exact())


async def test_registered_task_uses_inspect_registry_without_adapter(tmp_path):
    logs = await evaluate(task="agentexp_native_registered_fixture", model={"id": "mockllm/model"}, log_dir=tmp_path)
    assert normalize(logs)["samples"][0]["score"]["value"] == 1


class CustomAgent:
    capabilities = Capabilities(controls=frozenset({"model", "tools"}), evidence=frozenset({"runtime", "token_usage"}))

    async def run(self, context):
        assert context.state == {"initial": True}
        assert not hasattr(context.task, "reference")
        assert "SECRET" not in str(context.task.assets)
        assert context.task.assets["messages"][0]["content"] == "Keep this setup instruction"
        assert context.tools["definitions"][0]["function"]["name"] == "echo"
        assert await context.act("echo", {"text": "action result"}) == "action result"
        answer = await context.generate(context.messages)
        context.emit("custom_trace", {"message": "agent ran"})
        context.state["changed"] = True
        return AgentResult(answer, {"finished": True})


async def test_custom_agent_receives_native_tools_and_setup_without_private_answers(task_file, tmp_path):
    initial_state = {"initial": True}
    instances = []
    def factory():
        instance = CustomAgent()
        instances.append(instance)
        return instance
    logs = await evaluate(task=f"{task_file}@first", model={"id": "mockllm/model"},
                          agent_factory=factory, initial_state=initial_state,
                          options={"max_samples": 1}, log_dir=tmp_path / "logs")
    result = normalize(logs)
    assert result["status"] == "completed", logs[0].error
    assert len(instances) == 2 and instances[0] is not instances[1]
    assert initial_state == {"initial": True}
    assert all(sample["score"]["value"] == 1 for sample in result["samples"])
    assert result["samples"][0]["output_state"] == {"finished": True}
    events = result["samples"][0]["events"]
    assert len([event for event in events if event["kind"] == "model_call"]) == 1
    assert any(event["kind"] == "tool_call" and event["data"]["result"] == "action result" for event in events)
    assert any(event["kind"] == "custom_trace" for event in events)


async def test_native_react_uses_task_tools_without_reimplementing_loop(task_file, tmp_path):
    seen = []
    def output(messages, tools, choice, config):
        seen.append([tool.name for tool in tools])
        if messages[-1].role == "tool":
            return ModelOutput.from_content("mockllm/model", "done")
        value = ModelOutput.from_content("mockllm/model", "", stop_reason="tool_calls")
        value.message.tool_calls = [ToolCall(id="echo1", function="echo", arguments={"text": "work"})]
        return value
    model = get_model("mockllm/model", custom_outputs=output, memoize=False)
    logs = await evaluate(task=f"{task_file}@first", task_args={"count": 1, "answer": "done"},
                          model=model, native_react={"submit": False, "prompt": None}, log_dir=tmp_path / "logs")
    assert logs[0].status == "success", logs[0].error
    assert seen == [["echo"], ["echo"]]
    assert normalize(logs)["samples"][0]["score"]["value"] == 1


@scorer(metrics={"pass": [mean()], "quality": [mean()]})
def structured_score():
    async def score(state, target):
        return Score(value={"pass": 1, "quality": 0.5})
    return score


async def test_normalizer_keeps_multiple_and_structured_scores_without_picking_one(tmp_path):
    tasks = [Task(dataset=[Sample(input="question", target="answer")], scorer=[exact(), includes()], name="multiple"),
             Task(dataset=[Sample(input="question", target="answer")], scorer=structured_score(), name="structured")]
    logs = await evaluate(task=tasks, model={"id": "mockllm/model"}, log_dir=tmp_path)
    result = normalize(logs)
    assert result["status"] == "completed"
    assert all(sample["score"]["value"] is None for sample in result["samples"])
    multiple = next(sample for sample in result["samples"] if sample["task_id"].startswith("multiple:"))
    assert len(multiple["score"]["details"]) == 2
    structured = next(sample for sample in result["samples"] if sample["task_id"].startswith("structured:"))
    assert structured["score"]["details"]["structured_score"]["value"] == {"pass": 1, "quality": 0.5}


async def test_explicit_native_tool_factory_supplies_tools_when_original_solver_owned_them(tmp_path):
    class ToolAgent:
        async def run(self, context):
            assert context.tools["allowed"] == ["think"]
            assert await context.act("think", {"thought": "Check the task"}) == ""
            return AgentResult("finished")
    task = Task(dataset=[Sample(input="task with a sandbox", target="finished")], scorer=exact())
    logs = await evaluate(task=task, model={"id": "mockllm/model"}, agent_factory=ToolAgent,
                          tool_specs=[{"plugin": "inspect_ai.tool:think"}], log_dir=tmp_path)
    result = normalize(logs)
    assert result["status"] == "completed", logs[0].error
    assert result["samples"][0]["score"]["value"] == 1
    assert any(event["kind"] == "tool_call" for event in result["samples"][0]["events"])


async def test_cached_tokens_are_included_once_and_raw_usage_preserved(tmp_path):
    output = ModelOutput.from_content("mockllm/model", "yes")
    output.usage = ModelUsage(input_tokens=2, output_tokens=1, input_tokens_cache_read=3,
                              input_tokens_cache_write=4, total_tokens=10)
    model = get_model("mockllm/model", custom_outputs=[output], memoize=False)
    logs = await evaluate(task=Task(dataset=[Sample(input="question", target="yes")], scorer=exact()),
                          model=model, log_dir=tmp_path)
    event = next(event for event in normalize(logs)["samples"][0]["events"] if event["kind"] == "model_call")
    assert event["data"]["usage"]["input_tokens"] == 9
    assert event["data"]["usage"]["total_tokens"] == 10
    assert event["data"]["raw_usage"]["input_tokens"] == 2


async def test_opaque_agent_does_not_turn_unreported_usage_into_measured_zero(tmp_path):
    class OpaqueAgent:
        capabilities = Capabilities()

        async def run(self, context):
            return AgentResult("answer from external service")

    logs = await evaluate(task=Task(dataset=[Sample(input="question", target="answer from external service")], scorer=exact()),
                          model={"id": "mockllm/model"}, agent_factory=OpaqueAgent, log_dir=tmp_path)
    result = normalize(logs)
    assert result["status"] == "completed"
    assert "token_usage" not in result["capabilities"]["evidence"]
    assert result["capabilities"]["controls"] == []


async def test_native_mixed_observability_does_not_claim_complete_usage(task_file, tmp_path):
    generated = await evaluate(task=f"{task_file}@second", model={"id": "mockllm/model"}, log_dir=tmp_path / "generated")
    opaque = await evaluate(task=f"{task_file}@second", model={"id": "mockllm/model"},
                            solver_reference=f"{task_file}@fixed", log_dir=tmp_path / "opaque")
    result = normalize(generated + opaque)
    assert "token_usage" not in result["capabilities"]["evidence"]
    assert any(event["kind"] == "model_call" for event in result["samples"][0]["events"])


def test_preflight_and_catalog_do_not_construct_the_task(task_file):
    provenance = describe(f"{task_file}@first")
    assert len(provenance["sha256"]) == 64
    entries = catalog(task_file)
    assert {entry["name"] for entry in entries} == {"first", "second"}
    result = check({"task": f"{task_file}@first", "model": {"id": "mockllm/model"}})
    assert result["errors"] == []
    assert "during execution" in result["provenance"]["validation"]
    assert check({"task": "nonexistent_agentexp_test_package/task", "model": {"id": "mockllm/model"}})["errors"]
    assert check({"task": f"{task_file}@first", "model": {"id": "mockllm/model"}, "options": {"log_samples": False}})["errors"]


@pytest.mark.parametrize("change", ["benchmark_version", "agent_version", "reserved_option", "initial_state"])
def test_preflight_rejects_silently_ignored_native_configuration(task_file, change):
    from agentexp.config import ExperimentConfig
    config = ExperimentConfig.model_validate({"name": "native-check", "benchmark": {
        "backend": "inspect", "plugin": f"{task_file}@first"},
        "variants": [{"id": "upstream", "agent": {"plugin": "native"}}]}).model_dump(mode="json")
    if change == "benchmark_version":
        config["benchmark"]["version"] = "unused-version"
    elif change == "agent_version":
        config["variants"][0]["agent"]["version"] = "unused-version"
    elif change == "reserved_option":
        config["benchmark"]["options"] = {"epochs": 4}
    else:
        config["variants"][0]["initial_state"] = {"ignored": True}
    assert check({"config": config})["errors"]
