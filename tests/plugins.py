import anyio
from inspect_ai.model import ModelOutput
from agentexp.solvers import AgentResult


class FixtureAgent:
    evidence_capabilities = {"model_calls": "complete", "tool_events": "complete", "intervention": "complete"}

    def __init__(self, params):
        self.params = params
        self.calls = 0

    async def run(self, context):
        self.context = context
        for category in self.evidence_capabilities:
            context.mark_evidence(category, "complete", "Fixture has no hidden calls or intervention")
        if self.params.get("partial"):
            context.mark_evidence("model_calls", "partial", "Fixture simulates a coverage gap")
        self.calls += 1
        if self.params.get("failure") and "fail" in context.messages[-1].text:
            raise RuntimeError("deliberate sample failure")
        if self.params.get("sleep"):
            await anyio.sleep(self.params["sleep"])
        if self.params.get("intervention"):
            await context.request_intervention({"question": "help?"})
        if self.params.get("artifact"):
            path = context.workspace / "result.txt"
            path.write_text("retained result", encoding="utf-8")
            context.artifact(path)
        if self.params.get("secret_env"):
            import os
            secret = os.environ[self.params["secret_env"]]
            context.emit_event("diagnostic", {"text": secret, "api_key": "sensitive-field"})
            path = context.workspace / "secret.txt"
            path.write_text(secret, encoding="utf-8")
            context.artifact(path)
        content = str(self.calls) if self.params.get("counter") else self.params.get("answer", "42")
        output = ModelOutput.from_content("fixture", content)
        return AgentResult([*context.messages, output.message], output)

    async def aclose(self):
        if hasattr(self, "context"):
            self.context.emit_event("adapter_closed", {})
        if self.params.get("close_error"):
            raise RuntimeError("deliberate close error")


def create_agent(*, params):
    return FixtureAgent(params)


def lifelong_bash_tools(*, params):
    from agentexp.agents.lifelong_react import tools
    from agentexp.benchmarks.deepswe import bash
    return [*tools(params=params), bash()]


async def automatic_help(*, request):
    return {"response": "42", "source": "automation"}


async def human_help(*, request):
    return {"response": "42", "source": "human"}


def custom_metric(evidence, params):
    return {"value": len(evidence["results"]), "unit": "rounds", "direction": "none", "sample_count": len(evidence["results"])}


from inspect_ai import Task, task
from inspect_ai.scorer import scorer, accuracy, Score
from agentexp.benchmarks import bind_task, json_task


@scorer(metrics=[accuracy()])
def judged():
    async def score(state, target):
        from inspect_ai.model import get_model
        result = await get_model().generate("Judge the answer")
        return Score(value="C" if result.completion == "42" else "I")
    return score


@task
def judged_task(params, agent, agent_params, tools, frozen_data, runtime):
    base = json_task(params, agent, agent_params, tools, frozen_data, {})
    base.scorer = [judged()]
    return bind_task(base, agent=agent, agent_params=agent_params, tools=tools, frozen_data=frozen_data, runtime=runtime)


@task
def limited_task(params, agent, agent_params, tools, frozen_data, runtime):
    task = json_task(params, agent, agent_params, tools, frozen_data, runtime)
    task.turn_limit = 1
    return task
