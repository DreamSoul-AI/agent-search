"""Deterministic test instrumentation, not a real model or benchmark submission."""
import asyncio
from pathlib import Path

from agentexp.builtins import JsonlBenchmark
from agentexp.contracts import AgentResult, Capabilities, InfrastructureError, MetricSpec


class FixtureAgent:
    version = "1.0"
    capabilities = Capabilities(controls=frozenset({"model", "tools"}), evidence=frozenset({"token_usage", "runtime", "human_intervention"}), state=True, external_side_effects=False, checkpoint=True)

    def __init__(self, mode="state", delay=0):
        self.mode, self.delay = mode, delay

    async def run(self, context):
        await asyncio.sleep(self.delay)
        if self.mode == "infra":
            await context.generate([{"role": "user", "content": "test instrumentation"}])
            raise InfrastructureError("test infrastructure failure")
        if self.mode == "human":
            context.checkpoint({"resume": True})
            response = await context.ask_human("approval", "Test approval?", category="approval")
            return AgentResult(response, context.state)
        if self.mode == "counter":
            await context.act("add", {"amount": 2})
            return AgentResult("done", context.state)
        count = context.state.get("count", 0) + 1
        context.emit("fixture_execution", {"input_count": count - 1})
        return AgentResult(str(count), {"count": count})


class FixtureBenchmark(JsonlBenchmark):
    def __init__(self, path, fail_flag):
        super().__init__(path)
        self.flag = Path(fail_flag)

    async def score(self, task, result, environment):
        if self.flag.exists():
            raise InfrastructureError("test scorer unavailable")
        return await super().score(task, result, environment)


class OutputWords:
    spec = MetricSpec("output_words", "1.0", frozenset(), "words", aggregation="mean")

    def compute(self, evidence):
        selected = evidence.get("selected_attempt")
        if not selected or "result" not in selected:
            return {"status": "unavailable", "value": None, "reason": "no confirmed output"}
        return {"status": "available", "value": len(selected["result"]["output"].split())}
