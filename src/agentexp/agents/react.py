"""A small ReAct baseline using the same model/tools exposed to other adapters."""
from inspect_ai.model import execute_tools

from agentexp.agents.base import AgentResult


class ReAct:
    # The bridge additionally requires no tools before using this capability.
    single_generation = True
    evidence_capabilities = {"model_calls": "complete", "tool_events": "complete", "intervention": "complete"}

    def __init__(self, params):
        if set(params) - {"system_prompt"}:
            raise ValueError("ReAct accepts only system_prompt")
        self.system_prompt = params.get("system_prompt")

    async def run(self, context):
        from inspect_ai.model import ChatMessageSystem
        for category in self.evidence_capabilities:
            context.mark_evidence(category, "complete", "All baseline calls use Inspect; no external model, tools or human input")
        messages = list(context.messages)
        if self.system_prompt:
            messages.insert(0, ChatMessageSystem(content=self.system_prompt))
        while True:
            output = await context.model.generate(messages)
            messages.append(output.message)
            if not output.message.tool_calls:
                return AgentResult(messages, output)
            results = await execute_tools(messages, list(context.tools))
            messages.extend(results.messages)

    async def aclose(self):
        pass


def create_agent(*, params):
    return ReAct(params)
