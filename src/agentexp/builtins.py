from __future__ import annotations

import json
import re
from pathlib import Path

from .contracts import AgentResult, Capabilities, Context, Score, TaskSpec
from .storage import digest


class DirectAgent:
    """One model response. Model, tool restrictions and usage flow through Context."""
    version = "1.0"
    capabilities = Capabilities(controls=frozenset({"model", "tools"}), evidence=frozenset({"token_usage", "runtime", "human_intervention", "model_call", "tool_call", "observation", "state"}), state=True, external_side_effects=False)

    def __init__(self, system_prompt: str = "Complete the task using the required answer format."):
        self.system_prompt = system_prompt

    async def run(self, context: Context) -> AgentResult:
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": context.task.prompt}]
        output = await context.generate(messages)
        return AgentResult(output, dict(context.state))


class ReActAgent:
    """Portable, text-action ReAct. Each model call and action is fully observed."""
    version = "1.0"
    capabilities = DirectAgent.capabilities

    def __init__(self, max_steps: int = 12):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.max_steps = max_steps

    async def run(self, context: Context) -> AgentResult:
        allowed = context.tools["allowed"]
        messages = [{"role": "system", "content": 'Respond with one JSON object: {"action":"tool name","arguments":{...}} or {"final":"answer"}. Available actions: ' + json.dumps(allowed)}, {"role": "user", "content": context.task.prompt}]
        observation = await context.environment.observe()
        if observation:
            messages.append({"role": "user", "content": "Initial observation: " + json.dumps(observation)})
        for _ in range(self.max_steps):
            output = await context.generate(messages)
            messages.append({"role": "assistant", "content": output})
            try:
                decision = json.loads(output.strip().removeprefix("```json").removesuffix("```").strip())
                if not isinstance(decision, dict):
                    raise ValueError("response must be an object")
                if "final" in decision and isinstance(decision["final"], str):
                    return AgentResult(decision["final"], dict(context.state))
                if not isinstance(decision.get("arguments", {}), dict):
                    raise ValueError("arguments must be an object")
                observation = await context.act(decision["action"], decision.get("arguments", {}))
                feedback = json.dumps(observation, ensure_ascii=False)
            except (ValueError, KeyError) as exc:
                # Invalid decisions are part of Agent performance, not infra retries.
                feedback = f"Action rejected: {exc}"
            messages.append({"role": "user", "content": feedback})
        raise RuntimeError("agent step limit reached without a final answer")


class EmptyEnvironment:
    async def observe(self):
        return {}

    async def act(self, name, arguments):
        raise ValueError(f"no such environment action: {name}")

    async def snapshot(self):
        return {}

    async def close(self):
        pass


class JsonlBenchmark:
    version = "1.0"
    protocol = "jsonl/exact-string-v1; mean over scored tasks; unscored excluded with coverage"
    required_inputs = frozenset({"text"})
    required_controls = frozenset()
    retry_safe = True
    allows_state = True
    available_tools = frozenset()
    external_side_effects = False

    def __init__(self, path: str):
        self.path = Path(path)

    async def tasks(self, split: str) -> list[TaskSpec]:
        tasks = []
        for number, line in enumerate(self.path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split", "evaluation") != split:
                continue
            if not isinstance(row["input"], str) or not isinstance(row["target"], str):
                raise ValueError(f"line {number}: input and target must be strings")
            tasks.append(TaskSpec(id=str(row["id"]), prompt=row["input"], reference=row["target"], sequence=row.get("sequence", "default"), position=int(row.get("position", number - 1))))
        return tasks

    async def environment(self, task: TaskSpec, workdir: Path):
        return EmptyEnvironment()

    async def score(self, task, result, environment):
        return Score(float(result.output.strip() == task.reference.strip()), "Case-sensitive exact match after stripping outer whitespace.")

    def aggregate(self, trials):
        values = [t["score"]["value"] for t in trials if t.get("score") and t["score"].get("value") is not None]
        return {"metric": "accuracy", "value": sum(values) / len(values) if values else None, "scored": len(values), "planned": len(trials), "denominator": "scored", "protocol": self.protocol}


class GSM8KBenchmark(JsonlBenchmark):
    """Original GSM8K answer extraction, zero-shot prompt, local pinned data.

    Reference protocol: openai/grade-school-math/grade_school_math/dataset.py.
    This preserves the original #### extraction and exact string comparison,
    rather than silently substituting numeric equivalence or an LLM judge.
    """
    protocol = "gsm8k/original-hash-answer-v1; zero-shot; mean over scored tasks; report coverage"
    allows_state = False
    ANSWER = re.compile(r"#### (\-?[0-9\.\,]+)")

    def __init__(self, path: str, revision: str, limit: int | None = None):
        super().__init__(path)
        if not revision:
            raise ValueError("dataset revision must be explicit")
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        self.revision, self.limit = revision, limit

    @classmethod
    def extract(cls, text):
        match = cls.ANSWER.search(text)
        return match.group(1).strip().replace(",", "") if match else None

    async def tasks(self, split):
        if split not in {"train", "test"}:
            raise ValueError("GSM8K split must be train or test; supply the corresponding pinned JSONL file")
        tasks = []
        for line in self.path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if self.extract(row["answer"]) is None:
                raise ValueError("GSM8K reference is missing original #### answer")
            question = row["question"]
            tasks.append(TaskSpec(id="gsm8k-" + digest(question)[:20], prompt=question + '\nGive the final answer in the format "#### <answer>".', reference=row["answer"], position=len(tasks)))
            if self.limit and len(tasks) >= self.limit:
                break
        return tasks

    async def score(self, task, result, environment):
        answer = self.extract(result.output)
        return Score(float(answer is not None and answer == self.extract(task.reference)), "Original GSM8K #### extraction and exact match.", {"extracted": answer})


class CounterEnvironment:
    def __init__(self, initial: int):
        self.value = initial

    async def observe(self):
        return {"value": self.value, "actions": {"add": {"amount": "integer"}}}

    async def act(self, name, arguments):
        if name != "add" or set(arguments) != {"amount"} or type(arguments["amount"]) is not int:
            raise ValueError("add requires exactly one integer amount")
        self.value += arguments["amount"]
        return {"value": self.value}

    async def snapshot(self):
        return {"value": self.value}

    async def restore(self, snapshot):
        if set(snapshot) != {"value"} or type(snapshot["value"]) is not int:
            raise ValueError("invalid counter snapshot")
        self.value = snapshot["value"]

    async def close(self):
        pass


class CounterBenchmark:
    version = "1.0"
    protocol = "counter/final-state-exact-v1; mean over scored tasks; report coverage"
    required_inputs = frozenset({"text"})
    required_controls = frozenset({"tools"})
    available_tools = frozenset({"add"})
    retry_safe = True
    allows_state = True
    external_side_effects = False

    def __init__(self, targets: list[int] | None = None, initial: int = 0):
        self.targets = targets if targets is not None else [2, 5]
        if not self.targets or any(type(v) is not int for v in self.targets) or type(initial) is not int:
            raise ValueError("counter initial and targets must be integers and targets nonempty")
        self.initial = initial

    async def tasks(self, split):
        if split != "evaluation":
            raise ValueError("counter supports evaluation split")
        return [TaskSpec(id=f"counter-{i}", prompt=f"Use add to change the counter from {self.initial} to {target}, then finish.", reference=target, environment={"initial": self.initial}, position=i) for i, target in enumerate(self.targets)]

    async def environment(self, task, workdir):
        return CounterEnvironment(task.environment["initial"])

    async def score(self, task, result, environment):
        return Score(float(environment["value"] == task.reference), "Checked environment final state, independent of agent answer.", {"final_value": environment["value"]})

    aggregate = JsonlBenchmark.aggregate
