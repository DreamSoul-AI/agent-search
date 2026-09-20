"""Public plugin contracts, independent of Inspect and DreamArk.

Plugins are trusted Python code, not a security sandbox. Agents receive TaskInput,
never TaskSpec.reference. Mutable state must be JSON serializable and returned
explicitly; only confirmed successful executions commit it to a sequence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

JSON = dict[str, Any]


@dataclass(frozen=True)
class Capabilities:
    controls: frozenset[str] = frozenset()
    evidence: frozenset[str] = frozenset({"runtime", "human_intervention"})
    inputs: frozenset[str] = frozenset({"text"})
    state: bool = False
    # Local termination is not proof that remote side effects have stopped.
    external_side_effects: bool = True
    checkpoint: bool = False
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskInput:
    id: str
    prompt: str
    assets: JSON = field(default_factory=dict)


@dataclass(frozen=True)
class TaskSpec:
    id: str
    prompt: str
    reference: Any = None
    assets: JSON = field(default_factory=dict)
    environment: JSON = field(default_factory=dict)
    sequence: str = "default"
    position: int = 0

    def public(self) -> TaskInput:
        return TaskInput(self.id, self.prompt, self.assets)


@dataclass
class AgentResult:
    output: str
    state: JSON = field(default_factory=dict)


@dataclass(frozen=True)
class Score:
    value: float | None
    explanation: str = ""
    details: JSON = field(default_factory=dict)


class EnvironmentView(Protocol):
    async def observe(self) -> JSON: ...
    async def act(self, name: str, arguments: JSON) -> Any: ...


class Environment(EnvironmentView, Protocol):
    async def snapshot(self) -> JSON: ...
    async def close(self) -> None: ...


class Context(Protocol):
    task: TaskInput
    state: JSON
    model: JSON
    tools: JSON
    budget: JSON
    workdir: Path
    environment: EnvironmentView

    async def generate(self, messages: list[JSON], *, owner: str = "agent") -> str: ...
    async def complete(self, messages: list[JSON], tools: list[JSON] | None = None, *, owner: str = "agent") -> JSON: ...
    async def act(self, name: str, arguments: JSON) -> Any: ...
    async def ask_human(self, request_id: str, prompt: str, *, category: str = "hint") -> str: ...
    def emit(self, kind: str, data: JSON, *, source: str = "agent") -> None: ...
    def checkpoint(self, state: JSON) -> None: ...
    def cancelled(self) -> bool: ...


class Agent(Protocol):
    version: str
    capabilities: Capabilities
    async def run(self, context: Context) -> AgentResult: ...


class Benchmark(Protocol):
    version: str
    protocol: str
    required_inputs: frozenset[str]
    required_controls: frozenset[str]
    # Infrastructure retries must be explicitly permitted by the benchmark.
    retry_safe: bool
    allows_state: bool
    async def tasks(self, split: str) -> list[TaskSpec]: ...
    async def environment(self, task: TaskSpec, workdir: Path) -> Environment: ...
    async def score(self, task: TaskSpec, result: AgentResult, environment: JSON, *, context: Context | None = None) -> Score:
        """Optional context keyword provides recorded judge calls; legacy three-argument scorers also work."""
        ...
    def aggregate(self, trials: list[JSON]) -> JSON:
        """Optional official aggregate; receives scored and unscored trial evidence."""
        ...


@dataclass(frozen=True)
class MetricSpec:
    name: str
    version: str
    requires: frozenset[str]
    unit: str
    direction: str = "lower"
    aggregation: str = "sum"
    level: str = "trial"
    output_type: str = "number"
    missing: str = "unavailable"


class Metric(Protocol):
    spec: MetricSpec
    def compute(self, evidence: JSON) -> JSON:
        """Return {value, status: available|partial|unavailable, reason?, ...}."""
        ...


class InfrastructureError(RuntimeError):
    """A retryable failure, only when agent and benchmark both permit replay."""


class HumanRequired(Exception):
    def __init__(self, request_id: str):
        super().__init__(request_id)
        self.request_id = request_id


class BudgetExceeded(RuntimeError):
    pass


EventWriter = Callable[[str, JSON], None]
