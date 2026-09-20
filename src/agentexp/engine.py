"""Inspect execution adapter. Each worker owns one attempt and one Inspect run.

The ledger, rather than Inspect's aggregate sample usage, is the authoritative
source for framework usage metrics. This prevents importing the same call twice.
"""
from __future__ import annotations

import copy
import inspect
import json
import time
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from typing import Any

from inspect_ai import Task, eval_async
from inspect_ai.dataset import Sample
from inspect_ai.hooks import Hooks, hooks
from inspect_ai.model import (
    ChatMessageAssistant, ChatMessageSystem, ChatMessageTool, ChatMessageUser,
    GenerateConfig, ModelOutput, get_model,
)
from inspect_ai.scorer import Score as InspectScore, scorer
from inspect_ai.solver import solver
from inspect_ai.tool import ToolCall, ToolInfo

from . import plugins
from .contracts import AgentResult, BudgetExceeded, HumanRequired, InfrastructureError, TaskSpec
from .storage import Store, canonical, identity


_active_attempt: ContextVar[tuple[Store, str] | None] = ContextVar("agentexp_attempt", default=None)


@hooks("agentexp_mapping", "Persist Inspect identity before Agent execution")
class _MappingHooks(Hooks):
    async def on_task_start(self, data):
        active = _active_attempt.get()
        if active is not None:
            store, attempt_id = active
            store.update("attempt", attempt_id, inspect_active={"run_id": data.run_id, "eval_id": data.eval_id})

    async def on_sample_start(self, data):
        active = _active_attempt.get()
        if active is not None:
            store, attempt_id = active
            store.update("attempt", attempt_id, inspect_active={"run_id": data.run_id, "eval_id": data.eval_id, "sample_uuid": data.sample_id, "sample_id": data.summary.id, "epoch": data.summary.epoch})


class ForbiddenHuman(RuntimeError):
    pass


def _messages(messages: list[dict]) -> list:
    converted = []
    for message in messages:
        role = message["role"]
        content = message.get("content") or ""
        if role in {"system", "developer"}:
            converted.append(ChatMessageSystem(content=content))
        elif role == "user":
            converted.append(ChatMessageUser(content=content))
        elif role == "assistant":
            calls = []
            for call in message.get("tool_calls") or []:
                function = call.get("function", {})
                name = function if isinstance(function, str) else function["name"]
                arguments = call.get("arguments", {}) if isinstance(function, str) else function.get("arguments", {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                calls.append(ToolCall(id=call["id"], function=name, arguments=arguments))
            converted.append(ChatMessageAssistant(content=content, tool_calls=calls or None))
        elif role == "tool":
            converted.append(ChatMessageTool(content=content, tool_call_id=message.get("tool_call_id"), function=message.get("name", message.get("function"))))
        else:
            raise ValueError(f"unsupported message role: {role}")
    return converted


def _known_usage(store: Store, attempts: list[dict], *, allow_in_flight: bool = False) -> tuple[int, bool]:
    tokens, unknown = 0, False
    for attempt in attempts:
        started, finished = set(), set()
        for event in store.events(attempt["id"]):
            data = event["data"]
            if event["kind"] == "model_call_started":
                started.add(data["call_id"])
            elif event["kind"] == "model_call":
                finished.add(data["call_id"])
                if data.get("usage") is None:
                    unknown = True
                else:
                    tokens += data["usage"]["total_tokens"]
        pending_is_live = allow_in_flight and attempt.get("status") in {"running", "preparation"}
        unknown = unknown or bool(started - finished and not pending_is_live)
    return tokens, unknown


class _VisibleEnvironment:
    def __init__(self, context: "ExecutionContext"):
        self._context = context

    async def observe(self):
        value = await self._context._environment.observe()
        self._context.emit("observation", {"value": value}, source="environment")
        return value

    async def act(self, name, arguments):
        return await self._context.act(name, arguments)

    async def snapshot(self):
        raise RuntimeError("private environment snapshots belong to the benchmark, not Agent input")

    async def close(self):
        raise RuntimeError("environment cleanup is owned by the execution engine")


class ExecutionContext:
    def __init__(self, store, attempt, trial, config, task, environment, workdir, inspect_state, agent, *, phase="agent"):
        self._store, self._attempt, self._trial, self._config = store, attempt, trial, config
        self._environment, self._inspect_state, self._agent = environment, inspect_state, agent
        self._phase = phase
        self.task = task.public()
        self.state = copy.deepcopy(attempt.get("input_state", {}))
        self.model = copy.deepcopy(config["shared"]["model"])
        self.tools = copy.deepcopy(config["shared"]["tools"])
        self.budget = copy.deepcopy(config["execution"]["budget"])
        self.budget["timeout_seconds"] = config["execution"]["timeout_seconds"]
        self.workdir = workdir
        self.environment = _VisibleEnvironment(self)
        self._checkpoint_written = False
        self._tokens, self._usage_unknown = _known_usage(store, store.list("attempt", trial["id"]))
        self._actions = int(bool(attempt.get("previous_attempt") and store.get("attempt", attempt["previous_attempt"]).get("checkpoint_environment_changed")))
        self._allowed_tools = frozenset(config["shared"]["tools"]["allowed"])

    def emit(self, kind, data, *, source="agent"):
        self._store.emit(self._attempt["id"], kind, data, source)

    def cancelled(self):
        return bool(self._store.get("experiment", self._attempt["experiment_id"]).get("cancel_requested"))

    def checkpoint(self, state):
        if self._phase != "agent":
            raise PermissionError("scoring cannot mutate agent checkpoints")
        if not self._agent.capabilities.checkpoint:
            raise ValueError("agent did not declare checkpoint capability")
        canonical(state)  # reject non-JSON state before it can be used for recovery
        self.state = copy.deepcopy(state)
        self._store.update("attempt", self._attempt["id"], checkpoint_state=self.state)
        self._checkpoint_written = True
        self.emit("checkpoint", {"state": self.state}, source="framework")

    async def generate(self, messages, *, owner="agent"):
        return (await self.complete(messages, owner=owner))["content"]

    async def complete(self, messages, tools=None, *, owner="agent"):
        if self._phase == "judge":
            if tools:
                raise PermissionError("scoring model calls cannot invoke task actions")
            owner = "judge"
        elif owner not in {"agent", "state"}:
            raise ValueError("agent model calls can be owned only by agent or state")
        budget = self._config["execution"]["budget"].get("max_tokens_per_trial")
        if budget is not None and (self._usage_unknown or self._tokens >= budget):
            raise BudgetExceeded("token budget exhausted or usage could not be measured")
        total_budget = self._config["execution"]["budget"].get("max_tokens_total")
        if total_budget is not None:
            attempts = [attempt for trial in self._store.list("trial", self._attempt["experiment_id"]) for attempt in self._store.list("attempt", trial["id"])]
            total_tokens, unknown = _known_usage(self._store, attempts, allow_in_flight=True)
            if unknown or total_tokens >= total_budget:
                raise BudgetExceeded("experiment token budget exhausted or usage could not be measured")
        tool_infos = []
        for definition in tools or []:
            definition = definition.get("function", definition)
            if definition["name"] not in self._allowed_tools:
                raise PermissionError(f"tool is not allowed: {definition['name']}")
            tool_infos.append(ToolInfo(name=definition["name"], description=definition.get("description", ""), parameters=definition.get("parameters", {"type": "object", "properties": {}})))
        converted = _messages(messages)
        call_id = identity("call")
        self.emit("model_call_started", {"call_id": call_id, "owner": owner, "model": self.model["id"], "messages": messages, "tools": tools or [], "generation": self.model.get("generation", {})}, source="model")
        started = time.monotonic()
        try:
            output = await get_model().generate(converted, tools=tool_infos, cache=False)
        except BaseException as error:
            self.emit("model_call", {"call_id": call_id, "owner": owner, "model": self.model["id"], "status": "error", "usage": None, "usage_status": "unavailable", "duration_seconds": time.monotonic() - started, "error": type(error).__name__}, source="model")
            raise
        raw_usage = output.usage.model_dump(mode="json") if output.usage is not None else None
        usage = copy.deepcopy(raw_usage)
        if usage is not None:
            # Inspect 0.3.266's input_tokens excludes cache read/write tokens.
            usage["input_tokens"] += (usage.get("input_tokens_cache_read") or 0) + (usage.get("input_tokens_cache_write") or 0)
            self._tokens += usage["total_tokens"]
        else:
            self._usage_unknown = True
        calls = [{"id": call.id, "function": call.function, "arguments": call.arguments} for call in output.message.tool_calls or []]
        fallback = output.fallback.model_dump(mode="json") if output.fallback is not None else None
        result = {"content": output.completion, "tool_calls": calls, "model": output.model, "actual_model": output.model, "fallback": fallback, "usage": usage, "finish_reason": output.choices[0].stop_reason if output.choices else None}
        self.emit("model_call", {"call_id": call_id, "owner": owner, "model": self.model["id"], "actual_model": output.model, "fallback": fallback, "status": "completed", "usage": usage, "raw_usage": raw_usage, "usage_basis": "input_includes_cache", "usage_status": "available" if usage is not None else "unavailable", "duration_seconds": time.monotonic() - started, "output": result}, source="model")
        if fallback is not None and "model" in self._config["requirements"]["controlled_variables"]:
            current = self._store.get("attempt", self._attempt["id"])
            errors = current.get("control_errors", []) + [{"control": "model", "call_id": call_id, "reason": "Inspect reported a model fallback", "fallback": fallback}]
            self._store.update("attempt", self._attempt["id"], conditions_valid=False, control_errors=errors)
        if self._phase == "agent":
            self._inspect_state.messages = converted + [output.message]
            self._inspect_state.output = output
        if budget is not None and self._tokens > budget:
            raise BudgetExceeded("token budget exceeded after provider usage was returned")
        return result

    async def act(self, name, arguments):
        if self._phase != "agent":
            raise PermissionError("scoring cannot mutate the task environment")
        if name not in self._allowed_tools:
            raise PermissionError(f"tool is not allowed: {name}")
        call_id = identity("tool")
        self.emit("tool_call_started", {"call_id": call_id, "name": name, "arguments": arguments}, source="environment")
        started = time.monotonic()
        try:
            result = await self._environment.act(name, arguments)
        except BaseException as error:
            self.emit("tool_call", {"call_id": call_id, "name": name, "status": "error", "error": type(error).__name__, "duration_seconds": time.monotonic() - started}, source="environment")
            raise
        self.emit("tool_call", {"call_id": call_id, "name": name, "status": "completed", "result": result, "duration_seconds": time.monotonic() - started}, source="environment")
        self._actions += 1
        return result

    async def ask_human(self, request_id, prompt, *, category="hint"):
        if self._phase != "agent":
            raise PermissionError("human intervention during scoring is not supported")
        if not request_id or category not in {"approval", "hint", "correction", "takeover", "infrastructure"}:
            raise ValueError("human request requires a stable ID and supported category")
        matches = [item for item in self._store.list("human", self._trial["id"]) if item["request_id"] == request_id]
        policy = self._config["execution"]["human_intervention"]
        if matches:
            request = matches[0]
            if "response" in request and policy != "forbid":
                if request.get("consumed_at") is None:
                    self.emit("human_response", {"request_id": request_id, "trial_id": self._trial["id"], "category": request["category"], "response": request["response"], "requested_at": request["requested_at"], "responded_at": request.get("responded_at"), "actual_seconds": request.get("actual_seconds")}, source="human")
                    self._store.update("human", request["id"], consumed_at=time.time(), status="consumed")
                return request["response"]
        else:
            request = {"id": f"{self._attempt['id']}:{request_id}", "experiment_id": self._attempt["experiment_id"], "trial_id": self._trial["id"], "attempt_id": self._attempt["id"], "request_id": request_id, "prompt": prompt, "category": category, "status": "waiting", "requested_at": time.time()}
            self._store.put("human", request["id"], request, self._trial["id"])
            self.emit("human_request", {"request_id": request_id, "trial_id": self._trial["id"], "prompt": prompt, "category": category}, source="human")
        if policy == "forbid":
            self._store.update("human", request["id"], status="forbidden")
            raise ForbiddenHuman("human intervention is forbidden by this experiment")
        if not self._agent.capabilities.checkpoint or not self._checkpoint_written:
            raise RuntimeError("agent must checkpoint resumable state before asking a human")
        if self._actions and not callable(getattr(self._environment, "restore", None)):
            self._store.update("human", request["id"], status="unresumable")
            raise RuntimeError("environment cannot restore tool effects for a human continuation")
        snapshot = await self._environment.snapshot()
        canonical(snapshot)
        self._store.update("attempt", self._attempt["id"], checkpoint_environment=snapshot, checkpoint_environment_changed=bool(self._actions))
        raise HumanRequired(request_id)


def _error(error: BaseException) -> dict:
    return {"type": type(error).__name__, "message": str(error)}


def _failure_status(error: BaseException) -> str:
    if isinstance(error, HumanRequired):
        return "waiting_human"
    if isinstance(error, ForbiddenHuman):
        return "forbidden_human"
    if isinstance(error, BudgetExceeded):
        return "budget_exceeded"
    if isinstance(error, InfrastructureError):
        return "infra_error"
    return "error"


async def run_attempt(store: Store, attempt_id: str) -> dict:
    attempt = store.get("attempt", attempt_id)
    if attempt["status"] == "completed":
        return attempt
    experiment = store.get("experiment", attempt["experiment_id"])
    trial = store.get("trial", attempt["trial_id"])
    config = experiment["config"]
    task_spec = TaskSpec(**next(task for task in experiment["tasks"] if task["id"] == trial["task_id"]))
    variant = next(v for v in config["variants"] if v["id"] == trial["variant_id"])
    benchmark = plugins.create("benchmarks", config["benchmark"])
    agent = plugins.create("agents", variant["agent"])
    workdir = store.directory(experiment["id"]) / "attempts" / attempt_id
    workdir.mkdir(parents=True, exist_ok=True)
    scoring_only = attempt["status"] in {"executed", "scoring_error"}
    if scoring_only and not attempt.get("cleanup_confirmed"):
        return store.update("attempt", attempt_id, status="unknown", finalized=True, error={"type": "CleanupUnconfirmed", "message": "Stored execution needs environment cleanup reconciliation before rescoring"}, finished_at=time.time())
    environment = None
    stage = "scoring" if scoring_only else "preparation"
    result = AgentResult(**attempt["result"]) if scoring_only else None
    environment_state = attempt.get("final_environment", {})
    phase_started = time.monotonic()
    logs_saved = False
    active_token = _active_attempt.set((store, attempt_id))
    store.update("attempt", attempt_id, status="executed" if scoring_only else "preparation", started_at=attempt.get("started_at", time.time()), finished_at=None, finalized=False, cleanup_confirmed=False)
    store.emit(attempt_id, "scoring_resume" if scoring_only else "attempt_started", {"task_id": task_spec.id, "variant_id": variant["id"]})

    @solver
    def agentexp_solver():
        async def solve(state, generate):
            nonlocal result, environment_state, stage, phase_started
            if not scoring_only:
                # Inspect treats hook failures as warnings. Make this required
                # provenance write fail closed before the agent can act.
                if not store.get("attempt", attempt_id).get("inspect_active", {}).get("sample_uuid"):
                    raise RuntimeError("Inspect identity could not be persisted before execution")
                stage = "agent"
                phase_started = time.monotonic()
                store.update("attempt", attempt_id, status="running")
                context = ExecutionContext(store, attempt, trial, config, task_spec, environment, workdir, state, agent)
                try:
                    result = await agent.run(context)
                    if not isinstance(result, AgentResult):
                        raise TypeError("agent.run must return AgentResult")
                    canonical(asdict(result))
                    environment_state = await environment.snapshot()
                    canonical(environment_state)
                    store.update("attempt", attempt_id, status="executed", result=asdict(result), output_state=result.state, final_environment=environment_state, executed_at=time.time(), agent_seconds=time.monotonic() - phase_started)
                    store.emit(attempt_id, "execution_completed", {"output": result.output})
                except BaseException as error:
                    store.update("attempt", attempt_id, status=_failure_status(error), error=_error(error), agent_seconds=time.monotonic() - phase_started)
                    raise
            state.output = ModelOutput.from_content(config["shared"]["model"]["id"], result.output)
            if not state.messages or state.messages[-1].role != "assistant" or state.messages[-1].text != result.output:
                state.messages.append(state.output.message)
            state.completed = True
            return state
        return solve

    @scorer(metrics=[])
    def agentexp_score():
        async def score(state, target):
            nonlocal stage, phase_started
            stage = "scoring"
            phase_started = time.monotonic()
            store.emit(attempt_id, "scoring_started", {"protocol": experiment["protocol"]})
            try:
                score_parameters = inspect.signature(benchmark.score).parameters
                if "context" in score_parameters:
                    judge_context = ExecutionContext(store, store.get("attempt", attempt_id), trial, config, task_spec, None, workdir, state, agent, phase="judge")
                    official = await benchmark.score(task_spec, result, environment_state, context=judge_context)
                else:
                    official = await benchmark.score(task_spec, result, environment_state)
                score_data = asdict(official)
                canonical(score_data)
                store.update("attempt", attempt_id, score=score_data, scoring_seconds=attempt.get("scoring_seconds", 0) + time.monotonic() - phase_started, status="completed", scored_at=time.time(), error=None)
                store.emit(attempt_id, "scoring_completed", score_data)
                return InspectScore(value=official.value if official.value is not None else "unavailable", answer=result.output, explanation=official.explanation, metadata=official.details)
            except BaseException as error:
                store.update("attempt", attempt_id, status="scoring_error", error=_error(error), scoring_seconds=attempt.get("scoring_seconds", 0) + time.monotonic() - phase_started)
                raise
        return score

    try:
        if not scoring_only:
            environment = await benchmark.environment(task_spec, workdir)
            if attempt.get("previous_attempt"):
                prior = store.get("attempt", attempt["previous_attempt"])
                if prior.get("checkpoint_environment_changed"):
                    restore = getattr(environment, "restore", None)
                    if not callable(restore):
                        raise RuntimeError("environment no longer supports checkpoint restoration")
                    await restore(prior["checkpoint_environment"])
                    store.emit(attempt_id, "environment_restored", {"previous_attempt": prior["id"]}, source="environment")
            store.update("attempt", attempt_id, prepare_seconds=time.monotonic() - phase_started)
            store.emit(attempt_id, "environment_ready", {"initial": await environment.observe()}, source="environment")
        model_config = config["shared"]["model"]
        generation = {"max_retries": 0, "seed": config["execution"]["seed"], **model_config.get("generation", {})}
        api = model_config.get("api", "auto")
        provider_options = {"responses_api": api == "responses"} if api != "auto" else {}
        model = get_model(model_config["id"], base_url=model_config.get("base_url"), config=GenerateConfig(**generation), memoize=False, **provider_options)
        inspect_task = Task(dataset=[Sample(id=task_spec.id, input=task_spec.prompt, target="", metadata={"experiment_id": experiment["id"], "trial_id": trial["id"], "attempt_id": attempt_id})], solver=agentexp_solver(), scorer=agentexp_score(), name="agentexp_attempt", version="1", metadata={"framework": "agentexp", "experiment_id": experiment["id"], "trial_id": trial["id"], "attempt_id": attempt_id})
        logs = await eval_async(inspect_task, model=model, log_dir=str(workdir / "inspect"), log_samples=True, log_buffer=1, log_realtime=True, log_model_api=False, max_samples=1, max_tasks=1, retry_on_error=0, score_on_error=False, ctl_server=False, fail_on_error=True)
        mappings = list(attempt.get("inspect_runs", []))
        for log in logs:
            for sample in log.samples or []:
                mappings.append({"log": log.location, "run_id": log.eval.run_id, "eval_id": log.eval.eval_id, "sample_id": sample.id, "sample_uuid": sample.uuid, "epoch": sample.epoch, "status": log.status, "scoring_only": scoring_only})
            if not log.samples:
                mappings.append({"log": log.location, "run_id": log.eval.run_id, "eval_id": log.eval.eval_id, "status": log.status, "scoring_only": scoring_only})
            current = store.get("attempt", attempt_id)
            if log.status != "success" and current["status"] in {"running", "preparation", "executed"}:
                store.update("attempt", attempt_id, status="scoring_error" if current.get("result") else "error", error=log.error.model_dump(mode="json") if log.error else {"type": "InspectExecutionError", "message": f"Inspect returned {log.status}"})
        store.update("attempt", attempt_id, inspect_runs=mappings)
        logs_saved = True
    except BaseException as error:
        current = store.get("attempt", attempt_id)
        if current["status"] in {"preparation", "running", "executed"}:
            store.update("attempt", attempt_id, status="scoring_error" if current.get("result") else _failure_status(error), error=_error(error))
        store.emit(attempt_id, "engine_error", {"stage": stage, **_error(error)})
        if not isinstance(error, Exception):
            raise
    finally:
        if not logs_saved and store.get("attempt", attempt_id)["status"] == "completed":
            store.update("attempt", attempt_id, status="unknown", error={"type": "InspectLogIncomplete", "message": "Scoring completed but Inspect log finalization was not confirmed"})
        cleanup_confirmed = bool(attempt.get("cleanup_confirmed")) if scoring_only else environment is None
        if environment is not None:
            cleanup_start = time.monotonic()
            try:
                await environment.close()
                store.emit(attempt_id, "environment_closed", {}, source="environment")
                store.update("attempt", attempt_id, cleanup_seconds=time.monotonic() - cleanup_start)
                cleanup_confirmed = True
            except BaseException as error:
                store.update("attempt", attempt_id, cleanup_error=_error(error), status="unknown")
                store.emit(attempt_id, "cleanup_error", _error(error), source="environment")
        store.update("attempt", attempt_id, finished_at=time.time(), finalized=True, cleanup_confirmed=cleanup_confirmed)
        _active_attempt.reset(active_token)
    return store.get("attempt", attempt_id)
