"""Protocol integration uses official components and synthetic data, never downloads."""
import importlib

import pytest
from tests.conftest import write_experiment
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, choice, scorer
from inspect_ai.solver import generate, multiple_choice, solver

from agentexp.benchmarks import scorer_spec
from agentexp.config import ConfigurationError, ScoreConfig, load_manifest
from agentexp.metrics import primary_metric
from agentexp.reporter import build_report
from agentexp.runner import prepare, run_experiment
from agentexp.benchmarks import resolve_benchmark
from agentexp.benchmarks.inspect import discover
from agentexp.benchmarks.inspect import freeze_task
from agentexp.storage import read_json

pytest.importorskip("inspect_evals")

def upstream_manifest(make_manifest, reference, **kwargs):
    path, config = make_manifest(repetitions=1, **kwargs)
    config["matrix"]["benchmarks"] = [reference]
    write_experiment(path, config)
    return path, config


def test_discovery_and_reference_are_not_local_registration():
    entries = discover()
    assert {"mmlu_0_shot", "ifeval", "gsm8k", "swe_bench"} <= entries.keys()
    assert all(x["compatibility"] == "not_checked" for x in entries.values())
    a = resolve_benchmark("mmlu_0_shot")
    assert a["name"] == a["params"]["source"] == "mmlu_0_shot"
    with pytest.raises(ConfigurationError, match="without a source prefix"):
        resolve_benchmark("inspect_evals/mmlu_0_shot")
    with pytest.raises(ConfigurationError):
        resolve_benchmark("inspect_evals/../mmlu")


def test_gpqa_native_epochs_frozen_and_experiment_repetitions(make_manifest, monkeypatch):
    from agentexp.benchmarks.inspect import restore_task
    from inspect_ai.log import read_eval_log
    mod = importlib.import_module("inspect_evals.gpqa.gpqa")
    monkeypatch.setattr(mod, "get_gpqa_diamond_dataset", lambda **kw: MemoryDataset([
        Sample(id="gpqa-one", input="Choose four", choices=["3", "4", "5", "6"], target="B")]))
    path, config = upstream_manifest(make_manifest, "gpqa_diamond", params={"answer": "ANSWER: B"})
    config["execution"]["repetitions"] = 2
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    frozen = read_json(next((run / "datasets").glob("*.json")))
    assert frozen["task_restore"]["epochs"] == 4
    assert restore_task(frozen).epochs == 4
    log = read_eval_log(next(run.rglob("*.eval")))
    assert len(log.samples) == 2 and {s.epoch for s in log.samples} == {1, 2}
    assert all(s.scores["choice"].value == "C" for s in log.samples)
    protocol = next(iter(read_json(run / "manifest.lock.json")["variants"]["v0--model"]["benchmarks"].values()))["protocol"]
    assert protocol["repetitions"] == {"benchmark": 4, "experiment": 2, "effective": 2, "policy": "experiment_overrides_task"}


def test_custom_epoch_reducers_are_not_silently_discarded():
    from inspect_ai import Epochs
    with pytest.raises(ConfigurationError, match="custom epoch reducers"):
        freeze_task(Task(solver=generate(), epochs=Epochs(3, "max")))


def test_gsm8k_freeze_no_reload_and_real_agent(make_manifest, endpoint, monkeypatch):
    import agentexp.benchmarks as benchmarks
    native_read, reads = benchmarks.read_json, []
    def read(path):
        reads.append(path)
        return native_read(path)
    monkeypatch.setattr(benchmarks, "read_json", read)
    url, calls = endpoint
    mod = importlib.import_module("inspect_evals.gsm8k.gsm8k")
    loads = []
    def dataset(**kw):
        loads.append(kw)
        return MemoryDataset([Sample(id="one", input="What is 40 + 2?", target="42")])
    monkeypatch.setattr(mod, "hf_dataset", dataset)
    path, config = upstream_manifest(make_manifest, "gsm8k", agent="agentexp.agents.react:create_agent", base_url=url)
    config["benchmark_overrides"] = {"gsm8k": {"params": {"fewshot": 0}}}
    config["execution"]["timeout_seconds_per_task"] = None
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    assert len(loads) == 1  # only preparation loads upstream data; execution restores
    assert len(reads) == 1  # Binding the Agent must not reread the restored dataset.
    assert len(calls) == 1
    assert "ANSWER:" in str(calls[0]["messages"])
    table = build_report([run])["tables"][0]
    assert table["rows"][0]["success"] is True
    assert len(table["official_metrics"]) == 2
    lock = read_json(run / "manifest.lock.json")
    assert lock["benchmarks"]


def test_choice_postprocessing_survives_delegation(make_manifest, monkeypatch):
    def native(*args):
        return Task(dataset=MemoryDataset([Sample(id="mc", input="2+2?", choices=["3", "4"], target="B")]),
                    solver=multiple_choice(), scorer=choice())
    monkeypatch.setattr("agentexp.benchmarks.inspect.load_task", native)
    path, _ = upstream_manifest(make_manifest, "mmlu_0_shot", params={"answer": "ANSWER: B"})
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    row = build_report([run])["tables"][0]["rows"][0]
    assert row["success"] is True and row["score"]["answer"] == "B"


def test_ifeval_function_returning_dict_is_not_filtered():
    from inspect_evals.ifeval.ifeval import if_metric
    @scorer(metrics=[if_metric()])
    def structured():
        async def score(state, target):
            return Score(value={})
        return score
    task = Task(scorer=structured(), metadata={"agentexp": {"success_values": [], "failure_values": []}})
    spec = scorer_spec(task, ScoreConfig(scorer="structured", metric="if_metric", path=["final_acc"]))
    value = {"prompt_level_strict": True, "prompt_level_loose": True, "inst_level_strict": 2,
             "inst_level_loose": 2, "num_instructions": 2}
    rows = [{"sample_id": "one", "score": Score(value=value).model_dump()}]
    assert primary_metric(rows, spec, 1)["value"] == 1
    all_result = primary_metric(rows, {**spec, "path": []}, 1)
    assert len(all_result["raw_value"]) == 10


def test_unsupported_solver_cannot_run_original_agent():
    @solver
    def bypass():
        async def solve(state, generate):
            raise AssertionError("Must never run")
        return solve
    with pytest.raises(ConfigurationError, match="Solver protocol"):
        freeze_task(Task(solver=bypass()))


@pytest.mark.parametrize("calls", [0, 2])
async def test_delegation_rejects_missing_or_repeated_generation(monkeypatch, calls):
    from agentexp.agents.base import delegated_agent_solver
    actual = []
    async def bound(state, generate):
        actual.append(state)
        return state
    monkeypatch.setattr("agentexp.agents.base.agent_solver", lambda *a: bound)
    async def original(state, generate):
        for _ in range(calls):
            state = await generate(state)
        return state
    wrapped = delegated_agent_solver(original, "unused", {}, {}, {"generation": {}})
    with pytest.raises(ConfigurationError):
        await wrapped(object(), None)
    assert len(actual) == min(calls, 1)


def test_task_early_stopping_is_not_silently_discarded():
    task = Task(solver=generate())
    task.early_stopping = object()
    with pytest.raises(ConfigurationError, match="early_stopping"):
        freeze_task(task)


def test_target_and_private_metadata_are_not_given_to_agent(make_manifest, monkeypatch):
    from inspect_ai.scorer import exact
    from tests.plugins import FixtureAgent
    secret = "private-grading-answer-731"
    observed = []
    original = FixtureAgent.run
    async def guarded(self, context):
        assert not hasattr(context, "target") and not hasattr(context, "metadata")
        assert secret not in repr(context.messages) + repr(context.environment)
        observed.append(context.sample_id)
        return await original(self, context)
    monkeypatch.setattr(FixtureAgent, "run", guarded)
    monkeypatch.setattr("agentexp.benchmarks.inspect.load_task", lambda *a:
        Task(dataset=MemoryDataset([Sample(id="private", input="Answer the task", target=secret,
                                          metadata={"answer": secret})]), solver=generate(), scorer=exact()))
    path, _ = upstream_manifest(make_manifest, "gsm8k")
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    assert observed == ["private"]


def test_unscored_completed_is_not_failure(make_manifest, monkeypatch):
    monkeypatch.setattr("agentexp.benchmarks.inspect.load_task", lambda *a:
        Task(dataset=MemoryDataset([Sample(id="submission", input="produce a submission")]), solver=generate(), scorer=None))
    path, _ = upstream_manifest(make_manifest, "ifeval")
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    row = build_report([run])["tables"][0]["rows"][0]
    assert row["status"] == "completed" and row["scoring_status"] == "unscored"
    assert row["score"] is None and row["success"] is None


def test_cap_does_not_silently_limit_arbitrary_agent(make_manifest, monkeypatch):
    monkeypatch.setattr("agentexp.benchmarks.inspect.load_task", lambda *a:
        Task(solver=multiple_choice(max_tokens=5), scorer=choice()))
    path, _ = upstream_manifest(make_manifest, "mmlu_0_shot")
    with pytest.raises(ConfigurationError, match="single_generation"):
        prepare(load_manifest(path))


def test_actual_mmlu_preserves_task_config_and_call_cap(make_manifest, endpoint, monkeypatch):
    url, calls = endpoint
    mod = importlib.import_module("inspect_evals.mmlu.mmlu")
    monkeypatch.setattr(mod, "get_mmlu_dataset", lambda *a, **kw:
        MemoryDataset([Sample(id="one", input="2+2?", choices=["3", "4"], target="B")]))
    path, config = upstream_manifest(make_manifest, "mmlu_0_shot", agent="agentexp.agents.react:create_agent", base_url=url)
    config["execution"]["timeout_seconds_per_task"] = None
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    assert calls[0]["max_tokens"] == 16
    assert "A) 3" in str(calls[0]["messages"]) and "B) 4" in str(calls[0]["messages"])
    assert build_report([run])["tables"][0]["rows"][0]["success"] is False
    config["generation"] = {"temperature": 0.5}
    write_experiment(path, config)
    with pytest.raises(ConfigurationError, match="generation constraint"):
        prepare(load_manifest(path))


def test_metric_mapping_and_task_override():
    from inspect_ai.scorer import mean, stderr
    @scorer(metrics={"a": [mean()], "b": [mean()]})
    def mapped():
        async def score(state, target):
            return Score(value={"a": 1, "b": 0})
        return score
    task = Task(scorer=mapped(), metadata={"agentexp": {}})
    spec = scorer_spec(task, ScoreConfig(scorer="mapped", metric="mean", input_key="b"))
    assert len(spec["all_metrics"]) == 2
    assert primary_metric([{"sample_id":"one", "score": Score(value={"a": 1, "b": 0}).model_dump()}],spec,1)["value"] == 0
    task.metrics = [stderr()]
    override = scorer_spec(task, None)
    assert override["metric"].endswith("/stderr")


def test_repeated_scorer_instances_keep_distinct_log_names():
    from inspect_ai.scorer import exact
    task = Task(scorer=[exact(), exact()], metadata={"agentexp": {}})
    spec = scorer_spec(task, ScoreConfig(scorer="exact1", metric="mean"))
    rows = [{"sample_id": "one", "scores": {"exact": {"value": "I"}, "exact1": {"value": "C"}}}]
    assert primary_metric(rows, spec, 1)["value"] == 1
    assert len(spec["all_metrics"]) == 4


def test_structured_metric_full_run(make_manifest, monkeypatch):
    from tests.upstream_plugins import instruction_scores
    monkeypatch.setattr("agentexp.benchmarks.inspect.load_task", lambda *a:
        Task(dataset=MemoryDataset([Sample(id="instructions", input="Return 42")]),
             solver=generate(), scorer=instruction_scores()))
    path, config = upstream_manifest(make_manifest, "ifeval")
    config["benchmark_overrides"] = {"ifeval": {"primary": {"scorer": "instruction_scores", "metric": "if_metric", "path": ["final_acc"]}}}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    table = build_report([run])["tables"][0]
    assert table["metrics"]["primary"]["value"] == 1
    assert len(table["official_metrics"][0]["result"]["value"]) == 10
    assert table["rows"][0]["scoring_status"] == "scored"
    assert table["rows"][0]["success"] is None  # never infer binary success from a dictionary


def test_upstream_restart_keeps_completed_epochs(make_manifest, endpoint, monkeypatch):
    import subprocess
    import sys
    import time
    from agentexp.storage import atomic_json
    # Simulate a previous source Agent adding its checkout metadata to sys.path.
    # A fresh resume process must not interpret this as an installed dependency.
    source = make_manifest()[0].parent / "previous-agent"
    metadata = source / "source_agent-1.0.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: source-agent\nVersion: 1.0\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(source))
    url, requests = endpoint
    module = importlib.import_module("inspect_evals.gsm8k.gsm8k")
    monkeypatch.setattr(module, "hf_dataset", lambda **kw: MemoryDataset([
        Sample(id="one",input="answer",target="42"), Sample(id="two",input="wait_once",target="42")]))
    path, config = upstream_manifest(make_manifest, "gsm8k", agent="agentexp.agents.react:create_agent",base_url=url)
    config["benchmark_overrides"] = {"gsm8k": {"params": {"fewshot":0}}}
    config["execution"].update(repetitions=2,concurrency=1,timeout_seconds_per_task=None)
    write_experiment(path, config)
    plan, data = prepare(load_manifest(path))
    plan["source"] = str(path)
    run = path.parent / "frozen-run"
    for name, value in data.items():
        atomic_json(run / "datasets" / f"{name}.json",value)
    atomic_json(run / "manifest.lock.json",plan)
    atomic_json(run / "run.json",{"schema_version":1,"run_id":run.name,"source":str(path),"created_at":time.time(),
        "ended":False,"resume_count":0,"units":[{"variant":"v0--model","benchmark":next(iter(data)),"status":"not_started",
        "ended":False,"logs":[],"segments":[]}]})
    command=[sys.executable,"-X","utf8","-m","agentexp","resume",str(run)]
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        deadline=time.monotonic()+60
        while len(requests)<2 and process.poll() is None and time.monotonic()<deadline:
            time.sleep(.05)
        assert len(requests)==2, process.communicate(timeout=10)
        process.kill()
        process.communicate(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=10)
    result=subprocess.run(command,capture_output=True,text=True,encoding="utf-8",timeout=60)
    assert result.returncode==0,(result.stderr,read_json(run / "run.json"))
    table=build_report([run])["tables"][0]
    assert table["counts"]["completed"]==4
    assert len(requests)==5  # four rounds plus one interrupted request, no repeated completed round
    assert {(r["sample_id"],r["epoch"]) for r in table["rows"]}=={("one",1),("one",2),("two",1),("two",2)}


@pytest.mark.parametrize("fewshot", [0, 1])
def test_official_gsm8k_protocol_retained_and_frozen(make_manifest, monkeypatch, fewshot):
    pytest.importorskip("inspect_evals")
    official = importlib.import_module("inspect_evals.gsm8k.gsm8k")
    loads = []

    def dataset(**kwargs):
        loads.append(kwargs["split"])
        return MemoryDataset([Sample(id="math-1", input="What is 17 + 25?", target="42", metadata={"reasoning": "17 plus 25 equals 42"})])

    monkeypatch.setattr(official, "hf_dataset", dataset)
    path, config = make_manifest(params={"answer": "ANSWER: 42"}, repetitions=1)
    config["matrix"]["benchmarks"] = ["gsm8k"]
    config["benchmark_overrides"] = {"gsm8k": {"params": {"fewshot": fewshot}, "primary": {"scorer": "match", "metric": "accuracy"}}}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    assert loads == (["train", "test"] if fewshot else ["test"])  # execution uses only frozen protocol/data
    table = build_report([run])["tables"][0]
    assert table["metrics"]["primary"]["value"] == 1
    assert table["score_spec"]["scorer_params"]["numeric"] is True
    from inspect_ai.log import read_eval_log
    log = read_eval_log(str(next((run / "logs").rglob("*.eval"))))
    messages = log.samples[0].messages
    assert any(official.MATH_PROMPT_TEMPLATE.format(prompt="What is 17 + 25?") == m.text for m in messages)
    assert any(m.role == "system" for m in messages) == bool(fewshot)
