"""Exercise the actual isolated upstream loaders, parser and aggregation."""
import copy
import asyncio
import json
import os
import subprocess

import pytest

from agentexp.benchmarks import resolve_benchmark
from agentexp.benchmarks import evalscope
from agentexp.config import ConfigurationError, load_manifest
from agentexp.runner import run_experiment, resume_experiment, prepare
from agentexp.reporter import build_report
from agentexp.storage import read_json, atomic_json
from tests.conftest import write_experiment, edit_registry


@pytest.fixture(scope="module")
def upstream_samples():
    # Substitute only the external dataset bytes. Prompt construction,
    # image handling and the worker protocol are real upstream components.
    script = '''
import importlib.util, json, sys
from io import BytesIO
from PIL import Image
from evalscope.api.dataset import DatasetDict, build_dataset_from_records
from evalscope.benchmarks.mmmu_pro.mmmu_pro_adapter import MMMUPROAdapter
spec=importlib.util.spec_from_file_location('component_worker', sys.argv[1])
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
def picture(color):
    output=BytesIO()
    Image.new('RGB',(8,8),color).save(output,format='PNG')
    return {'bytes':output.getvalue(),'path':None}
record={'id':'test:Math:1','question':'Compare <image 2> with <image 1>.',
        'options':"['red', 'blue', 'green', 'white']",'answer':'B', 'subject':'Math',
        'explanation':'PRIVATE_REFERENCE', 'image_1':picture('red'),
        'image_2':picture('blue'),'image':picture('white')}
def load(self):
    dataset=build_dataset_from_records(records=[record],sample_fields=self.record_to_sample,name='test',limit=1,repeats=1,location='fixture',shuffle=False,seed=0)
    return DatasetDict({'Math':dataset}),None
MMMUPROAdapter.load=load
result={}
for setting in ['standard (4 options)','standard (10 options)','vision']:
    result[setting]=worker.dispatch({'action':'prepare','source':'mmmu_pro','limit':1,
                                    'params':{'extra_params':{'dataset_format':setting}}})
print(json.dumps(result))
'''
    result = subprocess.run([evalscope.default_python(), "-X", "utf8", "-c", script, str(evalscope.WORKER)],
                            capture_output=True, text=True, encoding="utf-8", timeout=90)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("setting", ["standard (4 options)", "standard (10 options)", "vision"])
def test_upstream_multimodal_protocol_score_report_and_resume(make_manifest, monkeypatch, upstream_samples, setting):
    from tests.plugins import FixtureAgent
    original_run = FixtureAgent.run
    seen = []
    async def guarded(self, context):
        assert not hasattr(context, "target") and not hasattr(context, "metadata")
        assert "PRIVATE_REFERENCE" not in repr(context.messages) + repr(context.environment)
        seen.append(context.sample_id)
        return await original_run(self, context)
    monkeypatch.setattr(FixtureAgent, "run", guarded)
    native_call, loads, aggregates = evalscope.call, [], []
    def call(python, action, **request):
        if action == "prepare":
            loads.append(request)
            return copy.deepcopy(upstream_samples[setting])
        if action == "aggregate":
            aggregates.append(request)
        return native_call(python, action, **request)
    monkeypatch.setattr(evalscope, "call", call)
    repetitions = 2 if setting == "standard (10 options)" else 1
    path, config = make_manifest(params={"answer": "ANSWER: B"}, repetitions=repetitions)
    config["execution"]["timeout_seconds_per_task"] = None
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"]["modalities"] = ["text", "image"]
    config["matrix"]["benchmarks"] = ["mmmu_pro"]
    config["benchmark_overrides"] = {"mmmu_pro": {
        "params": {"extra_params": {"dataset_format": setting}},
        "primary": {"scorer": "evalscope_score", "metric": "evalscope_metrics", "path": ["accuracy"]}}}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    before = len(aggregates)
    table = build_report([run])["tables"][0]
    assert len(aggregates) == before + 1  # Primary, official output and assistance use one worker result.
    assert table["metrics"]["primary"]["value"] == 1
    assert table["rows"][0]["success"] is True
    frozen = read_json(run / "datasets/mmmu_pro.json")
    parts = frozen["samples"][0]["input"][0]["content"]
    images = [p["image"] for p in parts if p["type"] == "image"]
    assert len(images) == (1 if setting == "vision" else 2)
    assert all(i.startswith("data:image/") for i in images)
    assert len(loads) == 1 and seen == ["test:Math:1"] * repetitions
    index = read_json(run / "run.json")
    index.update(ended=False)
    index.pop("owner", None)
    index["units"][0].update(status="running", ended=False)
    atomic_json(run / "run.json", index)
    assert resume_experiment(run)[1] == 0
    assert len(loads) == 1 and seen == ["test:Math:1"] * repetitions


def test_source_precedence_and_no_failure_fallback(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("agentexp.benchmarks.inspect.discover", lambda: {"shared": {}})
    calls = []
    def catalog(python):
        calls.append(python)
        return {"version": "1.12.0", "benchmarks": ["shared", "external"]}
    monkeypatch.setattr(evalscope, "discover", catalog)
    registry = {"custom": {n: {"factory": "tests.plugins:task"} for n in ["shared", "external", "own"]}}
    assert resolve_benchmark("shared", registry)["factory"].endswith("inspect:upstream_task")
    assert not calls
    assert resolve_benchmark("external", registry)["factory"].endswith("evalscope:upstream_task")
    assert resolve_benchmark("own", registry)["factory"] == "tests.plugins:task"
    import yaml
    from agentexp.cli import main
    (tmp_path / "benchmarks.yaml").write_text(yaml.safe_dump(registry), encoding="utf-8")
    monkeypatch.setattr("agentexp.config.default_registry_directory", lambda: tmp_path)
    assert main(["benchmarks"]) == 0
    listed = {fields[0]: fields[1] for line in capsys.readouterr().out.splitlines() if (fields := line.split("\t"))}
    assert listed == {"shared": "inspect_evals", "external": "evalscope", "own": "custom"}
    with pytest.raises(ConfigurationError, match="absent"):
        resolve_benchmark("missing", registry)
    def unavailable(python):
        raise ConfigurationError("Environment unavailable")
    monkeypatch.setattr(evalscope, "discover", unavailable)
    with pytest.raises(ConfigurationError, match="Environment unavailable"):
        resolve_benchmark("own", registry)


def test_two_agents_share_identical_upstream_questions(make_manifest, monkeypatch, upstream_samples):
    native_call, loads = evalscope.call, []
    def call(python, action, **request):
        if action != "prepare":
            return native_call(python, action, **request)
        rows = copy.deepcopy(upstream_samples["standard (4 options)"])
        loads.append(request)
        for row in rows:
            for message in row["input"]:
                message["id"] = f"upstream-generated-id-{len(loads)}"
        return rows
    monkeypatch.setattr(evalscope, "call", call)
    path, config = make_manifest(variants=2)
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"]["modalities"] = ["text", "image"]
    config["matrix"]["benchmarks"] = ["mmmu_pro"]
    config["benchmark_overrides"] = {"mmmu_pro": {"params": {"extra_params": {"dataset_format": "standard (4 options)"}}}}
    write_experiment(path, config)
    plan, datasets = prepare(load_manifest(path))
    assert len(loads) == 1
    assert len(plan["variants"]) == 2
    assert len(datasets["mmmu_pro"]["samples"]) == 1


def test_unsupported_protocol_is_not_run_or_replaced():
    with pytest.raises(ConfigurationError, match="bridge"):
        evalscope.call(evalscope.default_python(), "describe", source="tau2_bench", params={})


def test_native_ner_micro_aggregation_preserves_score_metadata():
    from inspect_ai.scorer import SampleScore, Score
    python = evalscope.default_python()
    description = evalscope.call(python, "describe", source="conll2003", params={})
    samples = []
    for index, (truth, prediction, value) in enumerate([
        (["B-PER"], ["B-PER"], 1.0),
        (["B-PER"] * 9, ["O"] * 9, 0.0),
    ]):
        native = {"value": {"f1": value}, "metadata": {"y_true": truth, "y_pred": prediction}}
        samples.append(SampleScore(sample_id=index, score=Score(value=native["value"],
            metadata={"evalscope_score": native})))
    metric = evalscope.evalscope_metrics(python, "conll2003", {}, description["versions"])
    result = metric(samples)
    assert result["f1"] == pytest.approx(2 / 11)  # The macro mean would incorrectly be 0.5.


def test_native_pass_at_k_receives_all_rounds_and_planned_positions():
    from inspect_ai.scorer import Score, SampleScore
    python = evalscope.default_python()
    description = evalscope.call(python, 'describe', source='mbpp_plus', params={})
    rounds = [Score(value={'acc': i == 1}, metadata={'evalscope_epoch': i}) for i in range(1, 6)]
    reduced = evalscope.evalscope_rounds()(list(reversed(rounds)))
    result = evalscope.evalscope_metrics(python, 'mbpp_plus', {}, description['versions'])(
        [SampleScore(sample_id='one', score=reduced)])
    assert result['accuracy'] == .2
    assert result['accuracy:{"k":1}'] == pytest.approx(.2)
    assert result['accuracy:{"k":2}'] == pytest.approx(.4)
    assert result['accuracy:{"k":5}'] == 1


def test_lifelong_image_tool_is_required(make_manifest, upstream_samples):
    from tests.test_lifelong_adapter import SOURCE
    raw = upstream_samples["vision"][0]
    path, config = make_manifest(agent="agentexp.agents.lifelong_react:create_agent", params={"source_path": SOURCE},
                                 samples=[{"id": "image", "input": raw["input"], "target": raw["target"]}])
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"].update(context_window=32768, modalities=["text", "image"])
    config["agent_overrides"] = {"v0": {"tools": {"factory": "agentexp.agents.lifelong_react:tools", "params": {"source_path": SOURCE}}}}
    write_experiment(path, config)
    with pytest.raises(ConfigurationError, match="analyze_image"):
        prepare(load_manifest(path))


def test_official_sandbox_scores_reject_infrastructure_failures():
    script = '''
import importlib.util,json,sys
spec=importlib.util.spec_from_file_location('component_worker',sys.argv[1])
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
out=[]
for source in ('deep_swe','terminal_bench_v2_1'):
    for reward,exception in [(0,None),(1,None),(0,'AgentTimeoutError'),(0,'EnvironmentError'),(.5,None),(None,None)]:
        result={'verifier_result':{'rewards':{'reward':reward,'pass_fraction':.7}}}
        if exception:result['exception_info']={'exception_type':exception}
        try:
            score=worker.dispatch({'action':'score','source':source,'params':{},'sample':{'id':0,'input':'Task','target':'','metadata':{}},'answer':'','result':result})
            out.append(score['value'])
        except (ValueError, RuntimeError):
            out.append('error')
print(json.dumps(out))
'''
    result = subprocess.run([evalscope.default_python(), "-X", "utf8", "-c", script, str(evalscope.WORKER)],
                            capture_output=True, text=True, encoding="utf-8", timeout=90)
    assert result.returncode == 0, result.stderr
    values = json.loads(result.stdout)
    assert [list(v.values()) for v in values[:3]] == [[0], [1], [0]]
    assert values[3:6] == ["error"] * 3
    assert [list(v.values()) for v in values[6:8]] == [[0], [1]]
    assert values[8:] == ["error"] * 4  # EvalScope Terminal-Bench rejects exception_info, including timeouts.


@pytest.mark.parametrize('name', ['multi_if', 'omni_doc_bench_v1_6'])
def test_unsupported_multiturn_and_host_code_fail_before_loading_data(name):
    with pytest.raises(ConfigurationError, match='protocol bridge|scoring sandbox bridge'):
        evalscope.call(evalscope.default_python(), 'describe', source=name, params={})


@pytest.mark.parametrize('stop_fails', [False, True])
async def test_cancelled_code_scoring_kills_worker_and_cleans_owned_sandbox(monkeypatch, stop_fails):
    started = asyncio.Event()
    cleanup = []
    class Process:
        returncode = None
        async def communicate(self, data):
            self.request = json.loads(data)
            started.set()
            await asyncio.Future()
        def kill(self):
            self.returncode = -1
        async def wait(self):
            return self.returncode
    process = Process()
    async def spawn(*args, **kwargs):
        return process
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    monkeypatch.setattr(evalscope, 'process_identity', lambda p: {'pid': 123, 'created_at': 456})
    def stop(identity):
        assert identity == {'pid': 123, 'created_at': 456}
        process.kill()
        if stop_fails:
            raise evalscope.CleanupError('Termination could not be confirmed')
    monkeypatch.setattr(evalscope, 'stop_process', stop)
    monkeypatch.setattr(evalscope, 'call', lambda *args, **kwargs: cleanup.append((args, kwargs)))
    operation = asyncio.create_task(evalscope.call_async(evalscope.default_python(), 'score', code_sandbox={'config': {}}))
    await started.wait()
    operation.cancel()
    with pytest.raises(evalscope.CleanupError if stop_fails else asyncio.CancelledError):
        await operation
    assert process.returncode == -1
    assert cleanup == [((evalscope.default_python(), 'cleanup_code_sandbox'), {'owner': process.request['owner']})]


@pytest.mark.skipif(os.environ.get('AGENTEXP_TEST_DOCKER') != '1', reason='Explicit Docker integration check')
async def test_native_evalscope_code_results_and_image_pinning():
    python = evalscope.default_python()
    recipe = evalscope.call(python, 'prepare_code_sandbox', source='mbpp_plus', params={})
    assert recipe['config']['image'].startswith('sha256:')
    assert not recipe['config']['network_enabled'] and not recipe['config']['volumes']
    sample = {'id': 0, 'input': 'Return one.', 'target': 'def f(): return 1',
              'metadata': {'task_id': 0, 'test_list': ['assert f() == 1']}}
    values = []
    for answer in ['def f():\n    return 1', 'def f():\n    return 0', 'def f():\n    while True: pass']:
        score = await evalscope.call_async(python, 'score', source='mbpp_plus', params={'review_timeout': 1},
                                           sample=sample, answer=answer, code_sandbox=recipe)
        values.append(score['value']['acc'])
        if 'while True' in answer:
            assert score['metadata']['execution_result']['status'] == 'timeout'
    assert values == [True, False, False]
    broken = copy.deepcopy(recipe)
    broken['config']['image'] = 'sha256:' + '0' * 64
    with pytest.raises(ConfigurationError, match='ImageNotFound|No such image'):
        await evalscope.call_async(python, 'score', source='mbpp_plus', params={},
                                   sample=sample, answer='def f(): return 1', code_sandbox=broken)
