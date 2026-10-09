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


def test_variants_share_one_native_selection_without_reloading(make_manifest, monkeypatch):
    from inspect_ai.scorer import exact
    from agentexp.benchmarks import read_frozen_dataset
    calls = []
    def randomized_task(*args):
        calls.append(None)
        return Task(dataset=MemoryDataset([Sample(id=f'draw-{len(calls)}', input='Question', target='42')]),
                    solver=generate(), scorer=exact())
    monkeypatch.setattr('agentexp.benchmarks.inspect.load_task', randomized_task)
    path, _ = upstream_manifest(make_manifest, 'docvqa', variants=2)
    plan, datasets = prepare(load_manifest(path))
    assert len(calls) == 1
    assert plan['benchmarks']['docvqa']['sample_ids'] == ['draw-1']
    frozen = {'data': datasets['docvqa'], 'sha256': plan['benchmarks']['docvqa']['sha256']}
    restored = read_frozen_dataset(frozen)
    restored['samples'][0]['target'] = 'changed'
    assert read_frozen_dataset(frozen)['samples'][0]['target'] == '42'
    frozen['data']['samples'][0]['target'] = 'tampered'
    with pytest.raises(ConfigurationError, match='Frozen dataset has changed'):
        read_frozen_dataset(frozen)


@pytest.mark.parametrize('prefix', ['data:image/jpg;', 'data:image/JPEG;', 'DATA:IMAGE/JPG;'])
def test_native_jpg_image_alias_is_frozen_without_changing_bytes(prefix):
    import base64
    from io import BytesIO
    from PIL import Image
    from agentexp.agents.media import freeze_images, decode_image
    content = BytesIO()
    Image.new('RGB', (2, 2), 'red').save(content, format='JPEG')
    raw = {'input': [{'content': [{'type': 'image', 'image': prefix + 'base64,'
                                 + base64.b64encode(content.getvalue()).decode()}]}]}
    freeze_images(raw)
    uri = raw['input'][0]['content'][0]['image']
    assert uri.startswith('data:image/jpeg;base64,')
    assert decode_image(uri) == (content.getvalue(), '.jpg')


@pytest.mark.parametrize('mode', ['RGB', 'RGBA'])
def test_webp_freezing_and_local_model_input_preserve_pixels(tmp_path, monkeypatch, mode):
    import mimetypes
    from io import BytesIO
    from PIL import Image
    from inspect_ai.model import ChatMessageUser, ContentImage
    from agentexp.agents.media import freeze_images, decode_image, llama_images
    mimetypes.init()
    # Python 3.12 keeps WebP in the non-strict table.
    monkeypatch.delitem(mimetypes.types_map, '.webp', raising=False)
    monkeypatch.setitem(mimetypes.common_types, '.webp', 'image/webp')
    path = tmp_path / 'question.webp'
    Image.new(mode, (3, 2), (255, 0, 0, 128) if mode == 'RGBA' else 'red').save(path, lossless=True)
    raw = {'input': [{'content': [{'type': 'image', 'image': str(path)}]}]}
    freeze_images(raw)
    uri = raw['input'][0]['content'][0]['image']
    assert decode_image(uri)[0] == path.read_bytes()
    messages = [ChatMessageUser(content=[ContentImage(image=uri)])]
    normalized = llama_images(messages)
    assert messages[0].content[0].image == uri  # frozen and Agent inputs stay original
    content, extension = decode_image(normalized[0].content[0].image)
    assert extension == '.png'
    with Image.open(path) as original, Image.open(BytesIO(content)) as converted:
        assert converted.convert('RGBA').tobytes() == original.convert('RGBA').tobytes()


def test_local_webp_conversion_does_not_drop_animation_frames():
    import base64
    from io import BytesIO
    from PIL import Image
    from inspect_ai.model import ChatMessageUser, ContentImage
    from agentexp.agents.media import llama_images
    data = BytesIO()
    Image.new('RGB', (2, 2), 'red').save(data, format='WEBP', save_all=True,
        append_images=[Image.new('RGB', (2, 2), 'blue')], duration=100, loop=0, lossless=True)
    uri = 'data:image/webp;base64,' + base64.b64encode(data.getvalue()).decode()
    with pytest.raises(ConfigurationError, match='Animated WebP'):
        llama_images([ChatMessageUser(content=[ContentImage(image=uri)])])


def test_native_ifeval_integer_kwargs_survive_json_freezing(make_manifest, monkeypatch):
    library = pytest.importorskip('instruction_following_eval.evaluation')
    native = importlib.import_module('inspect_evals.ifeval.ifeval')
    # These two official rules use only regexes; no NLTK resource download is needed.
    monkeypatch.setattr(library, 'ensure_nltk_resource', lambda: None)
    sample = native.record_to_sample({'key': 1, 'prompt': 'Use one highlighted section and no commas.',
        'instruction_id_list': ['punctuation:no_comma', 'detectable_format:number_highlighted_sections'],
        'kwargs': [{}, {'num_highlights': 1}]})
    monkeypatch.setattr(native, 'hf_dataset', lambda **kwargs: MemoryDataset([sample]))
    path, config = upstream_manifest(make_manifest, 'ifeval', params={'answer': '**Section**\nText.'})
    config['benchmark_overrides'] = {'ifeval': {'primary': {
        'scorer': 'instruction_following', 'metric': 'if_metric', 'path': ['final_acc']}}}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / 'run.json')
    table = build_report([run])['tables'][0]
    assert table['counts']['completed'] == 1
    assert table['metrics']['primary']['value'] == 1


def test_native_default_docker_configuration_is_pinned_and_restored(tmp_path, monkeypatch):
    import json
    import subprocess
    from inspect_ai.scorer import exact
    from agentexp.benchmarks.inspect import restore_task
    monkeypatch.chdir(tmp_path)
    image = 'aisiuk/inspect-tool-support@sha256:' + 'a' * 64
    inspections = []
    def inspect_image(command, **kwargs):
        inspections.append(command)
        return subprocess.CompletedProcess(command, 0, json.dumps([image]), '')
    monkeypatch.setattr(subprocess, 'run', inspect_image)
    sample = Sample(id='code:one', input='Implement the function')
    native = Task(dataset=MemoryDataset([sample]), solver=generate(), scorer=exact(), sandbox='docker')
    frozen = json.loads(json.dumps({'name': 'code', 'samples': [sample.model_dump(mode='json')],
                                   'task_restore': freeze_task(native)}))
    restored = restore_task(frozen, run_dir=tmp_path)
    from inspect_ai.util import SandboxEnvironmentSpec
    assert SandboxEnvironmentSpec.model_validate_json(restored.sandbox.model_dump_json()) == restored.sandbox
    config = read_json(restored.sandbox.config)
    assert config['services']['default']['image'] == image
    assert config['services']['default']['network_mode'] == 'none'
    assert config['services']['default']['stop_grace_period'] == '1s'
    from pathlib import Path
    Path(restored.sandbox.config).write_text('{}')
    with pytest.raises(ConfigurationError, match='configuration changed'):
        restore_task(frozen, run_dir=tmp_path)
    assert len(inspections) == 1  # restore uses the frozen digest, not a mutable tag
    # An implicit upstream Dockerfile must never be replaced by the generic image.
    (tmp_path / 'Dockerfile').write_text('FROM python:3.12\n')
    with pytest.raises(ConfigurationError, match='additional bridge'):
        freeze_task(native)
    assert len(inspections) == 1


async def test_native_docker_long_command_preserves_argv_input_and_controls(monkeypatch):
    import base64
    import json
    import subprocess
    import sys
    from agentexp.benchmarks.inspect import DefaultDockerSandbox, DOCKER_EXEC
    from inspect_ai.util._sandbox.docker.docker import DockerSandboxEnvironment
    command = ['python', '-c', '# ' + ('\U0001f600"\\\n' * 7000)]
    data = b'\x00\xff\n\"quoted\"'
    calls = []
    async def native(self, cmd, input=None, **kwargs):
        calls.append((cmd, input, kwargs))
        return 'native result'
    monkeypatch.setattr(DockerSandboxEnvironment, 'exec', native)
    environment = DefaultDockerSandbox('default', None, '/sandbox')
    options = dict(cwd='/sandbox', env={'FIXTURE': 'one'}, user='1000', timeout=3,
                   timeout_retry=False, concurrency=False)
    assert await environment.exec(command, input=data, **options) == 'native result'
    transported, payload, controls = calls.pop()
    assert transported == ['python', '-c', DOCKER_EXEC] and controls == options
    payload = json.loads(payload)
    assert payload['cmd'] == command and base64.b64decode(payload['input']) == data
    # Exercise the transport itself with a short trusted command, since this
    # test host is subject to the very command-line limit the container avoids.
    payload['cmd'] = [sys.executable, '-c', 'import sys;sys.stdout.buffer.write(sys.stdin.buffer.read());sys.stderr.write("detail");sys.exit(7)']
    result = subprocess.run([sys.executable, '-c', DOCKER_EXEC], input=json.dumps(payload).encode(), capture_output=True)
    assert result.returncode == 7 and result.stdout == data and result.stderr == b'detail'
    await environment.exec(['true'], **options)
    assert calls == [(['true'], None, options)]


def test_benchmark_generation_defaults_execute_and_resume_separately(make_manifest, endpoint, monkeypatch):
    from inspect_ai.model import GenerateConfig
    from inspect_ai.scorer import exact
    from agentexp.runner import resume_experiment
    from tests.conftest import edit_registry
    url, requests = endpoint
    path, request = make_manifest(agent='agentexp.agents.react:create_agent', base_url=url, repetitions=1)
    request['matrix']['benchmarks'] = ['winogrande', 'gsm8k']
    with edit_registry(path, 'benchmarks') as registry:
        registry['defaults'] = {'winogrande': {'generation': {'max_tokens': 64}}}
    request['benchmark_overrides'] = {'gsm8k': {'generation': {'max_tokens': 128}}}
    write_experiment(path, request)
    monkeypatch.setattr('agentexp.benchmarks.inspect.load_task', lambda name, params:
        Task(dataset=MemoryDataset([Sample(id='one', input=name, target='42')]),
             solver=generate(), scorer=exact(),
             config=GenerateConfig(max_tokens=64) if name == 'winogrande' else GenerateConfig()))
    run, code = run_experiment(path)
    assert code == 0
    assert [r.get('max_tokens', r.get('max_completion_tokens')) for r in requests] == [64, 128]
    plan = read_json(run / 'manifest.lock.json')
    benches = plan['variants']['v0--model']['benchmarks']
    assert benches['winogrande']['generation']['max_tokens'] == 64
    assert benches['gsm8k']['generation']['max_tokens'] == 128
    assert resume_experiment(run)[1] == 0
    assert len(requests) == 2


@pytest.mark.parametrize('generation', [{'cache': True}, {'max_connections': 100}, {'extra_body': {'tools': []}}])
def test_benchmark_generation_cannot_override_execution_controls(make_manifest, generation):
    path, request = make_manifest(repetitions=1)
    request['benchmark_overrides'] = {'tiny': {'generation': generation}}
    write_experiment(path, request)
    with pytest.raises(ConfigurationError, match='execution-owned|cannot override'):
        prepare(load_manifest(path))


def test_native_multiple_epoch_reducers_remain_distinct(make_manifest, monkeypatch):
    from inspect_ai import Epochs
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import exact
    from agentexp.agents.base import AgentResult
    from tests.plugins import FixtureAgent
    async def answer(self, context):
        for category in self.evidence_capabilities:
            context.mark_evidence(category, 'complete', 'No external calls')
        output = ModelOutput.from_content('fixture', '42' if context.epoch == 1 else 'wrong')
        return AgentResult([*context.messages, output.message], output)
    monkeypatch.setattr(FixtureAgent, 'run', answer)
    native = Task(dataset=MemoryDataset([Sample(id='one', input='Answer', target='42')]),
                  solver=generate(), scorer=exact(), epochs=Epochs(5, ['mean', 'pass_at_1', 'pass_at_2', 'pass_at_5']))
    monkeypatch.setattr('agentexp.benchmarks.inspect.load_task', lambda *args: native)
    path, request = make_manifest(repetitions=5)
    request['matrix']['benchmarks'] = ['mbpp']
    request['benchmark_overrides'] = {'mbpp': {'primary': {'scorer': 'exact', 'metric': 'mean'}}}
    write_experiment(path, request)
    run, code = run_experiment(path)
    assert code == 0
    table = build_report([run])['tables'][0]
    values = {m['definition']['reducer']: m['result'] for m in table['official_metrics']
              if m['definition']['metric'] == 'inspect_ai/mean'}
    assert table['metrics']['primary']['value'] == 0.2
    assert values['mean']['value'] == pytest.approx(values['pass_at_1']['value']) == 0.2
    assert values['pass_at_2']['value'] == pytest.approx(0.4)
    assert values['pass_at_5']['value'] == 1.0
    request['execution']['repetitions'] = 2
    request['metrics']['pass_k'] = [1, 2]
    write_experiment(path, request)
    with pytest.raises(ConfigurationError, match='requires 5 epochs'):
        prepare(load_manifest(path))


@pytest.mark.parametrize('stages', [False, True])
def test_native_sad_prompt_and_score_survive_freezing(make_manifest, monkeypatch, stages):
    from inspect_evals.sad.solver import sad_mcq_format
    from inspect_evals.sad.scorer import lenient_mcq_choice
    from tests.plugins import FixtureAgent
    from inspect_evals.sad.stages import stages_user_prompt_modifier
    from inspect_evals.sad.download_data import SAD
    steps = [stages_user_prompt_modifier(SAD.STAGES_FULL, seed=0)] if stages else []
    native = Task(dataset=MemoryDataset([Sample(id='sad:one', input='Capital?', choices=['Paris', 'London'], target='B')]),
                  solver=[*steps, sad_mcq_format('Choose a city.')], scorer=lenient_mcq_choice())
    monkeypatch.setattr('agentexp.benchmarks.inspect.load_task', lambda *args: native)
    original = FixtureAgent.run
    async def guarded(self, context):
        assert any('(A) Paris' in m.text and '(B) London' in m.text for m in context.messages)
        return await original(self, context)
    monkeypatch.setattr(FixtureAgent, 'run', guarded)
    path, config = upstream_manifest(make_manifest, 'sad_facts_llms', params={'answer': '(B) London'})
    config['benchmark_overrides'] = {'sad_facts_llms': {'primary': {'scorer': 'lenient_mcq_choice', 'metric': 'accuracy'}}}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / 'run.json')
    table = build_report([run])['tables'][0]
    assert table['metrics']['primary']['value'] == 1
    assert table['rows'][0]['score']['value'] == 'C'


def test_chembench_keeps_native_choice_and_numeric_protocols(make_manifest, monkeypatch):
    from inspect_evals.chembench.chembench import multiple_choice_or_freeform, chembench_scorer
    from tests.plugins import FixtureAgent
    native = Task(dataset=MemoryDataset([
        Sample(id='choice', input='Choose two', choices=['1', '2'], target='B', metadata={'task_type': 'choice', 'subset_name': 'choice'}),
        Sample(id='number', input='Return 2.5', target='2.5', metadata={'task_type': 'mae', 'subset_name': 'number', 'tolerance': .01, 'relative': True})]),
        solver=multiple_choice_or_freeform(cot=False), scorer=chembench_scorer())
    monkeypatch.setattr('agentexp.benchmarks.inspect.load_task', lambda *args: native)
    original = FixtureAgent.run
    async def answer(self, context):
        self.params['answer'] = '[ANSWER]' + ('B' if context.sample_id == 'choice' else '2.5') + '[/ANSWER]'
        return await original(self, context)
    monkeypatch.setattr(FixtureAgent, 'run', answer)
    path, config = upstream_manifest(make_manifest, 'chembench')
    config['benchmark_overrides'] = {'chembench': {'primary': {'scorer': 'chembench_scorer', 'metric': 'grouped', 'path': ['all']}}}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / 'run.json')
    assert build_report([run])['tables'][0]['metrics']['primary']['value'] == 1


def test_native_infinite_bench_truncation_runs_before_selected_agent(make_manifest, monkeypatch):
    from inspect_evals.infinite_bench.infinite_bench import truncate_input_solver
    from inspect_ai.scorer import exact
    from tests.plugins import FixtureAgent
    module = importlib.import_module('inspect_evals.infinite_bench.truncate_input')
    monkeypatch.setattr(module, 'get_model_context_size', lambda name: 1200)
    prompt = 'HEAD ' + 'middle ' * 10000 + ' TAIL'
    native = Task(dataset=MemoryDataset([Sample(id='long:one', input=prompt, target='42')]),
                  solver=[truncate_input_solver(), generate()], scorer=exact())
    monkeypatch.setattr('agentexp.benchmarks.inspect.load_task', lambda *args: native)
    original = FixtureAgent.run
    async def guarded(self, context):
        text = context.messages[-1].text
        assert len(text) < len(prompt) and text.startswith('HEAD') and text.endswith('TAIL')
        return await original(self, context)
    monkeypatch.setattr(FixtureAgent, 'run', guarded)
    path, _ = upstream_manifest(make_manifest, 'infinite_bench_number_string')
    run, code = run_experiment(path)
    assert code == 0, read_json(run / 'run.json')
    assert build_report([run])['tables'][0]['rows'][0]['score']['value'] == 'C'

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


def test_cross_source_duplicates_cannot_fall_back_to_custom(monkeypatch):
    from agentexp.benchmarks import benchmark_sources
    monkeypatch.setattr("agentexp.benchmarks.evalscope.discover", lambda p:
                        {"version": "1.12.0", "benchmarks": ["aime24", "mmmu", "mmmu_pro", "ceval"]})
    registry = {"custom": {"aime24": {"factory": "should:not_run"}}}
    catalogs = {source: set(entries) for source, _, entries in benchmark_sources(registry)}
    assert "aime2024" in catalogs["inspect_evals"]
    assert catalogs["evalscope"] == {"mmmu_pro", "ceval"}
    assert not catalogs["custom"]
    with pytest.raises(ConfigurationError, match="select: aime2024"):
        resolve_benchmark("aime24", registry)


def test_bbh_frozen_enum_preserves_both_solver_and_scoring(make_manifest, monkeypatch):
    from inspect_evals.bbh.bbh import bbh_solver, bbh_scorer, DatasetType
    monkeypatch.setattr("agentexp.benchmarks.inspect.load_task", lambda *a:
        Task(dataset=MemoryDataset([
            Sample(id="mc", input="2+2?", choices=["3", "4"], target="B",
                   metadata={"dataset_type": DatasetType.MULTIPLE_CHOICE, "dataset_name": "mc"}),
            Sample(id="word", input="Return B", target="B",
                   metadata={"dataset_type": DatasetType.EXACT_MATCH, "dataset_name": "word"}),
        ]), solver=bbh_solver(), scorer=bbh_scorer()))
    path, _ = upstream_manifest(make_manifest, "bbh", params={"answer": "ANSWER: B"})
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    rows = build_report([run])["tables"][0]["rows"]
    assert len(rows) == 2 and all(row["score"]["value"] == "C" for row in rows)


def test_docvqa_freezes_selected_images_and_restores_native_protocol(make_manifest, monkeypatch, tmp_path):
    from inspect_evals.docvqa.docvqa import docvqa_solver, docvqa_scorer
    from inspect_ai.model import ChatMessageUser, ContentImage, ContentText
    from agentexp.benchmarks.inspect import restore_task
    from agentexp.storage import digest
    image = tmp_path / "page.png"
    image.write_bytes(b"immutable-document-image")
    def sample(sid, path):
        return Sample(id=sid, input=[ChatMessageUser(content=[ContentText(text="Read the answer"),
            ContentImage(image=str(path))])], target="42", metadata={"document_id": sid})
    monkeypatch.setattr("agentexp.benchmarks.inspect.load_task", lambda *a:
        Task(dataset=MemoryDataset([sample("one", image), sample("unselected", tmp_path / "missing.png")]),
             solver=docvqa_solver(), scorer=docvqa_scorer()))
    path, config = upstream_manifest(make_manifest, "docvqa", params={"answer": "ANSWER: 42"})
    # This fixture Agent accepts images; no external VLM is used in the protocol test.
    from tests.conftest import edit_registry
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"]["modalities"] = ["text", "image"]
    config["benchmark_overrides"] = {"docvqa": {"limit": 1}}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    frozen = read_json(run / "datasets/docvqa.json")
    before = digest(frozen)
    image.unlink()
    restored = restore_task(frozen)
    assert len(restored.dataset) == 1
    assert restored.dataset[0].input[0].content[1].image.startswith("data:image/png;base64,")
    assert digest(frozen) == before
    assert build_report([run])["tables"][0]["rows"][0]["score"]["value"] == 1.0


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
    from inspect_ai.scorer import pass_at
    with pytest.raises(ConfigurationError, match="custom epoch reducers"):
        freeze_task(Task(solver=generate(), epochs=Epochs(3, [pass_at(2, value=0.5)])))


def test_native_same_name_scorers_restore_from_original_module():
    from agentexp.benchmarks.inspect import encode, decode
    from inspect_evals.humaneval.humaneval import verify as humaneval_verify
    saved_humaneval = encode(humaneval_verify(), 'scorer')
    from inspect_evals.mbpp.mbpp import verify as mbpp_verify
    saved_mbpp = encode(mbpp_verify(), 'scorer')
    from inspect_evals.apps.apps import verify as apps_verify
    saved_apps = encode(apps_verify(), 'scorer')
    assert len({s['name'] for s in (saved_humaneval, saved_mbpp, saved_apps)}) == 1
    for saved in (saved_humaneval, saved_mbpp, saved_apps, saved_humaneval):
        restored = decode(saved)
        assert restored.__module__ == saved['module']
        assert encode(restored, 'scorer') == saved


def test_reporting_metric_uses_module_factory(monkeypatch):
    from inspect_ai.scorer import exact
    task = Task(scorer=exact(), metadata={'agentexp': {}})
    spec = scorer_spec(task, ScoreConfig(scorer='exact', metric='mean'))
    monkeypatch.setattr('inspect_ai._util.registry.registry_lookup',
                        lambda *a, **kw: pytest.fail('Must not resolve through shared names'))
    # Reducers intentionally use the native registry; isolate metric resolution.
    from inspect_ai.scorer._reducer.reducer import mean_score
    monkeypatch.setattr('agentexp.metrics.create_reducers', lambda *a: [mean_score()])
    assert primary_metric([{'sample_id': 'one', 'score': {'value': 'C'}}], spec, 1)['value'] == 1


def test_shared_helper_metrics_keep_their_own_factory():
    from agentexp.benchmarks.inspect import restore_task
    from inspect_evals.cyberseceval_4.threat_intelligence import choice_with_jaccard as threat_scorer
    from inspect_evals.cyberseceval_4.malware_analysis import choice_with_jaccard as malware_scorer
    # Both factories return the same helper implementation, with different
    # closure values and identical package-wide metric registry names.
    for factory, key in ((threat_scorer, 'source'), (malware_scorer, 'topic'), (threat_scorer, 'source')):
        task = Task(solver=generate(), scorer=factory(), metadata={'agentexp': {}})
        recipe = freeze_task(task)
        restored = restore_task({'name': 'fixture', 'samples': [{'input': 'fixture'}], 'task_restore': recipe})
        spec = scorer_spec(restored, ScoreConfig(scorer='choice_with_jaccard', metric='grouped_accuracy_metric'))
        rows = [{'sample_id': 'one', 'score': {'value': {'score': 1}},
                 'sample_metadata': {key: 'fixture'}}]
        assert primary_metric(rows, spec, 1, allow_structured=True)['value'] == {f'accuracy_{key}_fixture': 1}


def test_native_mode_reducer_survives_execution_and_report(make_manifest, monkeypatch):
    from tests.plugins import FixtureAgent
    from inspect_ai import Epochs
    from inspect_ai.log import read_eval_log
    from agentexp.benchmarks.inspect import restore_task
    from tests.conftest import edit_registry
    from inspect_ai.scorer import exact
    native = Task(dataset=MemoryDataset([Sample(id="mode:one", input="hi", target="42")]),
                  solver=generate(), scorer=exact(), epochs=Epochs(3, "mode"))
    monkeypatch.setattr("agentexp.benchmarks.inspect.load_task", lambda *args: native)
    path, config = upstream_manifest(make_manifest, "gpqa_diamond")
    config['execution']['repetitions'] = 3
    write_experiment(path, config)
    answers = iter(['42', '0', '42'])
    original = FixtureAgent.run
    async def answer(self, context):
        self.params['answer'] = next(answers)
        return await original(self, context)
    monkeypatch.setattr(FixtureAgent, 'run', answer)
    with edit_registry(path, "benchmarks") as registry:
        registry.setdefault('defaults', {})['gpqa_diamond'] = {'primary': {'scorer': 'exact', 'metric': 'mean', 'reducer': 'mode'}}
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    restored = restore_task(read_json(run / "datasets/gpqa_diamond.json"))
    from inspect_ai._util.registry import registry_info
    assert registry_info(restored.epochs_reducer[0]).name == "mode"
    table = build_report([run])["tables"][0]
    assert table["metrics"]["primary"]["value"] == 1
    log = read_eval_log(next((run / "logs").rglob("*.eval")))
    assert log.eval.config.epochs_reducer == ["mode"]
    with edit_registry(path, "benchmarks") as registry:
        registry['defaults']['gpqa_diamond']['primary']['reducer'] = 'mean'
    with pytest.raises(ConfigurationError, match="retain upstream selection.*mode"):
        prepare(load_manifest(path))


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


def test_drop_restores_native_answer_callback(make_manifest, monkeypatch):
    from inspect_evals.drop.drop import extract_answer
    from inspect_ai.scorer import f1
    monkeypatch.setattr("agentexp.benchmarks.inspect.load_task", lambda *a:
        Task(dataset=MemoryDataset([Sample(id="drop:one", input="Which colour?", target="blue")]),
             solver=generate(), scorer=f1(extract_answer)))
    path, _ = upstream_manifest(make_manifest, "drop", params={"answer": "The evidence says blue.\nANSWER: blue"})
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    row = build_report([run])["tables"][0]["rows"][0]
    assert row["score"]["value"] == 1 and row["score"]["answer"] == "blue"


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
    with pytest.raises(ConfigurationError, match="Solver protocol|original factory"):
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
