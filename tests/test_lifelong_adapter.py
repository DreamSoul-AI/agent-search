from tests.conftest import write_experiment, edit_registry
import json
import os
import sqlite3
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from inspect_ai.log import read_eval_log

from agentexp.runner import run_experiment

SOURCE = str(Path(__file__).resolve().parents[2] / "python")


@pytest.fixture(autouse=True)
def isolate_kernel_import_path(monkeypatch):
    # The adapter adds its source checkout to sys.path. Keep that test-local so
    # later subprocess tests see the same dependency environment as their parent.
    monkeypatch.setattr(sys, "path", sys.path.copy())


def test_evaluation_runtime_exposes_only_configured_tools(tmp_path):
    from contextlib import closing
    from types import SimpleNamespace
    from inspect_ai.tool import ToolDef
    from agentexp.agents.lifelong_react import tools

    configured = tools(params={"source_path": SOURCE})
    from agentexp.agents.lifelong_react.bridge import evaluation_runtime
    from app.lifelong_react_app.backend.kernel.runtime.store import PersistentStore
    from app.lifelong_react_app.backend.kernel.runtime.notify import RuntimeServices
    from app.lifelong_react_app.backend.kernel.runtime.timing import TimingRecorder

    context = SimpleNamespace(workspace=tmp_path, tools=configured)
    with closing(PersistentStore(tmp_path / "lifelong.sqlite3")) as store:
        with closing(evaluation_runtime(context, None, store, RuntimeServices(store), TimingRecorder(store))) as runtime:
            assert {spec.name for spec in runtime.specs} == {ToolDef(tool).name for tool in configured}


@pytest.fixture
def lifelong_server(request):
    calls = []
    mode = getattr(request, "param", False)
    recover = mode is True
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            names = {t["function"]["name"] for t in body.get("tools", [])}
            action = sum(bool(c.get("tools")) for c in calls)
            action -= int(recover)
            if not names:
                message = {"role": "assistant", "content": "The answer is 42."}
                finish = "stop"
            else:
                name, args = (("think", {"focus": "Verify the answer"}) if action == 1 else
                              ("request_human", {"question": "Please confirm"}) if action == 2 else
                              ("finish_task", {"answer": "42"}))
                if mode == 'bash':
                    name, args = (("bash", {"command": "echo partial; sleep 20 | cat", "timeout_seconds": 1}) if action == 1 else
                                  ("bash", {"command": "printf recovered", "timeout_seconds": 5}) if action == 2 else
                                  ("finish_task", {"answer": "42"}))
                if mode in {'image', 'image_bad_path'}:
                    name, args = ("analyze_image", {"path": "input_images/image_1.png", "instruction": "What number is shown?", "execution_target": "cloud"})
                    if mode == 'image_bad_path' and action == 1:
                        args['path'] = '../outside.png'
                    elif action >= (3 if mode == 'image_bad_path' else 2):
                        name, args = 'finish_task', {'answer': '42'}
                message = {"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"c{len(calls)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
                finish = "tool_calls"
                if recover and action == 0:
                    message["tool_calls"].append({"id": "invalid-mixed-finish", "type": "function", "function": {"name": "finish_task", "arguments": '{"answer":"premature"}'}})
            data = json.dumps({"id": f"r{len(calls)}", "object": "chat.completion", "created": 1,
                               "model": body["model"], "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                               "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
                                         "prompt_tokens_details": {"cached_tokens": 6}}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


@pytest.mark.parametrize('lifelong_server', ['image', 'image_bad_path'], indirect=True)
def test_native_image_tool_is_observed_and_receives_frozen_image(make_manifest, lifelong_server):
    from PIL import Image
    url, calls = lifelong_server
    path, config = make_manifest(agent='agentexp.agents.lifelong_react:create_agent', params={'source_path': SOURCE},
                                 base_url=url, repetitions=1, samples=[{'id': 'vision', 'input': [{'role':'user', 'content': [
                                     {'type':'text','text':'Read the picture and submit the number.'},
                                     {'type':'image','image':'number.png'}]}], 'target':'42'}])
    Image.new('RGB', (16,16), 'white').save(path.parent / 'number.png')
    config["agent_overrides"] = {"v0": {"tools": {'factory':'agentexp.agents.lifelong_react:tools', 'params':{'source_path':SOURCE,'analyze_image':True}}}}
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"].update(context_window=32768, modalities=['text','image'])
    config['execution'].update(timeout_seconds_per_task=30, max_turns_per_task=8)
    write_experiment(path, config)
    run, code = run_experiment(path)
    sample=read_eval_log(next(run.rglob('*.eval')), resolve_attachments=True).samples[0]
    assert code == 0, sample.error
    assert sample.scores['exact'].value == 'C'
    vision = [c for c in calls if any(isinstance(m.get('content'),list) for m in c['messages'])]
    assert len(vision) == 1 and not vision[0].get('tools')
    assert vision[0]['messages'][-1]['content'][1]['image_url']['url'].startswith('data:image/png;base64,')
    assert isinstance(calls[0]['messages'][-1]['content'], str)
    assert sum(u.total_tokens for u in sample.model_usage.values()) == 13 * len(calls)
    assert list((run/'artifacts').rglob('image_1.png'))
    assert not list((run/'workspaces').iterdir())
    events=[e.data for e in sample.events if e.event=='info' and isinstance(e.data,dict)]
    assert len([e for e in events if e.get('kind')=='image_analysis_completed']) == 1
    results=[e['payload'] for e in events if e.get('kind')=='tool_result' and e['payload']['name']=='analyze_image']
    assert results[-1]['is_error'] is False
    if len(results)==2:
        assert results[0]['is_error'] is True and 'workspace-relative' in results[0]['content']


@pytest.mark.parametrize("max_turns", [8, 1])
@pytest.mark.parametrize("lifelong_server", [False, True], indirect=True)
def test_real_kernel_think_intervention_submission_and_limits(make_manifest, lifelong_server, max_turns):
    url, calls = lifelong_server
    path, config = make_manifest(agent="agentexp.agents.lifelong_react:create_agent", params={"source_path": SOURCE},
                                 base_url=url, repetitions=1, samples=[{"id": "one", "input": "What is 17+25?", "target": "42"}])
    config["agent_overrides"] = {"v0": {"tools": {"factory": "agentexp.agents.lifelong_react:tools", "params": {"source_path": SOURCE}}}}
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"]["context_window"] = 32768
    config["execution"].update(timeout_seconds_per_task=30, max_turns_per_task=max_turns)
    write_experiment(path, config)
    run, code = run_experiment(path)
    logs = [read_eval_log(p) for p in run.rglob("*.eval")]
    sample = logs[0].samples[0]
    assert sample.metadata["agentexp"]["cleanup_error"] is None
    assert not list((run / "workspaces").iterdir())
    assert list((run / "artifacts").rglob("lifelong.sqlite3"))
    if max_turns == 1:
        assert sample.limit or sample.error
        assert len(calls) == 1
    else:
        assert code == 0, sample.error
        assert sample.scores["exact"].value == "C"
        recovered = len(calls[0].get("tools", [])) > 0 and any(
            "finish_task must be submitted alone" in str(call["messages"]) for call in calls)
        expected_calls = 5 if recovered else 4
        assert len(calls) == expected_calls
        assert len(sample.model_usage) == 1
        assert sum(usage.total_tokens for usage in sample.model_usage.values()) == expected_calls * 13
        assert sample.metadata["agentexp"]["interventions"][0]["status"] == "forbidden"
        with sqlite3.connect(next((run / "artifacts").rglob("lifelong.sqlite3"))) as db:
            usage = [json.loads(row[0]) for row in db.execute("SELECT usage_json FROM model_calls WHERE status = 'succeeded'")]
        assert len(usage) == 4
        assert all(item["prompt_eval_count"] == 10 for item in usage)


@pytest.mark.parametrize('lifelong_server', ['bash'], indirect=True)
@pytest.mark.parametrize('failure', ['timeout', 'nonzero', 'infrastructure'])
def test_lifelong_receives_command_errors_and_continues(make_manifest, lifelong_server, monkeypatch, failure):
    from agentexp.benchmarks.sandbox import _clients
    url, calls = lifelong_server
    executed = []
    class Client:
        async def call(self, method, **kwargs):
            executed.append(kwargs['command'])
            if failure == 'infrastructure':
                raise RuntimeError('Docker unavailable')
            first = len(executed) == 1
            return dict(stdout='partial-result-only' if first else 'recovered', stderr='',
                        return_code=(124 if failure == 'timeout' else 7) if first else 0,
                        timed_out=first and failure == 'timeout')
    monkeypatch.setattr('agentexp.benchmarks.sandbox.store', lambda: {'sandbox_id': 'test-kernel'})
    monkeypatch.setitem(_clients, 'test-kernel', Client())
    path, config = make_manifest(agent='agentexp.agents.lifelong_react:create_agent', params={'source_path': SOURCE},
                                 base_url=url, repetitions=1, samples=[{'id': 'one', 'input': 'Run the check.', 'target': '42'}])
    config["agent_overrides"] = {"v0": {"tools": {'factory': 'tests.plugins:lifelong_bash_tools', 'params': {'source_path': SOURCE}}}}
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"]['context_window'] = 32768
    config['execution']['timeout_seconds_per_task'] = 30
    write_experiment(path, config)
    run, code = run_experiment(path)
    sample = read_eval_log(next(run.rglob('*.eval')), resolve_attachments=True).samples[0]
    assert sample.metadata['agentexp']['cleanup_error'] is None
    if failure == 'infrastructure':
        assert code != 0 and sample.error and 'Docker unavailable' in sample.error.message
        assert len(executed) == len(calls) == 1
    else:
        assert code == 0 and not sample.error and sample.scores['exact'].value == 'C'
        assert len(executed) == 2 and len(calls) == 3
        error_messages = [m['content'] for m in calls[1]['messages'] if m['role'] == 'tool']
        assert 'partial-result-only' in '\n'.join(error_messages)
        assert 'recovered' in str(calls[2]['messages'])
        events = [e.data for e in sample.events if e.event == 'info' and isinstance(e.data, dict) and e.data.get('kind') == 'tool_result']
        assert [e['payload']['is_error'] for e in events if e['payload']['name'] == 'bash'] == [True, False]
        error_result = json.loads(next(e['payload']['content'] for e in events if e['payload']['is_error']))
        assert error_result['timed_out'] == (failure == 'timeout')
        assert error_result['return_code'] == (124 if failure == 'timeout' else 7)


@pytest.mark.skipif(os.environ.get('AGENTEXP_TEST_DOCKER') != '1', reason='Explicit Docker integration check')
@pytest.mark.parametrize('lifelong_server', ['bash'], indirect=True)
@pytest.mark.parametrize('benchmark,task_id', [
    ('deep_swe', 'abs-module-cache-flags'),
    ('terminal_bench_v2_1', 'openssl-selfsigned-cert'),
    ('terminal_bench_v2_1', 'adaptive-rejection-sampler'),
])
def test_real_sandbox_lifelong_timeout_recovery(make_manifest, lifelong_server, benchmark, task_id, monkeypatch):
    from agentexp.config import load_manifest
    from agentexp.progress import progress_output
    root = Path(__file__).resolve().parents[1]
    selected = {"limit": 1}
    if benchmark == 'deep_swe':
        selected['params'] = {'extra_params': {'task_ids': [task_id]}}
    else:
        # Exercise the actual upstream catalog and freeze only this native task.
        from agentexp.benchmarks import evalscope
        original_call = evalscope.call
        def select_task(python, action, **request):
            result = original_call(python, action, **{**request, 'limit': None}) if action == 'prepare' else original_call(python, action, **request)
            if action == 'prepare':
                return [s for s in result if s['metadata']['name'].rsplit('/', 1)[-1] == task_id]
            return result
        monkeypatch.setattr(evalscope, 'call', select_task)
    url, calls = lifelong_server
    path, config = make_manifest(agent='agentexp.agents.lifelong_react:create_agent', params={'source_path': SOURCE},
                                 base_url=url, repetitions=1)
    config["agent_overrides"] = {"v0": {"tools": {'factory': 'agentexp.agents.lifelong_react:tools', 'params': {'source_path': SOURCE}}}}
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"]['context_window'] = 32768
    config["matrix"]["benchmarks"] = [benchmark]
    config["benchmark_overrides"] = {benchmark: selected}
    # Retain Docker/official verification evidence alongside other manual checks.
    config['output']['root'] = str(root / 'eval_results')
    config['execution'].update(concurrency=1, timeout_seconds_per_task=None)
    write_experiment(path, config)
    with progress_output():
        run, code = run_experiment(path)
    sample = read_eval_log(next(run.rglob('*.eval'))).samples[0]
    assert code == 0 and not sample.error, sample.error
    assert list(sample.scores['evalscope_score'].value.values()) == [0]  # No solution submitted.
    assert sample.metadata['agentexp']['cleanup_error'] is None
    assert len(calls) == 3
    error_messages = [m['content'] for m in calls[1]['messages'] if m['role'] == 'tool']
    assert '"timed_out": true' in '\n'.join(error_messages)
    assert 'partial' in '\n'.join(error_messages)
    assert 'recovered' in str(calls[2]['messages'])
    if task_id == 'adaptive-rejection-sampler':
        setup = json.loads(next(run.rglob('command-runtime-setup.json')).read_text(encoding='utf-8'))
        assert setup['return_code'] == 0 and 'Python 3.' in setup['stdout']
