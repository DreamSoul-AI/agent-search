import json
import os
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from inspect_ai.log import read_eval_log

from agentexp.runner import run_experiment

SOURCE = str(Path(__file__).resolve().parents[2] / "python")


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


@pytest.mark.parametrize("max_turns", [8, 1])
@pytest.mark.parametrize("lifelong_server", [False, True], indirect=True)
def test_real_kernel_think_intervention_submission_and_limits(make_manifest, lifelong_server, max_turns):
    url, calls = lifelong_server
    path, config = make_manifest(agent="agentexp.agents.lifelong_react:create_agent", params={"source_path": SOURCE},
                                 base_url=url, repetitions=1, samples=[{"id": "one", "input": "What is 17+25?", "target": "42"}])
    config["variants"][0]["tools"] = {"factory": "agentexp.agents.lifelong_react:tools", "params": {"source_path": SOURCE}}
    config["variants"][0]["model"]["context_window"] = 32768
    config["execution"].update(timeout_seconds_per_task=30, max_turns_per_task=max_turns)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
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
    from agentexp.benchmarks.deepswe import _clients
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
    monkeypatch.setattr('agentexp.benchmarks.deepswe.store', lambda: {'agentexp_pier_id': 'test-kernel'})
    monkeypatch.setitem(_clients, 'test-kernel', Client())
    path, config = make_manifest(agent='agentexp.agents.lifelong_react:create_agent', params={'source_path': SOURCE},
                                 base_url=url, repetitions=1, samples=[{'id': 'one', 'input': 'Run the check.', 'target': '42'}])
    config['variants'][0]['tools'] = {'factory': 'tests.plugins:lifelong_bash_tools', 'params': {'source_path': SOURCE}}
    config['variants'][0]['model']['context_window'] = 32768
    config['execution']['timeout_seconds_per_task'] = 30
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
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
    ('deepswe', 'abs-module-cache-flags'),
    ('terminal_bench_2_1', 'openssl-selfsigned-cert'),
    ('terminal_bench_2_1', 'adaptive-rejection-sampler'),
])
def test_real_sandbox_lifelong_timeout_recovery(make_manifest, lifelong_server, benchmark, task_id):
    from agentexp.config import load_manifest
    from agentexp.progress import progress_output
    root = Path(__file__).resolve().parents[1]
    experiment = 'coding_pilot.yaml' if benchmark == 'deepswe' else 'terminal_pilot.yaml'
    selected = load_manifest(root / 'configs/experiments' / experiment).benchmarks[0].model_dump()
    selected['params']['task_ids'] = [task_id]
    url, calls = lifelong_server
    path, config = make_manifest(agent='agentexp.agents.lifelong_react:create_agent', params={'source_path': SOURCE},
                                 base_url=url, repetitions=1)
    config['variants'][0]['tools'] = {'factory': 'agentexp.agents.lifelong_react:tools', 'params': {'source_path': SOURCE}}
    config['variants'][0]['model']['context_window'] = 32768
    config['benchmarks'] = [selected]
    # Retain Docker/official verification evidence alongside other manual checks.
    config['output']['root'] = str(root / 'eval_results')
    config['execution'].update(concurrency=1, timeout_seconds_per_task=None)
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    with progress_output():
        run, code = run_experiment(path)
    sample = read_eval_log(next(run.rglob('*.eval'))).samples[0]
    assert code == 0 and not sample.error, sample.error
    score = 'deepswe_reward' if benchmark == 'deepswe' else 'terminal_bench_reward'
    assert sample.scores[score].value == 0  # No task solution submitted.
    assert sample.metadata['agentexp']['cleanup_error'] is None
    assert len(calls) == 3
    error_messages = [m['content'] for m in calls[1]['messages'] if m['role'] == 'tool']
    assert '"timed_out": true' in '\n'.join(error_messages)
    assert 'partial' in '\n'.join(error_messages)
    assert 'recovered' in str(calls[2]['messages'])
    if task_id == 'adaptive-rejection-sampler':
        setup = json.loads(next(run.rglob('command-runtime-setup.json')).read_text(encoding='utf-8'))
        assert setup['return_code'] == 0 and 'Python 3.' in setup['stdout']
