import json
from contextlib import contextmanager
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml


@pytest.fixture
def endpoint():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            if "wait_once" in str(body["messages"]) and sum("wait_once" in str(c["messages"]) for c in calls) == 1:
                time.sleep(3)
            if body.get("tools") and not any(m["role"] == "tool" for m in body["messages"]):
                message = {"role": "assistant", "content": None, "tool_calls": [{"id": "add-call", "type": "function", "function": {"name": "add", "arguments": '{"a":17,"b":25}'}}]}
                finish = "tool_calls"
            else:
                message, finish = {"role": "assistant", "content": "42"}, "stop"
            response = {"id": f"reply-{len(calls)}", "object": "chat.completion", "created": 1,
                               "model": body["model"], "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                               "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}}
            if "no_usage" in str(body["messages"]):
                response.pop("usage")
            if body.get("stream"):
                delta = dict(message)
                if delta.get("tool_calls"):
                    delta["tool_calls"] = [{**c, "index": i} for i, c in enumerate(delta["tool_calls"])]
                chunk = {**response, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                usage = {**chunk, "choices": []}
                chunk.pop("usage", None)
                data = ("data: " + json.dumps(chunk) + "\n\ndata: " + json.dumps(usage) + "\n\ndata: [DONE]\n\n").encode()
            else:
                data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if body.get("stream") else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.fixture
def make_manifest(tmp_path):
    def make(*, agent="tests.plugins:create_agent", params=None, samples=None, repetitions=2, variants=1, base_url="http://127.0.0.1:9/v1", tools="agentexp.tools:empty"):
        data = tmp_path / "tasks.jsonl"
        data.write_text("\n".join(json.dumps(s) for s in (samples or [{"id": "one", "input": "answer", "target": "42"}, {"id": "two", "input": "answer again", "target": "42"}])) + "\n", encoding="utf-8")
        directory = tmp_path / "fixture-registry"
        directory.mkdir(exist_ok=True)
        agents = {f"v{i}": {"factory": agent, "params": params or {}, "tools": {"factory": tools}} for i in range(variants)}
        registries = {
            "models": {"profiles": {"model": {"model": {"type": "openai_compatible", "model_name": "test-model", "base_url": base_url}}}},
            "agents": agents,
            "benchmarks": {"custom": {"tiny": {"factory": "agentexp.benchmarks:json_task", "params": {"path": str(data)},
                                               "score": {"scorer": "exact", "metric": "mean"}}}}}
        for kind, registry in registries.items():
            (directory / f"{kind}.yaml").write_text(yaml.safe_dump(registry), encoding="utf-8")
        config = {"name": "test", "registry": {kind: str(directory / f"{kind}.yaml") for kind in registries},
                  "matrix": {"agents": list(agents), "models": ["model"], "benchmarks": ["tiny"]},
                  "execution": {"concurrency": 2, "repetitions": repetitions, "timeout_seconds_per_task": 5,
                                "max_turns_per_task": 5, "budget": {"max_tokens_per_task": 1000}},
                  "metrics": {"pass_k": [1, repetitions] if repetitions > 1 else [1]},
                  "output": {"root": str(tmp_path / "results")}}
        if variants > 1:
            config["comparisons"] = [{"baseline": "v0--model", "variants": [f"v{i}--model" for i in range(variants)]}]
        path = tmp_path / "experiment.yaml"
        write_experiment(path, config)
        return path, config
    return make


def write_experiment(path, config):
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


@contextmanager
def edit_registry(path, kind):
    """Edit a real registry using the same schema as production configuration."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    target = (path.parent / Path(config["registry"][kind])).resolve()
    value = yaml.safe_load(target.read_text(encoding="utf-8"))
    yield value
    target.write_text(yaml.safe_dump(value), encoding="utf-8")
