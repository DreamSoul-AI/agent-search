"""Local HTTP protocol fixture; no paid service or real model is involved."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agentexp.api import Framework


def test_openai_compatible_transport_records_actual_request_and_usage(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/chat/completions"
            requests.append(data)
            body = json.dumps({"id": "test-completion", "object": "chat.completion", "created": 1, "model": "transport-fixture", "choices": [{"index": 0, "message": {"role": "assistant", "content": "fixture-result-9fa6"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("LOCAL_API_KEY", "local-protocol-fixture-not-a-secret")
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"id": "one", "input": "Solve fixture", "target": "fixture-result-9fa6"}), encoding="utf-8")
    config = {"name": "http-transport", "benchmark": {"plugin": "jsonl", "parameters": {"path": str(data)}}, "variants": [{"id": "a", "agent": {"plugin": "direct"}}], "shared": {"model": {"id": "openai-api/local/transport-fixture", "base_url": f"http://127.0.0.1:{server.server_port}/v1", "api": "chat_completions", "generation": {"temperature": 0, "max_tokens": 16}}}}
    try:
        framework = Framework(tmp_path / "ledger")
        experiment = framework.run(config)
        assert experiment["status"] == "completed", framework.status(experiment["id"])
        assert len(requests) == 1
        assert requests[0]["model"] == "transport-fixture"
        assert requests[0]["temperature"] == 0
        assert "fixture-result-9fa6" not in json.dumps(requests[0]["messages"])
        trial = framework.store.list("trial", experiment["id"])[0]
        attempt = framework.store.list("attempt", trial["id"])[0]
        assert attempt["score"]["value"] == 1
        call = next(e["data"] for e in framework.store.events(attempt["id"]) if e["kind"] == "model_call")
        assert call["usage"]["total_tokens"] == 14
        assert call["actual_model"] == "transport-fixture"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
