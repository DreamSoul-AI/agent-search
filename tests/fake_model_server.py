"""Lifecycle test process; does not load weights or perform inference."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int)
parser.add_argument("--alias")
parser.add_argument("--ctx-size", type=int)
parser.add_argument("--parallel", type=int, default=1)
args, _ = parser.parse_known_args()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        payload = {"status": "ok"}
        if self.path == "/props":
            context = args.ctx_size if args.parallel == -1 else args.ctx_size // args.parallel
            payload = {"default_generation_settings": {"n_ctx": context}}
        elif self.path == "/v1/models":
            payload = {"data": [{"id": args.alias}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
