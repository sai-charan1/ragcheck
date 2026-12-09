import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ragcheck.adapters import http_target, load_callable, parse_payload
from conftest import EXAMPLES


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["question"] == "fail":
            self.send_response(500)
            self.end_headers()
            return
        payload = {"answer": f"echo {body['question']}", "citations": [{"source": "s.md", "text": "t"}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_http_target_success(server):
    r = http_target(server)("hello")
    assert r.error is None and r.answer == "echo hello"
    assert r.citations[0].source == "s.md" and r.latency_s > 0


def test_http_target_reports_http_error(server):
    r = http_target(server)("fail")
    assert r.error == "RuntimeError: HTTP 500"


def test_http_target_connection_refused():
    assert http_target("http://127.0.0.1:9", timeout=1)("x").error is not None


def test_parse_payload_validation():
    assert parse_payload({"answer": "a", "citations": ["x.md"]}).citations[0].source == "x.md"
    with pytest.raises(ValueError):
        parse_payload([])
    with pytest.raises(ValueError):
        parse_payload({"answer": "a", "citations": [{"text": "no source"}]})


def test_load_callable_from_file_and_errors():
    fn = load_callable(f"{EXAMPLES / 'demo_system.py'}:answer")
    assert "answer" in fn("How long do refunds take?")
    with pytest.raises(ValueError):
        load_callable("no_colon")
    with pytest.raises(ValueError):
        load_callable(f"{EXAMPLES / 'demo_system.py'}:missing")
