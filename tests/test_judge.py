"""The judge is tested against a local fake server. No real model is called."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ragcheck.adapters import Citation, Response, callable_target
from ragcheck.cases import Case
from ragcheck.cli import main
from ragcheck.judge import Judge, JudgeError, parse_verdict
from ragcheck.runner import run_cases

CASE = Case("c", "Is water damage covered?")
GOOD = Response(answer="Water damage is covered", citations=[Citation("w.md", "Water damage is not covered")])


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            httpd.seen.append((json.loads(body), self.headers.get("Authorization")))
            status, content = httpd.replies.pop(0) if len(httpd.replies) > 1 else httpd.replies[0]
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.seen, httpd.replies = [], [(200, '{"supported": false, "reason": "evidence says not covered"}')]
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def test_verdict_is_sent_cached_and_authenticated(server, tmp_path, monkeypatch):
    monkeypatch.setenv("RAGCHECK_JUDGE_API_KEY", "k")
    judge = Judge(server.url, "m", tmp_path)
    first, second = judge(CASE, GOOD), judge(CASE, GOOD)
    assert first.supported is False and not first.cached
    assert second.supported is False and second.cached and len(server.seen) == 1
    body, auth = server.seen[0]
    assert auth == "Bearer k" and body["temperature"] == 0
    assert json.loads(body["messages"][1]["content"])["evidence"][0]["text"] == "Water damage is not covered"
    Judge(server.url, "other", tmp_path)(CASE, GOOD)
    assert len(server.seen) == 2  # a different model does not reuse the verdict


def test_retries_a_rate_limit_but_not_a_bad_key(server):
    server.replies = [(429, ""), (200, '{"supported": true}')]
    assert Judge(server.url, "m", backoff_s=0)(CASE, GOOD).supported
    server.seen.clear()
    server.replies = [(401, "")]
    with pytest.raises(JudgeError, match="401"):
        Judge(server.url, "m", backoff_s=0)(CASE, GOOD)
    assert len(server.seen) == 1


@pytest.mark.parametrize("content", ["not json", "[]", "{}", '{"supported": "false"}'])
def test_unusable_verdicts_are_errors_not_passes(content):
    with pytest.raises(JudgeError):
        parse_verdict(content)


def test_judge_catches_negation_and_is_skipped_after_a_cheap_failure(server):
    payload = {"answer": GOOD.answer, "citations": [{"source": "w.md", "text": GOOD.citations[0].text}]}
    target = callable_target(lambda q: payload)
    judge = Judge(server.url, "m")
    assert run_cases([CASE], target)["results"][0]["passed"]
    result = run_cases([CASE], target, judge=judge)["results"][0]
    assert not result["passed"] and "judge: evidence says not covered" in result["reasons"]
    server.seen.clear()
    run_cases([Case("c", "q", required_terms=("absent",))], target, judge=judge)
    assert server.seen == []


def test_calibrate_reports_agreement(tmp_path, capsys):
    results, labels = tmp_path / "r.json", tmp_path / "l.jsonl"
    judged = {"a": True, "b": False, "c": True, "d": None}
    results.write_text(json.dumps({"results": [{"id": k, "judge_supported": v} for k, v in judged.items()]}))
    labels.write_text("\n".join(json.dumps({"id": k, "supported": v}) for k, v in {"a": True, "b": False, "c": False, "d": True}.items()))
    assert main(["calibrate", str(results), str(labels)]) == 0
    out = capsys.readouterr().out
    assert "cases: 3" in out and "agreement: 0.67" in out and "human rejected: c" in out
    labels.write_text('{"id": "a", "supported": "yes"}')
    assert main(["calibrate", str(results), str(labels)]) == 2


def test_judge_flags_must_be_paired():
    assert main(["run", "--cases", "examples/cases.jsonl", "--callable", "examples/demo_system.py:answer", "--judge-model", "m"]) == 2
