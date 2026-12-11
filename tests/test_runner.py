from ragcheck.adapters import Citation, Response, callable_target
from ragcheck.cases import Case
from ragcheck.runner import Rules, run_cases, score_case


def resp(answer="", sources=(), texts=None, error=None):
    texts = texts or [""] * len(sources)
    return Response(answer=answer, citations=[Citation(s, t) for s, t in zip(sources, texts)], error=error)


CASE = Case(id="c1", question="q", expected_sources=("a.md",), required_terms=("5 days",), forbidden_terms=("never",))


def test_passes_when_everything_matches():
    r = score_case(CASE, resp("Refunds take 5 days", ["a.md"], ["refunds take 5 days"]), Rules())
    assert r["passed"] and r["reasons"] == []


def test_fails_on_each_rule():
    assert "no citations returned" in score_case(Case("c", "q"), resp("x"), Rules())["reasons"]
    assert any("missing expected" in x for x in score_case(CASE, resp("5 days", ["b.md"]), Rules())["reasons"])
    assert any("missing terms" in x for x in score_case(CASE, resp("soon", ["a.md"]), Rules())["reasons"])
    assert any("forbidden" in x for x in score_case(CASE, resp("5 days never", ["a.md"]), Rules())["reasons"])


def test_weak_grounding_fails():
    r = score_case(
        Case("c", "q"),
        resp("Cryptocurrency settlement happens instantly overnight", ["a.md"], ["Refunds go to the card"]),
        Rules(grounding_threshold=0.5),
    )
    assert not r["passed"] and any("weak grounding" in x for x in r["reasons"])


def test_error_is_reported_and_not_scored_further():
    r = score_case(CASE, resp(error="Timeout: slow"), Rules())
    assert not r["passed"] and r["reasons"] == ["call failed: Timeout: slow"]


def test_allow_no_citations():
    assert score_case(Case("c", "q"), resp("fine"), Rules(require_citations=False))["passed"]


def test_run_cases_summary_and_exception_handling():
    cases = [Case("ok", "good"), Case("boom", "bad")]

    def system(q):
        if q == "bad":
            raise RuntimeError("down")
        return {"answer": "fine", "citations": [{"source": "a.md", "text": "fine"}]}

    run = run_cases(cases, callable_target(system))
    assert run["summary"]["total"] == 2
    assert run["summary"]["passed"] == 1
    assert run["summary"]["errors"] == 1
    assert run["summary"]["pass_rate"] == 0.5
    assert [r["id"] for r in run["results"]] == ["ok", "boom"]


def test_parallel_run_keeps_order():
    cases = [Case(f"c{i}", f"q{i}") for i in range(8)]
    target = callable_target(lambda q: {"answer": q, "citations": ["a.md"]})
    run = run_cases(cases, target, workers=4)
    assert [r["id"] for r in run["results"]] == [f"c{i}" for i in range(8)]


def test_bad_shape_becomes_error():
    run = run_cases([Case("c", "q")], callable_target(lambda q: {"no_answer": 1}))
    assert run["results"][0]["error"].startswith("ValueError")


def test_answer_f1_gate_and_tag_summary():
    from ragcheck.runner import summarize

    case = Case(id="c", question="q", expected_answer="refunds take five business days", min_answer_f1=0.8, tags=("refunds",))
    bad = score_case(case, resp("Shipping is free", ["a.md"], ["shipping is free"]), Rules())
    assert not bad["passed"] and any("differs from reference" in x for x in bad["reasons"])
    good = score_case(case, resp("Refunds take five business days", ["a.md"], ["refunds take five business days"]), Rules())
    assert good["passed"] and good["answer_f1"] == 1.0
    s = summarize([good, bad])
    assert s["by_tag"]["refunds"] == {"total": 2, "passed": 1, "pass_rate": 0.5}
    assert s["mean_answer_f1"] is not None
