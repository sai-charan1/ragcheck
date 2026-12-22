import json

import pytest
from conftest import EXAMPLES

from ragcheck.adapters import Citation, Response, callable_target, parse_payload
from ragcheck.cases import Case, CaseError, load_cases
from ragcheck.cli import main
from ragcheck.faults import FAULTS, audit
from ragcheck.metrics import looks_like_refusal, rank_scores, unsupported_numbers, weakest_sentence
from ragcheck.runner import Rules, run_cases, score_case

TEXT = "Employees receive 24 days of annual leave, capped at 1,500 hours."


def resp(answer, refused=None):
    return Response(answer=answer, citations=[Citation("a.md", TEXT)], refused=refused)


def test_rank_scores_reward_a_higher_position():
    assert rank_scores(["a", "b"], ("a",)) == (1.0, 1.0)
    rr, ndcg = rank_scores(["x", "x", "a"], ("a",))  # the repeated source counts once
    assert rr == 0.5 and ndcg == pytest.approx(0.6309, abs=1e-4)
    assert rank_scores(["x"], ("a",)) == (0.0, 0.0)
    assert rank_scores(["x"], ()) == (None, None)


def test_changed_number_is_caught_only_by_the_number_check():
    wrong = resp("Employees receive 27 days of annual leave")
    assert any("27" in r for r in score_case(Case("c", "q"), wrong, Rules())["reasons"])
    assert score_case(Case("c", "q"), wrong, Rules(check_numbers=False))["passed"]


def test_number_formats_citation_tags_and_question_numbers_are_not_false_alarms():
    assert unsupported_numbers("Capped at 1500 hours [policy.pdf p.7]", [TEXT]) == []
    assert score_case(Case("c", "Is 30 days allowed?"), resp("30 days is over the 24 days of annual leave"), Rules())["passed"]


def test_invented_sentence_is_not_averaged_away():
    answer = f"{TEXT} Customers also receive complimentary airport lounge membership."
    assert weakest_sentence(answer, [TEXT])[0] < 0.5
    assert score_case(Case("c", "q"), resp(answer), Rules(check_sentences=False))["passed"]
    assert any("unsupported sentence" in r for r in score_case(Case("c", "q"), resp(answer), Rules())["reasons"])
    assert weakest_sentence("Yes, that is right.", [TEXT]) is None


@pytest.mark.parametrize("text,expected", [
    ("I could not find this in the documents.", True),
    ("The documents do not contain this information.", True),
    ("I can't answer that.", True),
    ("Refunds take 5 days.", False),
    ("The warranty does not cover water damage.", False),
])
def test_refusal_phrases(text, expected):
    assert looks_like_refusal(text) is expected


def test_refusals_are_scored_in_both_directions():
    trap, normal = Case("t", "CEO salary?", expect_refusal=True), Case("n", "Leave?")
    assert score_case(trap, Response(answer="Not in the documents.", refused=True), Rules())["passed"]
    assert not score_case(trap, resp("Employees receive 24 days", refused=False), Rules())["passed"]
    assert not score_case(normal, Response(answer="No.", refused=True), Rules())["passed"]
    run = run_cases([trap, normal], callable_target(lambda q: {"answer": "No.", "refused": True}))
    assert run["summary"]["correct_refusal_rate"] == 1.0 and run["summary"]["false_refusal_rate"] == 1.0


def test_refusal_input_is_validated(tmp_path):
    with pytest.raises(ValueError):
        parse_payload({"answer": "x", "refused": "false"})
    path = tmp_path / "c.jsonl"
    path.write_text(json.dumps({"question": "q", "expect_refusal": True, "required_terms": ["x"]}))
    with pytest.raises(CaseError, match="cannot be combined"):
        load_cases(path)


def test_audit_counts_caught_and_missed_faults():
    result = audit(load_cases(EXAMPLES / "cases.jsonl"), callable_target(_demo()))
    assert set(result["faults"]) == set(FAULTS)
    assert result["faults"]["wrong_source"]["catch_rate"] == 1.0
    assert result["faults"]["dropped_citations"]["catch_rate"] == 1.0
    assert result["faults"]["answered_unanswerable"]["catch_rate"] is None  # no refusal case in the demo set
    assert result["faults"]["negation"]["caught"] == 0  # known blind spot of word matching
    assert result["caught"] == sum(f["caught"] for f in result["faults"].values())
    assert result["caught"] + sum(len(f["missed_cases"]) for f in result["faults"].values()) == result["injected"]


def test_audit_command_gate_and_output(tmp_path, capsys):
    base = ["audit", "--cases", str(EXAMPLES / "cases.jsonl"), "--callable", f"{EXAMPLES / 'demo_system.py'}:answer"]
    out = tmp_path / "audit.json"
    assert main([*base, "--json", str(out)]) == 0
    assert json.loads(out.read_text())["injected"] > 0 and "wrong_number" in capsys.readouterr().out
    assert main([*base, "--fail-under", "1"]) == 1


def test_audit_with_nothing_passing_is_an_error(tmp_path):
    cases = tmp_path / "c.jsonl"
    cases.write_text('{"question": "zebra", "required_terms": ["nope"]}')
    assert main(["audit", "--cases", str(cases), "--callable", f"{EXAMPLES / 'demo_system.py'}:answer"]) == 2


def _demo():
    from ragcheck.adapters import load_callable

    return load_callable(f"{EXAMPLES / 'demo_system.py'}:answer")
