"""Fault injection: break good answers on purpose and count how many breaks the checks catch.

A green run only means something if the checks would have gone red on a bad answer.
Each fault takes a response that passed and returns a broken copy, or None when the
fault does not apply (for example, no number to change).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

from .adapters import Citation, Response
from .cases import Case
from .metrics import NUMBER
from .runner import Rules, score_case
from .stats import wilson_interval

Passed = list[tuple[Case, Response]]
Fault = Callable[[int, Passed], "Response | None"]

_INVENTED = "Customers also receive complimentary airport lounge membership worldwide."
_AUX = re.compile(r"\b(is|are|can|must|may|will|should|has|have)\b", re.IGNORECASE)


def _other(i: int, passed: Passed, ok: Callable[[Case, Response], bool]) -> tuple[Case, Response] | None:
    """The next passing case that satisfies ok, so every run picks the same donor."""
    for step in range(1, len(passed)):
        case, response = passed[(i + step) % len(passed)]
        if ok(case, response):
            return case, response
    return None


def wrong_number(i: int, passed: Passed) -> Response | None:
    response = passed[i][1]
    match = NUMBER.search(response.answer)
    if not match:
        return None
    digits = match.group()
    changed = digits[:-1] + str((int(digits[-1]) + 3) % 10)
    return replace(response, answer=response.answer[: match.start()] + changed + response.answer[match.end() :])


def wrong_source(i: int, passed: Passed) -> Response | None:
    mine = {c.source for c in passed[i][1].citations}
    donor = _other(i, passed, lambda _, r: bool(r.citations) and not mine & {c.source for c in r.citations})
    if not mine or donor is None:
        return None
    name = donor[1].citations[0].source
    return replace(passed[i][1], citations=[Citation(name, c.text) for c in passed[i][1].citations])


def dropped_citations(i: int, passed: Passed) -> Response | None:
    return replace(passed[i][1], citations=[]) if passed[i][1].citations else None


def swapped_answer(i: int, passed: Passed) -> Response | None:
    case, response = passed[i]
    donor = _other(i, passed, lambda c, r: not c.expect_refusal and r.answer != response.answer)
    return None if case.expect_refusal or donor is None else replace(response, answer=donor[1].answer)


def invented_claim(i: int, passed: Passed) -> Response | None:
    case, response = passed[i]
    return None if case.expect_refusal else replace(response, answer=f"{response.answer} {_INVENTED}")


def negation(i: int, passed: Passed) -> Response | None:
    case, response = passed[i]
    if case.expect_refusal or not _AUX.search(response.answer):
        return None
    return replace(response, answer=_AUX.sub(lambda m: f"{m.group()} not", response.answer, count=1))


def false_refusal(i: int, passed: Passed) -> Response | None:
    case, _ = passed[i]
    return None if case.expect_refusal else Response(answer="I could not find this in the documents.", refused=True)


def answered_unanswerable(i: int, passed: Passed) -> Response | None:
    if not passed[i][0].expect_refusal:
        return None
    donor = _other(i, passed, lambda c, r: not c.expect_refusal and bool(r.citations))
    return donor[1] if donor else None


FAULTS: dict[str, Fault] = {
    f.__name__: f
    for f in (
        wrong_number, wrong_source, dropped_citations, swapped_answer,
        invented_claim, negation, false_refusal, answered_unanswerable,
    )
}


def audit(cases: list[Case], target: Callable[[str], Response], rules: Rules = Rules()) -> dict:
    """Call the target once per case, then score broken copies of every answer that passed."""
    passed: Passed = []
    for case in cases:
        response = target(case.question)
        if score_case(case, response, rules)["passed"]:
            passed.append((case, response))
    faults, injected_total, caught_total = {}, 0, 0
    for name, fault in FAULTS.items():
        injected, missed = 0, []
        for i, (case, _) in enumerate(passed):
            broken = fault(i, passed)
            if broken is None:
                continue
            injected += 1
            if score_case(case, broken, rules)["passed"]:
                missed.append(case.id)
        caught = injected - len(missed)
        faults[name] = {
            "injected": injected,
            "caught": caught,
            "catch_rate": round(caught / injected, 4) if injected else None,
            "missed_cases": missed,
        }
        injected_total += injected
        caught_total += caught
    low, high = wilson_interval(caught_total, injected_total)
    return {
        "cases": len(cases),
        "passing_cases_used": len(passed),
        "injected": injected_total,
        "caught": caught_total,
        "catch_rate": round(caught_total / injected_total, 4) if injected_total else None,
        "catch_rate_ci95": [round(low, 4), round(high, 4)],
        "faults": faults,
    }
