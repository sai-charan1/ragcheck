"""Test case loading. One JSON object per line."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class CaseError(ValueError):
    """Raised when a case file is malformed."""


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    expected_sources: tuple[str, ...] = ()
    required_terms: tuple[str, ...] = ()
    forbidden_terms: tuple[str, ...] = ()
    tags: tuple[str, ...] = field(default=())
    expected_answer: str | None = None
    min_answer_f1: float | None = None
    expect_refusal: bool = False


def _str_list(value: object, name: str, line_no: int) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise CaseError(f"line {line_no}: '{name}' must be a list of strings")
    return tuple(value)


def load_cases(path: str | Path) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    text = Path(path).read_text(encoding="utf-8")
    for line_no, raw in enumerate(text.splitlines(), start=1):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CaseError(f"line {line_no}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise CaseError(f"line {line_no}: each case must be a JSON object")
        question = obj.get("question")
        if not isinstance(question, str) or not question.strip():
            raise CaseError(f"line {line_no}: 'question' is required")
        case_id = str(obj.get("id") or f"case-{len(cases) + 1}")
        if case_id in seen:
            raise CaseError(f"line {line_no}: duplicate id '{case_id}'")
        seen.add(case_id)
        expected_answer = obj.get("expected_answer")
        if expected_answer is not None and not isinstance(expected_answer, str):
            raise CaseError(f"line {line_no}: 'expected_answer' must be a string")
        min_f1 = obj.get("min_answer_f1")
        if min_f1 is not None:
            if isinstance(min_f1, bool) or not isinstance(min_f1, (int, float)) or not 0 <= min_f1 <= 1:
                raise CaseError(f"line {line_no}: 'min_answer_f1' must be a number between 0 and 1")
            if not expected_answer:
                raise CaseError(f"line {line_no}: 'min_answer_f1' needs 'expected_answer'")
        expect_refusal = obj.get("expect_refusal", False)
        if not isinstance(expect_refusal, bool):
            raise CaseError(f"line {line_no}: 'expect_refusal' must be true or false")
        if expect_refusal and (obj.get("expected_sources") or obj.get("required_terms") or expected_answer):
            raise CaseError(f"line {line_no}: 'expect_refusal' cannot be combined with an expected answer or source")
        cases.append(
            Case(
                id=case_id,
                question=question.strip(),
                expected_sources=_str_list(obj.get("expected_sources"), "expected_sources", line_no),
                required_terms=_str_list(obj.get("required_terms"), "required_terms", line_no),
                forbidden_terms=_str_list(obj.get("forbidden_terms"), "forbidden_terms", line_no),
                tags=_str_list(obj.get("tags"), "tags", line_no),
                expected_answer=expected_answer.strip() if expected_answer else None,
                min_answer_f1=float(min_f1) if min_f1 is not None else None,
                expect_refusal=expect_refusal,
            )
        )
    if not cases:
        raise CaseError("no cases found")
    return cases
