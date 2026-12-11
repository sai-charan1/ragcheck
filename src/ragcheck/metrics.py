"""Scoring functions. All are plain functions so they are easy to test."""

from __future__ import annotations

import math
import re

_STOPWORDS = frozenset(
    "the and for are but not you all can had her was one our out has have this that with from they been "
    "will would there their what which when where who how why does did into than then them these those "
    "your about after also any each more most other some such only over very just like".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokens(text) if len(t) > 3 and t not in _STOPWORDS}


def source_scores(cited: list[str], expected: tuple[str, ...]) -> tuple[float | None, float | None]:
    """Precision and recall of cited sources against expected ones.

    Returns (None, None) when the case lists no expected sources, so the
    metric is skipped instead of counted as a perfect score.
    """
    if not expected:
        return None, None
    cited_set, expected_set = set(cited), set(expected)
    hits = len(cited_set & expected_set)
    precision = hits / len(cited_set) if cited_set else 0.0
    recall = hits / len(expected_set)
    return precision, recall


def term_coverage(answer: str, required: tuple[str, ...]) -> tuple[float | None, list[str]]:
    """Share of required terms found in the answer, and the missing ones."""
    if not required:
        return None, []
    lowered = answer.lower()
    missing = [t for t in required if t.lower() not in lowered]
    return (len(required) - len(missing)) / len(required), missing


def forbidden_hits(answer: str, forbidden: tuple[str, ...]) -> list[str]:
    lowered = answer.lower()
    return [t for t in forbidden if t.lower() in lowered]


def grounding_score(answer: str, citation_texts: list[str]) -> float | None:
    """Heuristic: share of the answer's content words that appear in the cited text.

    This is a cheap lexical check, not a proof of faithfulness. It flags answers
    whose wording is mostly absent from the evidence. Returns None when the
    answer has no content words, 0.0 when it has words but no cited text.
    """
    answer_words = content_tokens(answer)
    if not answer_words:
        return None
    evidence: set[str] = set()
    for text in citation_texts:
        evidence |= content_tokens(text)
    if not evidence:
        return 0.0
    return len(answer_words & evidence) / len(answer_words)


def answer_f1(answer: str, expected: str) -> float:
    """Token-overlap F1 between an answer and a reference answer.

    Stopwords are dropped and repeated words count once per occurrence, so a
    short exact answer scores higher than a long answer that buries it.
    """
    a = [t for t in tokens(answer) if t not in _STOPWORDS]
    e = [t for t in tokens(expected) if t not in _STOPWORDS]
    if not a or not e:
        return 0.0
    remaining = list(e)
    common = 0
    for t in a:
        if t in remaining:
            remaining.remove(t)
            common += 1
    if common == 0:
        return 0.0
    precision, recall = common / len(a), common / len(e)
    return 2 * precision * recall / (precision + recall)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. Returns 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]
