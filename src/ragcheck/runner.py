"""Run cases against a target and score each result."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from .adapters import Response
from .cases import Case
from .metrics import (
    answer_f1,
    forbidden_hits,
    grounding_score,
    percentile,
    source_scores,
    term_coverage,
)


@dataclass(frozen=True)
class Rules:
    """What counts as a pass."""

    grounding_threshold: float = 0.5
    require_citations: bool = True


def score_case(case: Case, response: Response, rules: Rules) -> dict:
    reasons: list[str] = []
    cited = [c.source for c in response.citations]
    precision, recall = source_scores(cited, case.expected_sources)
    coverage, missing = term_coverage(response.answer, case.required_terms)
    forbidden = forbidden_hits(response.answer, case.forbidden_terms)
    texts = [c.text for c in response.citations if c.text]
    grounding = grounding_score(response.answer, texts) if texts else None
    f1 = answer_f1(response.answer, case.expected_answer) if case.expected_answer and not response.error else None

    if response.error:
        reasons.append(f"call failed: {response.error}")
    else:
        if rules.require_citations and not cited:
            reasons.append("no citations returned")
        if recall is not None and recall < 1.0:
            reasons.append(f"missing expected sources (recall {recall:.2f})")
        if missing:
            reasons.append("missing terms: " + ", ".join(missing))
        if forbidden:
            reasons.append("forbidden terms present: " + ", ".join(forbidden))
        if f1 is not None and case.min_answer_f1 is not None and f1 < case.min_answer_f1:
            reasons.append(f"answer differs from reference (f1 {f1:.2f} < {case.min_answer_f1:.2f})")
        if grounding is not None and grounding < rules.grounding_threshold:
            reasons.append(f"weak grounding ({grounding:.2f} < {rules.grounding_threshold:.2f})")

    return {
        "id": case.id,
        "question": case.question,
        "tags": list(case.tags),
        "passed": not reasons,
        "reasons": reasons,
        "answer": response.answer,
        "cited_sources": cited,
        "source_precision": precision,
        "source_recall": recall,
        "term_coverage": coverage,
        "grounding": grounding,
        "answer_f1": f1,
        "expected_answer": case.expected_answer,
        "latency_s": round(response.latency_s, 4),
        "error": response.error,
    }


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def _by_tag(results: list[dict]) -> dict:
    tags: dict[str, list[bool]] = {}
    for r in results:
        for t in r["tags"]:
            tags.setdefault(t, []).append(r["passed"])
    return {t: {"total": len(v), "passed": sum(v), "pass_rate": round(sum(v) / len(v), 4)} for t, v in sorted(tags.items())}


def summarize(results: list[dict]) -> dict:
    latencies = [r["latency_s"] for r in results if not r["error"]]
    passed = sum(1 for r in results if r["passed"])
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "errors": sum(1 for r in results if r["error"]),
        "mean_source_precision": _mean([r["source_precision"] for r in results]),
        "mean_source_recall": _mean([r["source_recall"] for r in results]),
        "mean_term_coverage": _mean([r["term_coverage"] for r in results]),
        "mean_grounding": _mean([r["grounding"] for r in results]),
        "mean_answer_f1": _mean([r["answer_f1"] for r in results]),
        "latency_p50_s": round(percentile(latencies, 50), 4),
        "latency_p95_s": round(percentile(latencies, 95), 4),
        "latency_max_s": round(max(latencies), 4) if latencies else 0.0,
        "by_tag": _by_tag(results),
    }


def run_cases(
    cases: list[Case],
    target: Callable[[str], Response],
    rules: Rules = Rules(),
    workers: int = 1,
) -> dict:
    if workers < 1:
        raise ValueError("workers must be at least 1")

    def one(case: Case) -> dict:
        return score_case(case, target(case.question), rules)

    if workers == 1:
        results = [one(c) for c in cases]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one, cases))  # keeps input order
    return {
        "rules": {
            "grounding_threshold": rules.grounding_threshold,
            "require_citations": rules.require_citations,
        },
        "summary": summarize(results),
        "results": results,
    }
