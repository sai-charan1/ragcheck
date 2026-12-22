"""Run cases against a target and score each result."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .adapters import Response
from .cases import Case
from .metrics import (
    answer_f1,
    forbidden_hits,
    grounding_score,
    looks_like_refusal,
    percentile,
    rank_scores,
    source_scores,
    term_coverage,
    unsupported_numbers,
    weakest_sentence,
)
from .stats import wilson_interval

if TYPE_CHECKING:
    from .judge import Judge


@dataclass(frozen=True)
class Rules:
    """What counts as a pass."""

    grounding_threshold: float = 0.5
    require_citations: bool = True
    check_numbers: bool = True
    check_sentences: bool = True


def score_case(case: Case, response: Response, rules: Rules, judge: Judge | None = None) -> dict:
    reasons: list[str] = []
    cited = [c.source for c in response.citations]
    precision, recall = source_scores(cited, case.expected_sources)
    reciprocal_rank, ndcg = rank_scores(cited, case.expected_sources)
    refused = response.refused if response.refused is not None else looks_like_refusal(response.answer)
    verdict = None
    coverage, missing = term_coverage(response.answer, case.required_terms)
    forbidden = forbidden_hits(response.answer, case.forbidden_terms)
    texts = [c.text for c in response.citations if c.text]
    grounding = grounding_score(response.answer, texts) if texts else None
    f1 = answer_f1(response.answer, case.expected_answer) if case.expected_answer and not response.error else None

    weakest = weakest_sentence(response.answer, texts) if texts else None
    bad_numbers = unsupported_numbers(response.answer, [*texts, case.question]) if texts else []

    if response.error:
        reasons.append(f"call failed: {response.error}")
    elif case.expect_refusal:
        if not refused:
            reasons.append("answered a question the documents do not cover")
    elif refused and response.refused is not None:
        reasons.append("refused a question the documents answer")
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
        elif rules.check_sentences and weakest and weakest[0] < rules.grounding_threshold:
            reasons.append(f"unsupported sentence ({weakest[0]:.2f}): {weakest[1]}")
        if rules.check_numbers and bad_numbers:
            reasons.append("numbers not in the cited text: " + ", ".join(bad_numbers))
        if judge is not None and not reasons:  # only pay for the judge when the cheap checks pass
            verdict = judge(case, response)
            if not verdict.supported:
                reasons.append(f"judge: {verdict.reason or 'answer not supported'}")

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
        "reciprocal_rank": reciprocal_rank,
        "ndcg": ndcg,
        "expect_refusal": case.expect_refusal,
        "refused": None if response.error else refused,
        "weakest_sentence_grounding": weakest[0] if weakest else None,
        "unsupported_numbers": bad_numbers,
        "judge_supported": verdict.supported if verdict else None,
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
    low, high = wilson_interval(passed, len(results))
    should_refuse = [r for r in results if r["expect_refusal"] and not r["error"]]
    should_answer = [r for r in results if not r["expect_refusal"] and not r["error"]]
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "pass_rate_ci95": [round(low, 4), round(high, 4)],
        "errors": sum(1 for r in results if r["error"]),
        "correct_refusal_rate": _mean([float(r["refused"]) for r in should_refuse]),
        "false_refusal_rate": _mean([float(r["refused"]) for r in should_answer]),
        "mrr": _mean([r["reciprocal_rank"] for r in results]),
        "mean_ndcg": _mean([r["ndcg"] for r in results]),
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
    judge: Judge | None = None,
) -> dict:
    if workers < 1:
        raise ValueError("workers must be at least 1")

    def one(case: Case) -> dict:
        return score_case(case, target(case.question), rules, judge)

    if workers == 1:
        results = [one(c) for c in cases]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one, cases))  # keeps input order
    return {
        "rules": {
            "grounding_threshold": rules.grounding_threshold,
            "require_citations": rules.require_citations,
            "check_numbers": rules.check_numbers,
            "check_sentences": rules.check_sentences,
            "judge_model": judge.model if judge else None,
        },
        "summary": summarize(results),
        "results": results,
    }
