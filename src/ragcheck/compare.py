"""Compare two result files to catch regressions between versions of a system."""

from __future__ import annotations

from .stats import bootstrap_mean_ci, mcnemar_exact

_METRICS = (
    "pass_rate",
    "mean_source_recall",
    "mrr",
    "mean_ndcg",
    "correct_refusal_rate",
    "false_refusal_rate",
    "mean_source_precision",
    "mean_term_coverage",
    "mean_grounding",
    "mean_answer_f1",
    "latency_p95_s",
)


def compare_runs(baseline: dict, current: dict) -> dict:
    base = {r["id"]: r for r in baseline["results"]}
    cur = {r["id"]: r for r in current["results"]}
    regressions = sorted(i for i in base.keys() & cur.keys() if base[i]["passed"] and not cur[i]["passed"])
    fixes = sorted(i for i in base.keys() & cur.keys() if not base[i]["passed"] and cur[i]["passed"])
    deltas = {}
    for name in _METRICS:
        before, after = baseline["summary"].get(name), current["summary"].get(name)
        deltas[name] = {
            "before": before,
            "after": after,
            "change": round(after - before, 4) if before is not None and after is not None else None,
        }
    shared = sorted(base.keys() & cur.keys())
    diffs = [float(cur[i]["passed"]) - float(base[i]["passed"]) for i in shared]
    ci = bootstrap_mean_ci(diffs)
    return {
        "regressions": regressions,
        "fixes": fixes,
        "p_value": round(mcnemar_exact(len(regressions), len(fixes)), 4),
        "pass_rate_change": round(sum(diffs) / len(diffs), 4) if diffs else None,
        "pass_rate_change_ci95": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
        "only_in_baseline": sorted(base.keys() - cur.keys()),
        "only_in_current": sorted(cur.keys() - base.keys()),
        "metrics": deltas,
    }
