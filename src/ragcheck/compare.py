"""Compare two result files to catch regressions between versions of a system."""

from __future__ import annotations

_METRICS = (
    "pass_rate",
    "mean_source_recall",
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
    return {
        "regressions": regressions,
        "fixes": fixes,
        "only_in_baseline": sorted(base.keys() - cur.keys()),
        "only_in_current": sorted(cur.keys() - base.keys()),
        "metrics": deltas,
    }
