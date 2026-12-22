"""Command line interface: ragcheck run | compare | audit | calibrate."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from .adapters import Response, callable_target, http_target, load_callable
from .cases import CaseError, load_cases
from .compare import compare_runs
from .faults import audit
from .judge import Judge, JudgeError
from .report import write_report
from .runner import Rules, run_cases
from .stats import cohens_kappa


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ragcheck", description="Test a RAG system against labeled questions.")
    sub = p.add_subparsers(dest="command", required=True)

    target = argparse.ArgumentParser(add_help=False)
    target.add_argument("--cases", required=True, help="JSONL file of test cases")
    group = target.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", help="HTTP endpoint that accepts {'question': ...}")
    group.add_argument("--callable", dest="callable_spec", help="'module:function' or 'file.py:function'")
    target.add_argument("--header", action="append", default=[], help="extra HTTP header 'Name: value' (repeatable)")
    target.add_argument("--timeout", type=float, default=30.0)
    target.add_argument("--grounding-threshold", type=float, default=0.5)
    target.add_argument("--allow-no-citations", action="store_true")
    target.add_argument("--no-number-check", action="store_true", help="allow numbers that are not in the cited text")

    target.add_argument("--no-sentence-check", action="store_true", help="score grounding on the whole answer only")

    run = sub.add_parser("run", parents=[target], help="run a case file against a target")
    run.add_argument("--out", default="ragcheck-out", help="output directory")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--judge-url", help="OpenAI-compatible chat completions URL (key in RAGCHECK_JUDGE_API_KEY)")
    run.add_argument("--judge-model", help="model name for the judge")
    run.add_argument("--judge-cache", default=".ragcheck-cache", help="directory for cached verdicts")

    aud = sub.add_parser("audit", parents=[target], help="inject faults into passing answers and count how many are caught")
    aud.add_argument("--json", dest="json_out", help="also write the result to this file")
    aud.add_argument("--fail-under", type=float, default=None, help="exit 1 if the catch rate is below this (0 to 1)")
    run.add_argument("--fail-under", type=float, default=None, help="exit 1 if pass rate is below this (0 to 1)")

    cmp_ = sub.add_parser("compare", help="compare two results.json files")
    cmp_.add_argument("baseline")
    cmp_.add_argument("current")
    cmp_.add_argument("--max-p", type=float, default=None,
                      help="fail only if the net regression has an exact McNemar p-value at or below this")

    cal = sub.add_parser("calibrate", help="measure judge agreement with human labels")
    cal.add_argument("results", help="results.json from a run that used a judge")
    cal.add_argument("labels", help="JSONL of {'id': ..., 'supported': true/false} written by a person")
    return p


def _headers(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        name, sep, value = item.partition(":")
        if not sep or not name.strip():
            raise ValueError(f"bad header '{item}', expected 'Name: value'")
        out[name.strip()] = value.strip()
    return out


def _target(args: argparse.Namespace) -> Callable[[str], Response]:
    if args.url:
        return http_target(args.url, headers=_headers(args.header), timeout=args.timeout)
    return callable_target(load_callable(args.callable_spec))


def _rules(args: argparse.Namespace) -> Rules:
    return Rules(
        grounding_threshold=args.grounding_threshold,
        require_citations=not args.allow_no_citations,
        check_numbers=not args.no_number_check,
        check_sentences=not args.no_sentence_check,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    if bool(args.judge_url) != bool(args.judge_model):
        raise ValueError("--judge-url and --judge-model must be used together")
    judge = Judge(args.judge_url, args.judge_model, Path(args.judge_cache)) if args.judge_url else None
    run = run_cases(load_cases(args.cases), _target(args), rules=_rules(args), workers=args.workers, judge=judge)
    json_path, html_path = write_report(run, args.out)
    s = run["summary"]
    low, high = s["pass_rate_ci95"]
    print(f"{s['passed']}/{s['total']} passed ({s['pass_rate'] * 100:.0f}%, 95% CI {low * 100:.0f} to {high * 100:.0f}%), "
          f"{s['errors']} errors, p95 latency {s['latency_p95_s']:.2f}s")
    print(f"results: {json_path}\nreport:  {html_path}\njunit:   {json_path.parent / 'junit.xml'}")
    if args.fail_under is not None and s["pass_rate"] < args.fail_under:
        print(f"pass rate below {args.fail_under:.2f}", file=sys.stderr)
        return 1
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    current = json.loads(Path(args.current).read_text(encoding="utf-8"))
    diff = compare_runs(baseline, current)
    for name, d in diff["metrics"].items():
        change = "n/a" if d["change"] is None else f"{d['change']:+.4f}"
        print(f"{name:24} {d['before']} -> {d['after']} ({change})")
    print(f"fixed: {', '.join(diff['fixes']) or 'none'}")
    print(f"regressions: {', '.join(diff['regressions']) or 'none'}")
    print(f"paired p-value: {diff['p_value']}  pass rate change 95% CI: {diff['pass_rate_change_ci95']}")
    if args.max_p is None:
        return 1 if diff["regressions"] else 0
    net_loss = len(diff["regressions"]) > len(diff["fixes"])
    return 1 if net_loss and diff["p_value"] <= args.max_p else 0


def _cmd_audit(args: argparse.Namespace) -> int:
    result = audit(load_cases(args.cases), _target(args), _rules(args))
    if not result["injected"]:
        raise ValueError("no case passed, so there was nothing to break")
    print(f"{'fault':24} {'caught':>9}")
    for name, f in result["faults"].items():
        if f["injected"]:
            print(f"{name:24} {f['caught']:>4}/{f['injected']}")
    print(f"{'total':24} {result['caught']:>4}/{result['injected']} ({result['catch_rate'] * 100:.0f}%)")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 1 if args.fail_under is not None and result["catch_rate"] < args.fail_under else 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))["results"]
    judged = {r["id"]: r["judge_supported"] for r in results if r.get("judge_supported") is not None}
    human: dict[str, bool] = {}
    for line_no, line in enumerate(Path(args.labels).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or "id" not in item or not isinstance(item.get("supported"), bool):
            raise ValueError(f"labels line {line_no}: need 'id' and a true/false 'supported'")
        human[str(item["id"])] = item["supported"]
    ids = sorted(judged.keys() & human.keys())
    if not ids:
        raise ValueError("no case has both a judge verdict and a human label")
    j, h = [judged[i] for i in ids], [human[i] for i in ids]
    kappa = cohens_kappa(j, h)
    print(f"cases: {len(ids)}")
    print(f"agreement: {sum(x == y for x, y in zip(j, h)) / len(ids):.2f}")
    print(f"cohen's kappa: {'n/a (one rater used a single label)' if kappa is None else f'{kappa:.2f}'}")
    print(f"judge accepted, human rejected: {', '.join(i for i in ids if judged[i] and not human[i]) or 'none'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        commands = {"run": _cmd_run, "compare": _cmd_compare, "audit": _cmd_audit, "calibrate": _cmd_calibrate}
        return commands[args.command](args)
    except (CaseError, JudgeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
