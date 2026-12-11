"""Command line interface: ragcheck run | compare."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adapters import callable_target, http_target, load_callable
from .cases import CaseError, load_cases
from .compare import compare_runs
from .report import write_report
from .runner import Rules, run_cases


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ragcheck", description="Test a RAG system against labeled questions.")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a case file against a target")
    run.add_argument("--cases", required=True, help="JSONL file of test cases")
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", help="HTTP endpoint that accepts {'question': ...}")
    group.add_argument("--callable", dest="callable_spec", help="'module:function' or 'file.py:function'")
    run.add_argument("--header", action="append", default=[], help="extra HTTP header 'Name: value' (repeatable)")
    run.add_argument("--out", default="ragcheck-out", help="output directory")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--timeout", type=float, default=30.0)
    run.add_argument("--grounding-threshold", type=float, default=0.5)
    run.add_argument("--allow-no-citations", action="store_true")
    run.add_argument("--fail-under", type=float, default=None, help="exit 1 if pass rate is below this (0 to 1)")

    cmp_ = sub.add_parser("compare", help="compare two results.json files")
    cmp_.add_argument("baseline")
    cmp_.add_argument("current")
    return p


def _headers(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        name, sep, value = item.partition(":")
        if not sep or not name.strip():
            raise ValueError(f"bad header '{item}', expected 'Name: value'")
        out[name.strip()] = value.strip()
    return out


def _cmd_run(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases)
    if args.url:
        target = http_target(args.url, headers=_headers(args.header), timeout=args.timeout)
    else:
        target = callable_target(load_callable(args.callable_spec))
    rules = Rules(grounding_threshold=args.grounding_threshold, require_citations=not args.allow_no_citations)
    run = run_cases(cases, target, rules=rules, workers=args.workers)
    json_path, html_path = write_report(run, args.out)
    s = run["summary"]
    print(f"{s['passed']}/{s['total']} passed ({s['pass_rate'] * 100:.0f}%), "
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
    return 1 if diff["regressions"] else 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _cmd_run(args) if args.command == "run" else _cmd_compare(args)
    except (CaseError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
