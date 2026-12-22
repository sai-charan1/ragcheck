import json

from conftest import EXAMPLES

from ragcheck.cli import main
from ragcheck.compare import compare_runs

CASES = str(EXAMPLES / "cases.jsonl")


def run_cli(tmp_path, name, fn):
    out = tmp_path / name
    code = main(["run", "--cases", CASES, "--callable", f"{EXAMPLES / 'demo_system.py'}:{fn}", "--out", str(out)])
    return code, out / "results.json"


def test_demo_system_passes_all_cases_and_writes_reports(tmp_path):
    code, results = run_cli(tmp_path, "good", "answer")
    data = json.loads(results.read_text())
    assert code == 0
    assert data["summary"]["total"] == 7 and data["summary"]["pass_rate"] == 1.0
    assert (results.parent / "report.html").read_text().startswith("<!doctype html>")


def test_weaker_variant_regresses_against_baseline(tmp_path):
    _, base = run_cli(tmp_path, "base", "answer")
    _, cur = run_cli(tmp_path, "cur", "answer_v0")
    diff = compare_runs(json.loads(base.read_text()), json.loads(cur.read_text()))
    # the first-sentence variant loses facts that sit in later sentences
    assert {"refund-digital", "express-cost", "reset-expiry", "water-damage"} <= set(diff["regressions"])
    assert diff["metrics"]["pass_rate"]["change"] < 0
    assert main(["compare", str(base), str(cur)]) == 1


def test_compare_detects_regression(tmp_path):
    good = {"summary": {"pass_rate": 1.0}, "results": [{"id": "a", "passed": True}]}
    bad = {"summary": {"pass_rate": 0.0}, "results": [{"id": "a", "passed": False}]}
    diff = compare_runs(good, bad)
    assert diff["regressions"] == ["a"] and diff["metrics"]["pass_rate"]["change"] == -1.0
    g, b = tmp_path / "g.json", tmp_path / "b.json"
    g.write_text(json.dumps(good))
    b.write_text(json.dumps(bad))
    assert main(["compare", str(g), str(b)]) == 1


def test_fail_under_sets_exit_code(tmp_path):
    cases = tmp_path / "c.jsonl"
    cases.write_text('{"id":"x","question":"unknown topic zebra","expected_sources":["nope.md"]}\n')
    code = main(["run", "--cases", str(cases), "--callable", f"{EXAMPLES / 'demo_system.py'}:answer",
                 "--out", str(tmp_path / "o"), "--fail-under", "0.9"])
    assert code == 1


def test_bad_input_exits_2(tmp_path, capsys):
    assert main(["run", "--cases", str(tmp_path / "missing.jsonl"), "--callable", "x.py:f"]) == 2
    assert "error:" in capsys.readouterr().err


def test_report_files_include_junit_and_filters(tmp_path):
    import xml.etree.ElementTree as ET

    from ragcheck.cli import main

    code = main(["run", "--cases", "examples/cases.jsonl", "--callable", "examples/demo_system.py:answer_v0", "--out", str(tmp_path)])
    assert code == 0
    root = ET.parse(tmp_path / "junit.xml").getroot()
    assert int(root.attrib["tests"]) == 7 and int(root.attrib["failures"]) > 0
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert 'data-f="fail"' in page and "Why it failed" in page
