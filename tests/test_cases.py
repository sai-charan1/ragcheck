import pytest

from ragcheck.cases import CaseError, load_cases


def write(tmp_path, text):
    p = tmp_path / "cases.jsonl"
    p.write_text(text, encoding="utf-8")
    return p


def test_loads_cases_and_skips_comments(tmp_path):
    p = write(tmp_path, '# note\n{"id":"a","question":"q?","expected_sources":["x.md"]}\n\n{"question":"second"}\n')
    cases = load_cases(p)
    assert [c.id for c in cases] == ["a", "case-2"]
    assert cases[0].expected_sources == ("x.md",)


def test_rejects_bad_json_with_line_number(tmp_path):
    with pytest.raises(CaseError, match="line 2"):
        load_cases(write(tmp_path, '{"question":"ok"}\n{bad\n'))


def test_rejects_missing_question(tmp_path):
    with pytest.raises(CaseError, match="question"):
        load_cases(write(tmp_path, '{"id":"a"}\n'))


def test_rejects_duplicate_ids(tmp_path):
    with pytest.raises(CaseError, match="duplicate"):
        load_cases(write(tmp_path, '{"id":"a","question":"1"}\n{"id":"a","question":"2"}\n'))


def test_rejects_non_list_terms(tmp_path):
    with pytest.raises(CaseError, match="list of strings"):
        load_cases(write(tmp_path, '{"question":"1","required_terms":"x"}\n'))


def test_rejects_empty_file(tmp_path):
    with pytest.raises(CaseError, match="no cases"):
        load_cases(write(tmp_path, "# only a comment\n"))


def test_expected_answer_and_threshold(tmp_path):
    f = tmp_path / "c.jsonl"
    f.write_text('{"question": "q", "expected_answer": "five days", "min_answer_f1": 0.5}\n')
    c = load_cases(f)[0]
    assert c.expected_answer == "five days" and c.min_answer_f1 == 0.5


def test_threshold_needs_expected_answer_and_valid_range(tmp_path):
    import pytest as _pytest

    f = tmp_path / "c.jsonl"
    f.write_text('{"question": "q", "min_answer_f1": 0.5}\n')
    with _pytest.raises(CaseError):
        load_cases(f)
    f.write_text('{"question": "q", "expected_answer": "a", "min_answer_f1": 2}\n')
    with _pytest.raises(CaseError):
        load_cases(f)
