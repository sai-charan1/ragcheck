# Changelog

## 0.3.0
- `ragcheck audit`: break passing answers on purpose and count how many breaks the checks catch
- New checks: numbers missing from the evidence, and the least supported sentence of an answer
- Refusal testing: `expect_refusal` cases, correct and false refusal rates
- `compare` reports an exact McNemar p-value and a bootstrap interval; `--max-p` gates on them
- 95% Wilson interval on the pass rate, plus MRR and nDCG for cited sources
- Optional LLM judge with a disk cache, and `ragcheck calibrate` to compare it with human labels
- Fixed: the GitHub Action installed an unrelated PyPI package with the same name. It now installs this repo
- Fixed: action inputs are passed through environment variables, not pasted into the shell script
- Changed: the two new checks are on by default, so a run can fail where 0.2.0 passed.
  Use `--no-number-check` and `--no-sentence-check` for the old rules

## 0.2.0
- Reference answers: `expected_answer` with token-F1 scoring and a per-case `min_answer_f1` gate
- Per-tag pass counts in the summary
- New HTML report: pass-rate ring, filter and search, expandable cases with answers and reasons, dark mode
- `junit.xml` output for CI dashboards
- GitHub Action (`action.yml`)
- Package metadata for PyPI

## 0.1.0
- First release: HTTP and Python targets, lexical metrics, compare, CI exit codes
