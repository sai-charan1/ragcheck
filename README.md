# ragcheck

Test a RAG or document Q&A system against a labeled question set, and catch regressions when you change a prompt, a model or a retriever.

You write questions with the sources and facts a correct answer must contain. `ragcheck` calls your system, scores every answer, writes a JSON file and an HTML report, and can fail a CI job when quality drops.

## Why

Changing one prompt can quietly break five other answers. Reading outputs by hand does not scale. A fixed question set with explicit pass rules turns "it feels worse" into a list of failing cases.

## Install

```bash
pip install -e ".[dev]"
```

No runtime dependencies. Python 3.10 or newer.

## Quick start

The repo ships a small demo system so you can see the output before wiring up your own.

```bash
ragcheck run --cases examples/cases.jsonl --callable examples/demo_system.py:answer --out out/v2
ragcheck run --cases examples/cases.jsonl --callable examples/demo_system.py:answer_v0 --out out/v0
ragcheck compare out/v2/results.json out/v0/results.json
```

Open `out/v2/report.html` for the report. `compare` lists cases that passed before and fail now, and exits with code 1 if there are any.

## Test your own system

An HTTP endpoint that takes `{"question": "..."}`:

```bash
ragcheck run --cases my_cases.jsonl --url http://localhost:8000/ask --header "Authorization: Bearer $TOKEN"
```

Or a Python function:

```bash
ragcheck run --cases my_cases.jsonl --callable my_app.rag:ask
```

Either one must return this shape:

```json
{"answer": "Refunds take 5 business days.",
 "citations": [{"source": "refunds.md", "text": "Refunds are issued within 5 business days."}]}
```

`citations` can also be a list of plain source names. Grounding is skipped when no citation has text.

## Case file

One JSON object per line. Lines starting with `#` are ignored.

| Field | Required | Meaning |
|---|---|---|
| `question` | yes | What to ask |
| `id` | no | Stable name used by `compare` (defaults to `case-N`) |
| `expected_sources` | no | Every one of these must be cited |
| `required_terms` | no | Every term must appear in the answer (case-insensitive) |
| `forbidden_terms` | no | None of these may appear |
| `tags` | no | Free labels; the report shows a pass count per tag |
| `expected_answer` | no | Reference answer. Scored as token F1 and shown in the report |
| `min_answer_f1` | no | Fail the case if F1 against `expected_answer` is below this (0 to 1) |

## What counts as a pass

A case passes only if all of these hold:

1. The call did not fail.
2. At least one citation came back (turn off with `--allow-no-citations`).
3. Every expected source was cited (source recall is 1.0).
4. Every required term is in the answer, and no forbidden term is.
5. Grounding is at or above `--grounding-threshold` (default 0.5).
6. If the case sets `min_answer_f1`, the answer's token F1 against `expected_answer` meets it.

Grounding is the share of the answer's content words that also appear in the cited text. It is a cheap lexical check. It catches answers that wander far from their evidence. It does not prove an answer is faithful, and a paraphrase can score low, so tune the threshold on your own data.

The summary also reports mean source precision, mean source recall, term coverage, and latency p50, p95 and max.

## Outputs

`results.json` (all scores), `report.html` (summary, per-tag counts, filter and search, expandable cases) and `junit.xml` (for any CI test dashboard).

## Use in CI

```bash
ragcheck run --cases cases.jsonl --url "$STAGING_URL" --fail-under 0.9
```

Exit codes: 0 ok, 1 quality gate failed, 2 bad input.

As a GitHub Action:

```yaml
- uses: sai-charan1/ragcheck@main
  with:
    cases: tests/cases.jsonl
    url: ${{ secrets.STAGING_URL }}/ask
    fail-under: "0.9"
```

The action uploads the report as a build artifact, even when the gate fails.

## Layout

```
src/ragcheck/
  cases.py     load and validate the case file
  adapters.py  HTTP and Python targets, response validation
  metrics.py   scoring functions
  runner.py    run cases, apply pass rules, summarize
  compare.py   diff two runs
  report.py    results.json, report.html and junit.xml
  cli.py       command line
```

## Tests

```bash
pytest -q
```

The tests cover case validation, every metric, the pass rules, an HTTP target against a local server, parallel runs, report output, regression detection and exit codes.

## Limits

* Scoring is lexical. It does not use an LLM judge, so it cannot judge meaning.
* The case set is only as good as the questions you write. Start with 20 real questions from your users.
* Parallel runs (`--workers`) call your system concurrently. Check its rate limits first.

MIT license.
