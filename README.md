# ragcheck

Test a RAG or document Q&A system against a labeled question set, and catch regressions when you change a prompt, a model or a retriever.

You write questions with the sources and facts a correct answer must contain. `ragcheck` calls your system, scores every answer, writes a JSON file and an HTML report, and can fail a CI job when quality drops.

## Does it catch bad answers?

A green test run only means something if a bad answer would have turned it red. `ragcheck audit` takes the answers that passed, breaks each one on purpose, and counts how many breaks the checks catch.

Measured on [DocQA](https://github.com/sai-charan1/enterprise-rag-analyst), a RAG app with 71 hand-written questions (56 pass, and those are the ones broken):

| Injected fault | Without the two new checks | With them |
|---|---|---|
| Number changed | 38/41 | 40/41 |
| Invented sentence added | 17/45 | 45/45 |
| Answer from another question | 44/45 | 44/45 |
| Wrong source cited | 45/45 | 45/45 |
| Citations dropped | 45/45 | 45/45 |
| Refused a good question | 45/45 | 45/45 |
| Answered an unanswerable one | 11/11 | 11/11 |
| Negation inserted | 0/37 | **0/37** |
| **Total** | **245/314 (78%)** | **275/314 (88%)** |

Most production traffic has no answer key. On the 55 answerable questions with the labels removed, the total goes from 123/315 (39%) to 195/315 (62%), and changed numbers go from 0/42 to 40/42.

How to read this:

* The two new checks (numbers, and the least supported sentence) were written after looking at what the audit missed on this same data. Expect lower numbers on yours, and run the audit there.
* DocQA copies sentences out of its documents. A system that paraphrases will get more false alarms from the grounding checks. That rate has not been measured.
* The total depends on which faults are in the mix. The per-fault rows matter more.
* Word matching cannot see negation: "is not covered" shares every word with "is covered". That is what the optional LLM judge is for.

Reproduce it:

```bash
git clone https://github.com/sai-charan1/enterprise-rag-analyst ../enterprise-rag-analyst
pip install -r ../enterprise-rag-analyst/requirements.txt
ragcheck audit --cases benchmarks/docqa_cases.jsonl --callable benchmarks/docqa_target.py:hybrid
ragcheck audit --cases benchmarks/docqa_unlabeled.jsonl --callable benchmarks/docqa_target.py:hybrid
# add --no-number-check --no-sentence-check for the middle column
```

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
 "citations": [{"source": "refunds.md", "text": "Refunds are issued within 5 business days."}],
 "refused": false}
```

`citations` can also be a list of plain source names, best first. Grounding is skipped when no citation has text. `refused` is optional: without it, ragcheck looks for phrases such as "could not find".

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
| `expect_refusal` | no | `true` for a question the documents do not answer. Passes only if the system refuses |

## What counts as a pass

A case passes only if all of these hold:

1. The call did not fail.
2. At least one citation came back (turn off with `--allow-no-citations`).
3. Every expected source was cited (source recall is 1.0).
4. Every required term is in the answer, and no forbidden term is.
5. Grounding is at or above `--grounding-threshold` (default 0.5).
6. If the case sets `min_answer_f1`, the answer's token F1 against `expected_answer` meets it.
7. Every number in the answer appears in the cited text or the question (turn off with `--no-number-check`).
8. The least supported sentence also meets the grounding threshold (turn off with `--no-sentence-check`).
9. If a judge is configured, it agrees. It is called only when everything above passes.

A case with `expect_refusal` skips all of this and passes only if the system refuses.

Grounding is the share of the answer's content words that also appear in the cited text. It is a cheap lexical check. It catches answers that wander far from their evidence. It does not prove an answer is faithful, and a paraphrase can score low, so tune the threshold on your own data.

The summary also reports a 95% interval on the pass rate, source precision and recall, MRR, nDCG, correct and false refusal rates, term coverage, and latency p50, p95 and max.

## Is a change real or noise?

On a small question set, one flipped case can be luck. `compare` pairs the two runs case by case and prints an exact McNemar p-value and a bootstrap interval for the change:

```bash
ragcheck compare old/results.json new/results.json --max-p 0.05
```

Without `--max-p`, any regression fails the command. With it, only a net loss that is unlikely to be chance does. On DocQA, hybrid search fixes 2 cases that keyword search fails and breaks none, but p is 0.5, so 71 questions are not enough to call it better.

## Optional LLM judge

```bash
export RAGCHECK_JUDGE_API_KEY=...
ragcheck run --cases cases.jsonl --url "$URL" --judge-url https://api.openai.com/v1/chat/completions --judge-model MODEL
ragcheck calibrate ragcheck-out/results.json human_labels.jsonl
```

Works with any OpenAI-compatible endpoint. Verdicts are cached on disk by prompt, model and content. `calibrate` prints agreement and Cohen's kappa against labels you write, so you know how far to trust the judge. It covers only cases the judge saw, which are the ones that passed the cheap checks.

The judge is tested against a local fake server. It has not been measured with a real model yet, so no accuracy is claimed.

## Outputs

`results.json` (all scores), `report.html` (summary, per-tag counts, filter and search, expandable cases) and `junit.xml` (for any CI test dashboard).

## Use in CI

```bash
ragcheck run --cases cases.jsonl --url "$STAGING_URL" --fail-under 0.9
```

Exit codes: 0 ok, 1 quality gate failed, 2 bad input or the judge could not be used.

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
  compare.py   diff two runs, with a paired significance test
  stats.py     Wilson interval, exact McNemar, bootstrap, Cohen's kappa
  faults.py    fault injection for `ragcheck audit`
  judge.py     optional LLM judge
  report.py    results.json, report.html and junit.xml
  cli.py       command line
```

## Tests

```bash
pytest -q
```

The tests cover case validation, every metric, the pass rules, an HTTP target against a local server, parallel runs, report output, regression detection, the statistics against known values, fault injection, the judge against a fake server, and exit codes. CI runs lint, strict type checks and tests on Python 3.10 to 3.13, uses the GitHub Action on itself, and runs the DocQA audit.

## Limits

* Without the judge, scoring is lexical. It cannot judge meaning, and it misses negation.
* A number the system correctly computes from the evidence, such as a total, is flagged as unsupported.
* The `ragcheck` name on PyPI is an unrelated project. Install this one from GitHub.
* The case set is only as good as the questions you write. Start with 20 real questions from your users.
* Parallel runs (`--workers`) call your system concurrently. Check its rate limits first.

MIT license.
