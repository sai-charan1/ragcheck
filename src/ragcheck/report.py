"""Write results.json, a self-contained report.html and a JUnit junit.xml."""

from __future__ import annotations

import html
import json
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#0f172a;--mute:#64748b;--line:#e2e8f0;--ok:#15803d;--okbg:#dcfce7;--bad:#b91c1c;--badbg:#fee2e2;--acc:#4f46e5}
@media (prefers-color-scheme:dark){:root{--bg:#0b1020;--card:#111936;--ink:#e5e9f5;--mute:#94a3b8;--line:#1f2a4d;--ok:#4ade80;--okbg:#0f2a1c;--bad:#f87171;--badbg:#341417;--acc:#818cf8}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:24px;margin:0}.sub{color:var(--mute);margin:4px 0 24px}
.hero{display:flex;align-items:center;gap:20px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px 24px;margin-bottom:16px}
.ring{width:84px;height:84px;border-radius:50%;display:grid;place-items:center;font-weight:700;font-size:20px;flex:none}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:0 0 20px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 16px}
.label{font-size:12px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}.value{font-size:22px;font-weight:650}
.tags{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 20px}.tag{font-size:12px;border:1px solid var(--line);background:var(--card);border-radius:999px;padding:3px 10px}
.bar{display:flex;gap:8px;align-items:center;margin:0 0 12px;flex-wrap:wrap}
.bar button,.bar input{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:6px 12px}
.bar button.on{background:var(--acc);border-color:var(--acc);color:#fff}.bar input{flex:1;min-width:180px}
details{background:var(--card);border:1px solid var(--line);border-radius:12px;margin:0 0 8px}
summary{cursor:pointer;list-style:none;display:flex;gap:12px;align-items:center;padding:12px 16px}
summary::-webkit-details-marker{display:none}
.pill{font-size:12px;font-weight:650;border-radius:999px;padding:2px 10px;flex:none}
.pass .pill{color:var(--ok);background:var(--okbg)}.fail .pill{color:var(--bad);background:var(--badbg)}
.q{flex:1;font-weight:550}.meta{color:var(--mute);font-size:13px;flex:none}
.body{padding:4px 16px 16px;border-top:1px solid var(--line);display:grid;gap:10px}
.body h4{margin:10px 0 2px;font-size:12px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}
.body p{margin:0;white-space:pre-wrap}.why{color:var(--bad)}
code{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:1px 6px;font-size:13px}
"""

_JS = """
const rows=[...document.querySelectorAll('details.case')];let mode='all';
function apply(){const q=document.getElementById('q').value.toLowerCase();
rows.forEach(r=>{const ok=(mode==='all'||r.classList.contains(mode))&&r.textContent.toLowerCase().includes(q);r.style.display=ok?'':'none'});
document.querySelectorAll('[data-f]').forEach(b=>b.classList.toggle('on',b.dataset.f===mode))}
document.querySelectorAll('[data-f]').forEach(b=>b.onclick=()=>{mode=b.dataset.f;apply()});
document.getElementById('q').oninput=apply;apply();
"""


def render_html(run: dict) -> str:
    s = run["summary"]
    rate = s["pass_rate"]
    good = rate >= 0.9
    ring_color = "var(--ok)" if good else "var(--bad)"
    ring = (f'<div class="ring" style="background:conic-gradient({ring_color} {rate * 360:.0f}deg,var(--line) 0);">'
            f'<div style="background:var(--card);width:64px;height:64px;border-radius:50%;display:grid;place-items:center">{rate * 100:.0f}%</div></div>')
    tiles = [
        ("Cases passed", f"{s['passed']} / {s['total']}"),
        ("Pass rate 95% CI", " to ".join(f"{x * 100:.0f}%" for x in s["pass_rate_ci95"])),
        ("Correct refusals", _fmt(s["correct_refusal_rate"])),
        ("False refusals", _fmt(s["false_refusal_rate"])),
        ("MRR / nDCG", f"{_fmt(s['mrr'])} / {_fmt(s['mean_ndcg'])}"),
        ("Source recall", _fmt(s["mean_source_recall"])),
        ("Source precision", _fmt(s["mean_source_precision"])),
        ("Grounding", _fmt(s["mean_grounding"])),
        ("Answer F1", _fmt(s.get("mean_answer_f1"))),
        ("Latency p50 / p95", f"{s['latency_p50_s']:.2f}s / {s['latency_p95_s']:.2f}s"),
    ]
    tile_html = "".join(
        f'<div class="tile"><div class="label">{html.escape(k)}</div><div class="value">{html.escape(v)}</div></div>'
        for k, v in tiles
    )
    tag_html = "".join(
        f'<span class="tag">{html.escape(t)}: {v["passed"]}/{v["total"]}</span>' for t, v in (s.get("by_tag") or {}).items()
    )
    cases = []
    for r in sorted(run["results"], key=lambda x: (x["passed"], x["id"])):
        status = "pass" if r["passed"] else "fail"
        why = "".join(f"<p class='why'>{html.escape(x)}</p>" for x in r["reasons"])
        expected = f"<h4>Reference answer</h4><p>{html.escape(r['expected_answer'])}</p>" if r.get("expected_answer") else ""
        cited = ", ".join(f"<code>{html.escape(c)}</code>" for c in r["cited_sources"]) or "none"
        cases.append(
            f'<details class="case {status}"><summary><span class="pill">{status.upper()}</span>'
            f'<span class="q">{html.escape(r["id"])}: {html.escape(r["question"])}</span>'
            f'<span class="meta">{r["latency_s"]:.2f}s</span></summary><div class="body">'
            f'{"<h4>Why it failed</h4>" + why if why else ""}'
            f'<h4>Answer</h4><p>{html.escape(r["answer"]) or "(empty)"}</p>{expected}'
            f'<h4>Cited sources</h4><p>{cited}</p>'
            f'<h4>Scores</h4><p>grounding {_fmt(r["grounding"])} · recall {_fmt(r["source_recall"])} · '
            f'precision {_fmt(r["source_precision"])} · answer F1 {_fmt(r.get("answer_f1"))}</p></div></details>'
        )
    verdict = "Quality gate looks healthy" if good else "Failures need a look"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ragcheck report</title><style>{_CSS}</style></head><body><div class="wrap">
<h1>ragcheck report</h1><div class="sub">{s['total']} labeled questions · generated by ragcheck</div>
<div class="hero">{ring}<div><div style="font-size:18px;font-weight:650">{verdict}</div>
<div class="sub" style="margin:2px 0 0">{s['passed']} passed, {s['failed']} failed, {s['errors']} call errors</div></div></div>
<div class="tiles">{tile_html}</div><div class="tags">{tag_html}</div>
<div class="bar"><button data-f="all">All</button><button data-f="fail">Failing</button><button data-f="pass">Passing</button>
<input id="q" placeholder="Search cases"></div>
{"".join(cases)}
</div><script>{_JS}</script></body></html>"""


def render_junit(run: dict) -> str:
    s = run["summary"]
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<testsuite name="ragcheck" tests="{s["total"]}" failures="{s["failed"] - s["errors"]}" errors="{s["errors"]}">']
    for r in run["results"]:
        out.append(f'  <testcase classname="ragcheck" name={quoteattr(r["id"])} time="{r["latency_s"]}">')
        if r["error"]:
            out.append(f'    <error message={quoteattr(r["error"])}/>')
        elif not r["passed"]:
            out.append(f'    <failure message={quoteattr("; ".join(r["reasons"]))}>{escape(r["question"])}</failure>')
        out.append("  </testcase>")
    out.append("</testsuite>")
    return "\n".join(out) + "\n"


def write_report(run: dict, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "results.json"
    html_path = out / "report.html"
    json_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    html_path.write_text(render_html(run), encoding="utf-8")
    (out / "junit.xml").write_text(render_junit(run), encoding="utf-8")
    return json_path, html_path
