"""Write results.json and a self-contained report.html."""

from __future__ import annotations

import html
import json
from pathlib import Path


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def render_html(run: dict) -> str:
    s = run["summary"]
    tiles = [
        ("Pass rate", f"{s['pass_rate'] * 100:.0f}%"),
        ("Cases", f"{s['passed']} / {s['total']}"),
        ("Source recall", _fmt(s["mean_source_recall"])),
        ("Source precision", _fmt(s["mean_source_precision"])),
        ("Grounding", _fmt(s["mean_grounding"])),
        ("Latency p50 / p95", f"{s['latency_p50_s']:.2f}s / {s['latency_p95_s']:.2f}s"),
    ]
    tile_html = "".join(
        f'<div class="tile"><div class="label">{html.escape(k)}</div><div class="value">{html.escape(v)}</div></div>'
        for k, v in tiles
    )
    rows = []
    for r in sorted(run["results"], key=lambda x: (x["passed"], x["id"])):
        status = "pass" if r["passed"] else "fail"
        why = html.escape("; ".join(r["reasons"])) or "&nbsp;"
        rows.append(
            f'<tr class="{status}"><td>{html.escape(r["id"])}</td><td>{status}</td>'
            f'<td>{html.escape(r["question"])}</td><td>{why}</td>'
            f'<td>{html.escape(", ".join(r["cited_sources"]))}</td>'
            f'<td>{_fmt(r["grounding"])}</td><td>{r["latency_s"]:.2f}s</td></tr>'
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ragcheck report</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem;color:#1a1a1a}}
.tiles{{display:flex;flex-wrap:wrap;gap:12px;margin:1rem 0 2rem}}
.tile{{border:1px solid #ddd;border-radius:8px;padding:12px 16px;min-width:140px}}
.label{{font-size:12px;color:#666}} .value{{font-size:22px;font-weight:600}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{border-bottom:1px solid #eee;padding:8px;text-align:left;vertical-align:top}}
tr.fail td:nth-child(2){{color:#b00020;font-weight:600}} tr.pass td:nth-child(2){{color:#1b7f3b}}
</style></head><body>
<h1>ragcheck report</h1>
<div class="tiles">{tile_html}</div>
<table><thead><tr><th>Case</th><th>Result</th><th>Question</th><th>Why</th><th>Cited</th><th>Grounding</th><th>Latency</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
</body></html>"""


def write_report(run: dict, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "results.json"
    html_path = out / "report.html"
    json_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    html_path.write_text(render_html(run), encoding="utf-8")
    return json_path, html_path
