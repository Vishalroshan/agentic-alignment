"""Inspection report for cached visual observations (no inference).

    aa-qwen-describe-report outputs/case_b/qwen_descriptions/pilot [...]   # -> <run dir>/report.html

Anchor images are referenced by relative path; supplementary / fallback frames are shown from the
original clip at their timestamp (<video src="clip.mp4#t=...">). Nothing is copied or embedded.
"""
import argparse
import html
import json
import os
from pathlib import Path

from .observe import load_records
from .report import render_obj

FRAME_META = ("label", "frame_id", "source", "clip_time_s", "surgery_time_s", "batch")
TEMPORAL_META = ("batch", "labels", "frame_ids", "interval_s", "surgery_interval_s", "supporting_evidence")
SOURCE = {"run_c_anchor": "Run C anchor", "supplementary_start": "supplementary start",
          "supplementary_end": "supplementary end", "fallback": "fallback"}
CSS = """body{font:13px/1.4 system-ui,sans-serif;margin:16px;max-width:1700px}table{border-collapse:collapse;width:100%}
td,th{border:1px solid #ccc;padding:3px 5px;vertical-align:top;text-align:left}th{background:#f3f3f3}
.sum td,.sum th{width:auto}img,video{width:256px;display:block}.src{font-size:11px;padding:1px 4px;border-radius:3px}
.run_c_anchor{background:#dde8f6}.supplementary_start,.supplementary_end{background:#f6ecd0}.fallback{background:#f3d9d9}
section{border-top:3px solid #333;margin-top:22px}.ok{color:#080}.bad{color:#c00}.warn{color:#b60}.note{color:#555}
dt{font-weight:600}dd{margin:0 0 3px 12px}ul{margin:0;padding-left:16px}pre{white-space:pre-wrap;background:#fafafa}
.tmp{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}.tmp>div{background:#fafafa;padding:4px;border:1px solid #ddd}"""


def mmss(s):
    return f"{int(s // 60)}:{s % 60:04.1f}"


def frame_view(f, rel):
    if f.get("image"):
        return f"<a href='{rel(f['image'])}'><img loading='lazy' src='{rel(f['image'])}'></a>"
    return f"<video muted preload='metadata' src='{rel(f['video'])}#t={f['clip_time_s']:.3f}' controls></video>"


def event_section(r, rel):
    ev, cov, b = r.get("event", {}), r.get("coverage", {}), r.get("batches", [])
    status = {"ok": "ok", "invalid": "warn", "failed": "bad"}[r["status"]]
    h = [f"<section id='{r['clip']}'><h2>{r['case']}/{r['clip']} · <span class='{status}'>{r['status']}</span></h2>"]
    if r["status"] == "failed":
        return "".join(h) + f"<pre class='bad'>{html.escape(r.get('error', ''))}</pre></section>"
    src = {}
    for f in r["frames"]:
        src[f["source"]] = src.get(f["source"], 0) + 1
    h.append(f"<p>Surgery time {mmss(ev['start_s'])}–{mmss(ev['end_s'])} ({ev['duration_s']:.1f} s, {ev['n_frames']} frames) · "
             f"inputs: {', '.join(f'{n} {SOURCE[s]}' for s, n in src.items())} · requests {len(b)} · "
             f"generate {sum(x['generate_s'] for x in b):.0f} s · tokens "
             f"{', '.join(str(x['input_tokens']) + '→' + str(x['output_tokens']) for x in b)} · "
             f"peak VRAM {max(x['peak_vram_gb'] for x in b)} GB</p>")
    first_gap = cov["first_anchor_s"] if cov.get("first_anchor_s") is not None else None
    h.append(f"<p class='note'>Coverage: inputs span {cov['first_input_s']:.2f}–{cov['last_input_s']:.2f} s of "
             f"{ev['duration_s']:.2f} s; usable frames {cov['first_usable_clip_frame']}–{cov['last_usable_clip_frame']} "
             f"({cov['usable_frames']} of {ev['n_frames']}); "
             + (f"Run C anchors {cov['first_anchor_s']:.2f}–{cov['last_anchor_s']:.2f} s; " if first_gap is not None
                else "no Run C anchors (fallback sample); ")
             + f"supplementary start {'yes' if cov['supplementary_start'] else 'no'}, "
             f"end {'yes' if cov['supplementary_end'] else 'no'}</p>")
    for i, x in enumerate(b):
        tag = f"request {i + 1} ({x['labels'][0]}–{x['labels'][-1]}): " if len(b) > 1 else ""
        if x["errors"]:
            h.append(f"<p class='bad'>{tag}" + "<br>".join(map(html.escape, x["errors"])) + "</p>")
        if x["warnings"]:
            h.append(f"<p class='warn'>{tag}" + "<br>".join(map(html.escape, x["warnings"])) + "</p>")
    obs = {o["label"]: o for o in r.get("frame_observations", [])}
    keys = list(dict.fromkeys(k for o in obs.values() for k in o if k not in FRAME_META))   # schema of this prompt version
    h.append("<table><tr><th>frame</th><th>input</th>" + "".join(f"<th>{k}</th>" for k in keys) + "</tr>")
    for f in r["frames"]:
        o = obs.get(f["label"])
        probs = f" <span class='warn'>{html.escape(', '.join(f['anchor_problems']))}</span>" if f.get("anchor_problems") else ""
        cells = "".join(f"<td>{render_obj(o.get(k))}</td>" for k in keys) if o else \
            f"<td colspan='{max(len(keys), 1)}' class='bad'>no observation</td>"
        h.append(f"<tr><td>{frame_view(f, rel)}</td><td><b>{f['label']}</b> <span class='src {f['source']}'>{SOURCE[f['source']]}</span>"
                 f"<br>{html.escape(f['frame_id'])}<br>t = {f['clip_time_s']:.2f} s<br>surgery {mmss(f['surgery_time_s'])}"
                 f"{'' if f['usable'] else '<br><span class=warn>below usable-frame check</span>'}{probs}</td>{cells}</tr>")
    h.append("</table>")
    for t in r.get("temporal_observations", []):
        head = f"<h3>Temporal observations{' — request ' + str(t['batch'] + 1) if len(b) > 1 else ''} " \
               f"({t['labels'][0]}–{t['labels'][-1]}, {t['interval_s'][0]:.2f}–{t['interval_s'][1]:.2f} s)</h3>"
        h.append(head + "<div class='tmp'>" + "".join(
            f"<div><b>{k}</b>{render_obj(v)}</div>" for k, v in t.items() if k not in TEMPORAL_META) + "</div>")
        ev = [{"claim": {k: v for k, v in e.items() if k not in ("frame_ids", "surgery_interval_s")},
               "frame_ids": e.get("frame_ids")} for e in t.get("supporting_evidence") or []]
        h.append(f"<details><summary>supporting evidence ({len(ev)} cited claims, with frame IDs and times)</summary>"
                 f"{render_obj(ev)}</details>")
    for i, x in enumerate(b):
        h.append(f"<details><summary>raw response{' ' + str(i + 1) if len(b) > 1 else ''} (JSON: {x['json']})</summary>"
                 f"<pre>{html.escape(x['raw_response'])}</pre></details>")
    return "".join(h) + "</section>"


def write(run_dir):
    run_dir = Path(run_dir)
    recs = list(load_records(run_dir / "observations.jsonl").values())
    man = json.load(open(run_dir / "manifest.json")) if (run_dir / "manifest.json").exists() else {}
    rel = lambda p: os.path.relpath(os.path.abspath(p), os.path.abspath(run_dir))
    cov, inf = man.get("coverage", {}), man.get("inference", {})
    h = [f"<!doctype html><meta charset='utf-8'><title>Visual observations {run_dir}</title><style>{CSS}</style>",
         f"<h1>Visual observations · {html.escape(str(run_dir))}</h1>",
         f"<p class='note'>Model {html.escape(str((man.get('model') or {}).get('label')))} · prompt "
         f"{html.escape(str(man.get('prompt', {}).get('version')))} (sha256 {str(man.get('prompt', {}).get('sha256'))[:12]}) · "
         f"generated from cached observations (no inference). Times shown as t are seconds from the clip start.</p>",
         "<table class='sum'><tr>" + "".join(f"<th>{k}</th>" for k in (
             "events recorded", "status", "frames by source", "supplementary start / end", "fallback events",
             "batched events", "frames without observation", "requests", "truncated", "JSON invalid",
             "median generate (s)", "total generate (h)", "max input tokens", "max peak VRAM (GB)")) + "</tr><tr>"
         + "".join(f"<td>{html.escape(str(v))}</td>" for v in (
             f"{cov.get('events_recorded')} of {cov.get('events_in_case')}", cov.get("status"), cov.get("frames_by_source"),
             f"{cov.get('supplementary_start')} / {cov.get('supplementary_end')}", cov.get("fallback"),
             cov.get("events_batched"), cov.get("frames_without_observation"), inf.get("requests"), inf.get("truncated"),
             inf.get("json_invalid"), inf.get("median_generate_s"), inf.get("total_generate_h"), inf.get("max_input_tokens"),
             inf.get("max_peak_vram_gb"))) + "</tr></table>",
         "<p>" + " · ".join(f"<a href='#{r['clip']}'>{r['clip']}</a>" for r in recs) + "</p>"]
    h += [event_section(r, rel) for r in recs]
    path = run_dir / "report.html"
    path.write_text("\n".join(h))
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", help="outputs/<case>/qwen_descriptions/<run>")
    for d in p.parse_args().run_dirs:
        print(write(d))


if __name__ == "__main__":
    main()
