"""HTML comparison report from cached responses (no inference).

    aa-vlm-report        # -> outputs/vlm_comparison/v1/report.html

Videos and anchor frames are linked by relative path (not copied); activity overlays are drawn
from the existing artifacts and embedded as small JPEGs. Only measurable quantities are computed
(success, JSON validity, runtime, peak VRAM, tokens); rubric scores are left for manual entry
(kept in the browser's localStorage, exportable as JSON).
"""
import argparse
import base64
import glob
import html
import io
import json
import os
import re
import statistics
import time

from .inputs import CONFIGS, MANIFEST, PROMPT, AnchorSource, build, load_manifest, load_prompt

KEYS = ("initial_state", "activity", "anatomical_evolution", "final_state", "supporting_evidence", "uncertainties")
ORDER = ("qwen35", "surgvidlm", "hulumed")
RUBRIC = ("Initial anatomy description accuracy", "Spatial localization accuracy",
          "Instrument activity description accuracy", "Temporal reasoning accuracy",
          "Distinguishes camera movement from anatomical change", "Faithfulness to the visual evidence",
          "Appropriate expression of uncertainty")
CONFIG_NAMES = {"E1": "E1 anchor frames", "E2": "E2 anchor frames + activity overlays", "E3": "E3 video"}


def parse(text):
    """(parsed object or None, 'strict' | 'fenced' | 'extracted' | 'invalid')."""
    t = (text or "").strip()
    for how, cand in (("strict", t), ("fenced", re.sub(r"^```(?:json)?\s*|\s*```$", "", t)),
                      ("extracted", t[t.find("{"):t.rfind("}") + 1] if "{" in t else "")):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj, how
        except (json.JSONDecodeError, ValueError):
            pass
    return None, "invalid"


def load_responses(root):
    res = {}
    for p in glob.glob(os.path.join(root, "responses", "*", "*", "*.json")):
        r = json.load(open(p))
        if r["status"] == "ok":
            r["parsed"], r["json"] = parse(r["response"])
            r["keys_complete"] = r["parsed"] is not None and all(k in r["parsed"] for k in KEYS)
        res[(r["model"], r["config"], r["case"], r["clip"])] = r
    info = {os.path.basename(os.path.dirname(p)): json.load(open(p))
            for p in glob.glob(os.path.join(root, "responses", "*", "model_info.json"))}
    return res, info


def summary(res, models, n_clips):
    rows = []
    for m in models:
        for c in CONFIGS:
            rs = [r for (mm, cc, *_), r in res.items() if mm == m and cc == c]
            ok = [r for r in rs if r["status"] == "ok"]
            med = lambda k: round(statistics.median(r[k] for r in ok), 1) if ok else None
            frames = sorted({r["input"].get("frames_sampled") for r in ok if r["input"].get("frames_sampled")})
            reso = sorted({tuple(r["input"]["frame_resolution_px"]) for r in ok if r["input"].get("frame_resolution_px")})
            rows.append({"model": m, "config": c, "expected": n_clips, "run": len(rs), "ok": len(ok),
                         "failed": len(rs) - len(ok),
                         "json_strict_or_fenced": sum(r["json"] in ("strict", "fenced") for r in ok),
                         "json_extracted": sum(r["json"] == "extracted" for r in ok),
                         "json_invalid": sum(r["json"] == "invalid" for r in ok),
                         "all_six_keys": sum(r["keys_complete"] for r in ok),
                         "hit_max_tokens": sum(r["hit_max_tokens"] for r in ok),
                         "median_generate_s": med("generate_s"), "median_input_tokens": med("input_tokens"),
                         "median_output_tokens": med("output_tokens"),
                         "max_peak_vram_gb": max((r["peak_vram_gb"] for r in rs), default=None),
                         "video_frames": f"{frames[0]}–{frames[-1]}" if frames else "",
                         "video_resolution": ", ".join(f"{h}×{w}" for h, w in reso)})
    return rows


def b64_jpeg(img, side=200):
    buf = io.BytesIO()
    img.resize((side, side)).save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def render_obj(o):
    if isinstance(o, dict):
        return "<dl>" + "".join(f"<dt>{html.escape(str(k))}</dt><dd>{render_obj(v)}</dd>" for k, v in o.items()) + "</dl>"
    if isinstance(o, list):
        return "<ul>" + "".join(f"<li>{render_obj(v)}</li>" for v in o) + "</ul>"
    return html.escape(str(o))


def input_block(content, prompt, rel):
    """The exact ordered input every model received for one clip and configuration."""
    out, i = [], 0
    while i < len(content):
        kind, v = content[i]
        if kind == "text" and i + 1 < len(content) and content[i + 1][0] == "image":
            out.append(f"<figure><img src='{b64_jpeg(content[i + 1][1], 120)}'><figcaption>{html.escape(v)}</figcaption></figure>")
            i += 2
            continue
        if kind == "text" and v == prompt["PROMPT"]:
            out.append(f"<details class='full'><summary>common prompt (verbatim, {len(v)} chars)</summary><pre>{html.escape(v)}</pre></details>")
        elif kind == "text":
            out.append(f"<pre class='full'>{html.escape(v)}</pre>")
        elif kind == "video":
            out.append(f"<p class='full'>[video] <a href='{rel(v)}'>{html.escape(os.path.basename(v))}</a>, passed to each model's "
                       "video interface; the frames each model actually sampled are listed on its card</p>")
        i += 1
    return ("<details class='input'><summary>Input and prompt (identical for all models, in order)</summary>"
            f"<div class='seq'>{''.join(out)}</div></details>")


def card(r, label, sid):
    if r is None:
        return f"<div class='card'><h4>{label}</h4><p class='bad'>not run</p></div>"
    if r["status"] != "ok":
        return (f"<div class='card'><h4>{label}</h4><p class='bad'>FAILED: {html.escape(r['error'])}</p>"
                f"<p class='st'>peak VRAM {r['peak_vram_gb']} GB</p></div>")
    i = r["input"]
    vid = (f" · video {i.get('frames_sampled')} frames @ {i.get('frame_resolution_px')} px"
           f"{' · ' + str(i['sampled_fps']) + ' fps' if i.get('sampled_fps') else ''}" if r["config"] == "E3" else
           f" · {i.get('images')} images")
    badge = {"strict": "ok", "fenced": "ok", "extracted": "warn", "invalid": "bad"}[r["json"]]
    keys = "" if r["keys_complete"] else " · <span class='bad'>missing keys</span>"
    trunc = " · <span class='bad'>hit max tokens</span>" if r["hit_max_tokens"] else ""
    body = render_obj(r["parsed"]) if r["parsed"] is not None else f"<pre>{html.escape(r['response'])}</pre>"
    sel = "".join(f"<label>{html.escape(q)}<select data-k='{sid}|{k}'><option></option><option>0</option>"
                  f"<option>1</option><option>2</option><option>N/A</option></select></label>"
                  for k, q in enumerate(RUBRIC))
    return (f"<div class='card'><h4>{label}</h4><p class='st'>{r['generate_s']} s · peak {r['peak_vram_gb']} GB · "
            f"tokens {r['input_tokens']}→{r['output_tokens']}{vid} · JSON <span class='{badge}'>{r['json']}</span>"
            f"{keys}{trunc}</p><div class='resp'>{body}</div><details><summary>raw</summary><pre>"
            f"{html.escape(r['response'])}</pre></details><details><summary>input received by this model</summary><pre>"
            f"{html.escape(json.dumps(i, indent=1))}</pre></details><div class='rub'>{sel}</div></div>")


CSS = """body{font:13px/1.4 system-ui,sans-serif;margin:16px;max-width:1800px}table{border-collapse:collapse}
td,th{border:1px solid #ccc;padding:3px 6px;text-align:right}th{background:#f3f3f3}td:first-child,td:nth-child(2){text-align:left}
.strip{display:flex;gap:4px;overflow-x:auto}.strip figure{margin:0;text-align:center;font-size:11px}
.strip img{width:150px;height:150px;object-fit:cover}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.card{border:1px solid #ccc;border-radius:4px;padding:6px;overflow:auto}.card h4{margin:0 0 4px}.st{color:#555;font-size:12px}
.resp{max-height:420px;overflow:auto;background:#fafafa;padding:4px}dt{font-weight:600}dd{margin:0 0 4px 12px}
.ok{color:#080}.warn{color:#b60}.bad{color:#c00}.rub label{display:flex;justify-content:space-between;font-size:11px}
.input{background:#eef3f8;padding:4px;margin:4px 0}.seq{display:flex;flex-wrap:wrap;gap:4px;align-items:flex-start}
.seq figure{margin:0;width:120px;font-size:10px}.seq img{width:120px;height:120px}.seq .full{flex-basis:100%;margin:2px 0}
section{border-top:3px solid #333;margin-top:24px}pre{white-space:pre-wrap}.note{color:#555}"""
JS = """document.querySelectorAll('select[data-k]').forEach(s=>{const k='vlmcmp|'+s.dataset.k;s.value=localStorage.getItem(k)||'';
s.onchange=()=>localStorage.setItem(k,s.value)});function exportScores(){const o={};document.querySelectorAll('select[data-k]').forEach(s=>{
if(s.value){const[cl,m,c,q]=s.dataset.k.split('|');(o[cl+'|'+m+'|'+c]??={})[q]=s.value}});const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)],{type:'application/json'}));a.download='vlm_scores.json';a.click()}"""


def write(out_root="outputs/vlm_comparison/v1", outputs="outputs"):
    manifest = load_manifest()
    res, info = load_responses(out_root)
    models = [m for m in ORDER if m in {k[0] for k in res} | set(info)]
    label = lambda m: info.get(m, {}).get("label", m)
    rel = lambda p: os.path.relpath(os.path.abspath(p), os.path.abspath(out_root))
    h = [f"<!doctype html><meta charset='utf-8'><title>VLM comparison v1</title><style>{CSS}</style>",
         "<h1>Zero-shot VLM comparison: FESS visual observations (v1)</h1>",
         f"<p class='note'>Generated {time.strftime('%Y-%m-%d %H:%M')} from cached responses. {len(manifest['clips'])} clips "
         f"(case_b, case_a) × 3 input configurations × {len(models)} models. Identical inputs and prompt "
         f"(<a href='{rel(PROMPT)}'>prompt.md</a>, <a href='{rel(MANIFEST)}'>manifest.json</a>). Accuracy is not scored "
         "automatically; use the rubric selects (saved in this browser) and <button onclick='exportScores()'>export scores</button>.</p>",
         "<h2>Models</h2><table><tr><th>model</th><th>weights</th><th>environment</th><th>quantization</th><th>video sampling</th>"
         "<th>VRAM after load (GB)</th><th>load (s)</th><th>versions</th></tr>"]
    for m in models:
        i = info.get(m, {})
        h.append(f"<tr><td>{html.escape(label(m))}</td><td>{i.get('repo', '')}{'/' + i['subfolder'] if i.get('subfolder') else ''}"
                 f"@{str(i.get('revision', ''))[:10]}</td><td>{i.get('env', '')}</td><td>{html.escape(i.get('weights', ''))}</td>"
                 f"<td>{html.escape(i.get('video_sampling', ''))}</td><td>{i.get('vram_after_load_gb', '')}</td><td>{i.get('load_s', '')}</td>"
                 f"<td>torch {i.get('torch', '')}, transformers {i.get('transformers', '')}, bnb {i.get('bitsandbytes', '')}</td></tr>")
    h.append("</table><h2>Measured quantities</h2><table><tr>" + "".join(f"<th>{k}</th>" for k in (
        "model", "config", "ok / expected", "failed", "JSON strict/fenced", "JSON extracted", "JSON invalid", "all six keys",
        "hit max tokens", "median gen (s)", "median in tok", "median out tok", "max peak VRAM (GB)", "video frames",
        "video resolution")) + "</tr>")
    for s in summary(res, models, len(manifest["clips"])):
        h.append(f"<tr><td>{html.escape(label(s['model']))}</td><td>{s['config']}</td><td>{s['ok']} / {s['expected']}</td>"
                 + "".join(f"<td>{s[k] if s[k] is not None else ''}</td>" for k in (
                     "failed", "json_strict_or_fenced", "json_extracted", "json_invalid", "all_six_keys", "hit_max_tokens",
                     "median_generate_s", "median_input_tokens", "median_output_tokens", "max_peak_vram_gb", "video_frames",
                     "video_resolution")) + "</tr>")
    h.append("</table><p class='note'>JSON: strict = whole reply parses; fenced = parses after removing a ```json fence; "
             "extracted = parses only after cutting from the first '{' to the last '}'.</p><h2>Rubric (manual, per response)</h2>"
             "<p>" + " · ".join(RUBRIC) + "</p><p>0 incorrect or unsupported · 1 partially correct or incomplete · "
             "2 correct and sufficiently detailed · N/A cannot be evaluated from the visual evidence.</p>")
    sources, prompt = {}, load_prompt()
    for it in manifest["clips"]:
        src = sources.setdefault(it["case"], AnchorSource(it["case"], outputs))
        cid = f"{it['case']}/{it['clip']}"
        h.append(f"<section id='{cid}'><h2>{cid} · {it['duration_s']} s · {len(it['anchors'])} anchors</h2>"
                 f"<p class='note'>Selection note (experimenter, not shown to models): {html.escape(', '.join(it['selection_tags']))}"
                 f" — {html.escape(it['selection_note'])}</p><div class='strip'><video controls preload='none' width='340' "
                 f"src='{rel(it['video'])}'></video>")
        for a in it["anchors"]:
            frame, overlay, s = src.frame_and_overlay(a["anchor_id"])
            ov = f"<img src='{b64_jpeg(overlay)}' title='activity overlay'>" if overlay else "<div style='width:150px'>no activity estimate</div>"
            png = rel(os.path.join(outputs, it["case"], "anchor_frames", "v1", src.anchors[a["anchor_id"]]["image"]))
            h.append(f"<figure><a href='{png}'><img src='{b64_jpeg(frame)}' title='model input crop; click for original'></a>"
                     f"<br>{ov}<figcaption>{a['anchor_id']}<br>"
                     f"t={a['clip_time_s']:.2f}s · {s}</figcaption></figure>")
        h.append("</div>")
        for c in CONFIGS:
            h.append(f"<details open><summary><b>{CONFIG_NAMES[c]}</b></summary>"
                     f"{input_block(build(it, c, prompt, outputs)[0], prompt, rel)}<div class='grid'>")
            h += [card(res.get((m, c, it["case"], it["clip"])), label(m), f"{cid}|{m}|{c}") for m in models]
            h.append("</div></details>")
        h.append("</section>")
    h.append(f"<script>{JS}</script>")
    path = os.path.join(out_root, "report.html")
    os.makedirs(out_root, exist_ok=True)
    open(path, "w").write("\n".join(h))
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-root", default="outputs/vlm_comparison/v1")
    p.add_argument("--outputs", default="outputs")
    a = p.parse_args()
    print(write(a.out_root, a.outputs))


if __name__ == "__main__":
    main()
