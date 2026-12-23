"""Evaluate saved step-alignment predictions against verified annotations, and write the reports.

    aa-evaluate-alignment case_a case_b   # -> outputs/<case>/evaluation/alignment_v1/{evaluation.json, report.html}
                                          #    and outputs/alignment_evaluation_v1.{json,md} (pooled)

Reads sequence_alignment predictions (never written here), boundary evidence, interval evidence and
compatibility scores, then the annotation. Metrics are withheld unless the case is 'verified' in
configs/ground_truth_alignment.json and the automatic timeline checks pass.

Step-level metrics need a mapping between reviewed note steps and annotation labels. It is fixed
below, by name only, before any result was seen, and is deliberately partial: only the six anatomy
classes that both vocabularies name are mapped; every other note step and annotation label is
'unmapped' (counted as wrong in frame accuracy over all frames).
"""
import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np

from .ground_truth import FPS, read_steps, step_boundaries, timeline_checks
from .metrics import TOLERANCES, match, nearest

GT_CLASS = {
    "Initial examination": "preparation", "Local Anesthesia": "preparation", "Decongestion": "preparation",
    "Removal of Middle Turbinate": "middle_turbinate", "Cutting Uncinate": "uncinate",
    "Removal of Upper Uncinate": "uncinate", "Removal of Lower Uncinate": "uncinate",
    "Maxillary Antrastomy opening": "maxillary", "Maxillary Antrostomy opening": "maxillary",
    "Removal of Bulla Lamella": "bulla", "Removal of Basal Lamella of Middle Turbinate": "basal_lamella",
    "Removal of Superior Turbinate": "superior_turbinate",
}
MAPPED = ("middle_turbinate", "uncinate", "maxillary", "bulla", "basal_lamella", "superior_turbinate")


def note_class(name):
    """Anatomy class of a reviewed note step, from its name only (fixed before evaluation)."""
    n = name.lower()
    if "middle turbinate" in n and not any(w in n for w in ("basal lamella", "stump", "cauteriz")):
        return "middle_turbinate"
    if "uncinate" in n:
        return "uncinate"
    if "maxillary" in n:
        return "maxillary"
    if "bulla" in n:
        return "bulla"
    if "basal lamella" in n and not any(w in n for w in ("superior", "supreme")):
        return "basal_lamella"
    if "superior turbinate" in n and "horizontal" not in n:
        return "superior_turbinate"
    return "unmapped"


def b64png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def boundary_metrics(pred, true):
    out = {}
    for t in TOLERANCES:
        m = match(pred, true, t)
        tp = len(m)
        p = tp / len(pred) if pred else 0.0
        r = tp / len(true) if true else float("nan")
        out[f"{t:g}s"] = {"tp": tp, "precision": round(p, 3), "recall": round(r, 3),
                          "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
                          "matched_abs_error_s": round(float(np.mean([x[2] for x in m])), 2) if m else None}
    near = nearest(pred, true) if pred else []
    out["gt_to_nearest_prediction"] = {"median_abs_s": round(float(np.median([n["abs_distance_s"] for n in near])), 2),
                                       "mean_abs_s": round(float(np.mean([n["abs_distance_s"] for n in near])), 2)} \
        if near else None
    return out


def frame_labels(segs, grid, key):
    lab = np.array(["unmapped"] * len(grid), dtype=object)
    for s in segs:
        lab[(grid >= s["start_s"]) & (grid < s["end_s"])] = s[key]
    return lab


def step_metrics(segs, gt, grid):
    p = frame_labels([{**s, "c": note_class(s["step_name"])} for s in segs], grid, "c")
    g = frame_labels([{**s, "c": GT_CLASS.get(s["step"], "unmapped")} for s in gt], grid, "c")
    iou = {}
    for c in MAPPED:
        inter, union = ((p == c) & (g == c)).sum(), ((p == c) | (g == c)).sum()
        if union:
            iou[c] = round(float(inter / union), 3)
    sub = np.isin(g, MAPPED)
    return {"iou_per_class": iou, "mean_iou": round(float(np.mean(list(iou.values()))), 3) if iou else None,
            "frame_accuracy_all": round(float(((p == g) & np.isin(g, MAPPED)).sum() / len(g)), 3),
            "frame_accuracy_mapped_gt_frames": round(float((p[sub] == g[sub]).mean()), 3) if sub.any() else None,
            "mapped_gt_fraction": round(float(sub.mean()), 3)}


def evaluate_case(case, outputs="outputs", data="data", config="configs/ground_truth_alignment.json"):
    o = Path(outputs) / case
    pred = json.load(open(o / "sequence_alignment" / "v1" / "predictions.json"))      # saved before this runs
    bnd = json.load(open(o / "sequence_alignment" / "v1" / "boundary_evidence.json"))
    ev = json.load(open(o / "reasoning" / "v1" / "evidence.json"))
    cp = o / "reasoning" / "v1" / "compat.json"
    compat = json.load(open(cp)) if cp.exists() else None
    status = json.load(open(config))["cases"][case]["status"]
    gt = read_steps(Path(data) / case / "ground_truth" / "steps.json")
    T = pred["video_s"][1]
    ok, checks = timeline_checks(gt, round(T * FPS), Path(data) / case / "ground_truth" / "clip_steps.csv",
                                 Path(outputs) / "timeline_checks" / "v1" / f"{case}.json")
    res = {"case": case, "annotation_status": status, "timeline_checks": checks, "predictions": str(o / "sequence_alignment/v1/predictions.json")}
    if status != "verified" or not ok:
        res["withheld"] = "annotation not verified or timeline checks failed"
        return res, None
    true = [b["time_s"] for b in step_boundaries(gt)[0]]
    cands = [b["time_s"] for b in bnd]
    K = pred["n_steps"]
    grid = np.arange(0, T, 0.1)
    gt_labels = [s["step"] for s in gt]
    note_names = [s["step_name"] for s in pred["steps"]]
    res.update(n_gt_steps=len(gt), n_gt_boundaries=len(true), gt_boundaries_s=true, n_note_steps=K,
               n_predicted_boundaries=K - 1,
               label_mapping={"note_steps": {n: note_class(n) for n in note_names},
                              "gt_labels": {l: GT_CLASS.get(l, "unmapped") for l in dict.fromkeys(gt_labels)},
                              "rule": "fixed by name before evaluation; see module docstring"},
               sequence_mismatch={"gt_sequence": [GT_CLASS.get(l, "unmapped") for l in gt_labels],
                                  "note_sequence": [note_class(n) for n in note_names]},
               candidate_oracle={f"{t:g}s": {"recall_all_candidates": round(len(match(cands, true, t)) / len(true), 3),
                                             "max_recall_with_K-1": round(min(K - 1, len(match(cands, true, t))) / len(true), 3)}
                                 for t in TOLERANCES},
               experiments={})
    for name, e in pred["experiments"].items():
        if e["status"] != "ok":
            res["experiments"][name] = {"status": e["status"]}
            continue
        res["experiments"][name] = {"label": e["label"], "boundaries": boundary_metrics(e["boundaries_s"], true),
                                    "steps": step_metrics(e["segments"], gt, grid),
                                    "segments_vs_gt": [{"step_id": s["step_id"], "step_name": s["step_name"],
                                                        "start_s": s["start_s"], "end_s": s["end_s"],
                                                        "gt_overlap": overlap(s, gt)} for s in e["segments"]]}
    return res, (pred, bnd, ev, compat, gt, true)


def overlap(seg, gt):
    """GT labels overlapping a predicted segment, with seconds of overlap (largest first)."""
    o = {}
    for g in gt:
        x = min(seg["end_s"], g["end_s"]) - max(seg["start_s"], g["start_s"])
        if x > 0:
            o[g["step"]] = round(o.get(g["step"], 0) + x, 1)
    return dict(sorted(o.items(), key=lambda kv: -kv[1]))


def figure(case, pred, bnd, compat, gt, true, outputs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import csv
    T = pred["video_s"][1]
    exps = [k for k, e in pred["experiments"].items() if e["status"] == "ok"]
    labels = list(dict.fromkeys(s["step"] for s in gt))
    cmap = plt.get_cmap("tab20")
    K = pred["n_steps"]
    fig, axes = plt.subplots(5, 1, figsize=(16, 13), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [0.8, 1.4, 1.0, 2.2, 0.45 * len(exps) + 0.4]})
    ax = axes[0]
    for s in gt:
        ax.barh(0, s["end_s"] - s["start_s"], left=s["start_s"], color=cmap(labels.index(s["step"]) % 20), edgecolor="k", lw=0.3)
    ax.set_yticks([0], ["ground truth"])
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cmap(i % 20)) for i in range(len(labels))], labels=labels,
              ncol=4, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.02))
    sc = list(csv.DictReader(open(Path(outputs) / case / "boundary_proposals" / "v1" / "boundary_scores.csv")))
    ax = axes[1]
    ax.plot([float(r["time_s"]) for r in sc], [float(r["rbf_mmd"]) if r["rbf_mmd"] else np.nan for r in sc], lw=1, color="#3b6ea5")
    ax.scatter([b["time_s"] for b in bnd], [b["raw_rbf_mmd"] for b in bnd], s=14, color="#d1495b", zorder=3, label="retained candidates")
    ax.set_ylabel("V-JEPA RBF-MMD")
    ax.legend(fontsize=8, loc="upper right")
    ax = axes[2]
    x = [b["time_s"] for b in bnd if b["global_dino_distance"] is not None]
    y = [b["global_dino_distance"] for b in bnd if b["global_dino_distance"] is not None]
    ax.vlines(x, 0, y, color="#6a994e")
    ax.scatter(x, y, s=12, color=["#bc4749" if b["flags"] else "#6a994e" for b in bnd if b["global_dino_distance"] is not None])
    ax.set_ylabel("global DINO dist.\n(red = flagged)")
    ax = axes[3]
    if compat:
        edges = [iv["start_s"] for iv in compat["intervals"]] + [compat["intervals"][-1]["end_s"]]
        M = np.array(compat["matrix"], float).T
        im = ax.pcolormesh(edges, np.arange(K + 1) + 0.5, M, cmap="viridis", vmin=0, vmax=4, shading="flat")
        ax.set_yticks(range(1, K + 1), [f"{s['step_id']}. {s['step_name'][:28]}" for s in pred["steps"]], fontsize=7)
        ax.invert_yaxis()
        fig.colorbar(im, ax=ax, pad=0.005, label="Qwen compatibility 0-4")
    else:
        ax.text(0.5, 0.5, "compatibility scores not available", transform=ax.transAxes, ha="center")
    ax = axes[4]
    scm = plt.get_cmap("tab20b")
    for r, name in enumerate(exps):
        for s in pred["experiments"][name]["segments"]:
            ax.barh(r, s["end_s"] - s["start_s"], left=s["start_s"], color=scm((s["step_id"] - 1) % 20), edgecolor="k", lw=0.3)
            ax.text((s["start_s"] + s["end_s"]) / 2, r, str(s["step_id"]), ha="center", va="center", fontsize=7)
    ax.set_yticks(range(len(exps)), exps)
    ax.invert_yaxis()
    ax.set_xlabel("recording time (s)")
    for a in axes:
        for t in true:
            a.axvline(t, color="k", ls=":", lw=0.7)
        a.set_xlim(0, T)
    fig.suptitle(f"{case}: dotted lines = ground-truth step boundaries; numbers = note step IDs", fontsize=11)
    return b64png(fig)


def table(rows, head):
    return "<table><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in head) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def transitions_html(name, pred, bnd, ev, true):
    e = pred["experiments"][name]
    bmap = {b["time_s"]: b for b in bnd}
    tmap = {t["candidate_s"]: t for t in ev["transitions"]}
    ivs = {iv["id"]: iv for iv in ev["intervals"]}
    out = [f"<h3>Supporting observations at the {name} boundaries</h3>"]
    for t in e["boundaries_s"]:
        b, tr = bmap[t], tmap[t]
        L, R = ivs[tr["left"]], ivs[tr["right"]]
        d = min(abs(t - g) for g in true)
        st = lambda s: "no usable observation" if not s else f"t={s['time_s']:.1f}s {s['clip']}/{s['label']}: {s['tissue']} | openings: {s['cavities_openings']}"
        last = L["final_state"] or L["initial_state"]
        claims = [c for c in tr["claims"] if c["kind"] in ("observed_changes", "possible_explanations", "change_from_previous")][:3]
        out.append(f"<details><summary><b>{t:.1f} s</b> · NMS rank {b['nms_rank']} · V-JEPA pct {b['vjepa_pct']} · DINO "
                   f"{b['global_dino_distance']} (pct {b['dino_pct']}) · nearest GT boundary {d:.1f} s away"
                   f"{' · ' + '; '.join(b['flags']) if b['flags'] else ''}</summary><ul>"
                   f"<li>before ({tr['left']}): {html.escape(st(last))}</li><li>after ({tr['right']}): {html.escape(st(R['initial_state']))}</li>"
                   + "".join(f"<li>transition claim [{c['kind']}, {c['clip']} {','.join(c['frames'])}]: {html.escape(str(c['text']))}</li>" for c in claims)
                   + "</ul></details>")
    return "".join(out)


def write_report(case, res, ctx, outputs):
    pred, bnd, ev, compat, gt, true = ctx
    img = figure(case, pred, bnd, compat, gt, true, outputs)
    exps = [k for k, e in res["experiments"].items() if "boundaries" in e]
    head = ["experiment"] + [f"{m} @{t:g}s" for t in TOLERANCES for m in ("P", "R", "F1")] + ["GT→nearest pred median s", "mean IoU (mapped)", "frame acc (mapped GT frames)"]
    rows = [[f"{k}: {res['experiments'][k]['label']}"] + [res["experiments"][k]["boundaries"][f"{t:g}s"][m] for t in TOLERANCES for m in ("precision", "recall", "f1")]
            + [(res["experiments"][k]["boundaries"]["gt_to_nearest_prediction"] or {}).get("median_abs_s"),
               res["experiments"][k]["steps"]["mean_iou"], res["experiments"][k]["steps"]["frame_accuracy_mapped_gt_frames"]] for k in exps]
    oracle = table([[t] + list(v.values()) for t, v in res["candidate_oracle"].items()], ["tolerance", "recall, all candidates", f"max recall with K-1 = {res['n_note_steps'] - 1}"])
    best = "E5" if "E5" in exps else exps[-1]
    pb = pred["experiments"][best]["boundaries_s"]
    missed = [[f"{g:.1f}", tr["transition"], f"{min(abs(np.array(pb) - g)):.1f}", f"{min(abs(np.array([b['time_s'] for b in bnd]) - g)):.1f}"]
              for g, tr in zip(true, step_boundaries(gt)[0]) if min(abs(np.array(pb) - g)) > 5]
    segs = [[s["step_id"], s["step_name"], f"{s['start_s']:.1f}–{s['end_s']:.1f}", note_class(s["step_name"]),
             "; ".join(f"{k} {v}s" for k, v in list(s["gt_overlap"].items())[:3])] for s in res["experiments"][best]["segments_vs_gt"]]
    mapping = table([[k, v] for k, v in res["label_mapping"]["note_steps"].items()], ["note step", "class"]) + \
        table([[k, v] for k, v in res["label_mapping"]["gt_labels"].items()], ["annotation label", "class"])
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{case} alignment v1</title><style>
body{{font:13px system-ui,sans-serif;margin:16px;max-width:1500px}} table{{border-collapse:collapse;margin:8px 0}}
td,th{{border:1px solid #ccc;padding:3px 6px;text-align:left;font-size:12px}} th{{background:#f2f2f2}} img{{max-width:100%}}
details{{margin:4px 0}} summary{{cursor:pointer}}</style></head><body>
<h1>{case}: end-to-end step alignment (v1, preliminary)</h1>
<p>{res['n_note_steps']} reviewed note steps · {pred['n_intervals']} atomic intervals · {pred['n_candidates']} V-JEPA candidates · {res['n_gt_steps']} annotated steps ({res['n_gt_boundaries']} internal boundaries). All panels share the recording-time axis. Predictions were saved before the annotation was read.</p>
<img src='data:image/png;base64,{img}'>
<h2>Boundary evaluation (one-to-one matching)</h2>{table(rows, head)}
<p>Step metrics use the partial name-based class mapping below; unmapped note steps and labels cannot score.</p>
<h3>Candidate-set oracle</h3>{oracle}
<h2>{best}: predicted segments vs annotation</h2>{table(segs, ["step", "name", "time s", "class", "largest GT overlaps"])}
<h3>{best}: ground-truth boundaries missed by more than 5 s</h3>{table(missed, ["GT s", "transition", "nearest prediction s", "nearest candidate s"]) if missed else "<p>none</p>"}
{transitions_html(best, pred, bnd, ev, true)}
<h2>Label mapping (fixed before evaluation)</h2>{mapping}
<h3>Sequence mismatch</h3><p>Annotation: {' → '.join(res['sequence_mismatch']['gt_sequence'])}</p><p>Note: {' → '.join(res['sequence_mismatch']['note_sequence'])}</p>
<h2>Flags</h2><ul>{''.join(f'<li>{html.escape(f)}</li>' for f in pred['steps_without_visual_support'])}{''.join(f'<li>{k}: {html.escape(f)}</li>' for k, e in pred['experiments'].items() for f in e.get('flags', []))}<li>boundary flags: {pred['boundary_flags']}</li></ul>
</body></html>"""
    p = Path(outputs) / case / "evaluation" / "alignment_v1" / "report.html"
    p.write_text(page)
    return p


def pooled(results):
    exps = sorted({k for r in results for k, e in r.get("experiments", {}).items() if "boundaries" in e})
    out = {}
    for k in exps:
        rs = [r for r in results if "boundaries" in r["experiments"].get(k, {})]
        row = {}
        for t in TOLERANCES:
            tp = sum(r["experiments"][k]["boundaries"][f"{t:g}s"]["tp"] for r in rs)
            npred = sum(r["n_predicted_boundaries"] for r in rs)
            ntrue = sum(r["n_gt_boundaries"] for r in rs)
            p, rc = tp / npred, tp / ntrue
            row[f"{t:g}s"] = {"tp": tp, "precision": round(p, 3), "recall": round(rc, 3), "f1": round(2 * p * rc / (p + rc), 3) if tp else 0.0}
        row["mean_iou_by_case"] = {r["case"]: r["experiments"][k]["steps"]["mean_iou"] for r in rs}
        row["cases"] = [r["case"] for r in rs]
        out[k] = row
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="+")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--data", default="data")
    p.add_argument("--config", default="configs/ground_truth_alignment.json")
    a = p.parse_args()
    results = []
    for case in a.cases:
        res, ctx = evaluate_case(case, a.outputs, a.data, a.config)
        d = Path(a.outputs) / case / "evaluation" / "alignment_v1"
        d.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(d / "evaluation.json", "w"), indent=1)
        results.append(res)
        if ctx:
            print(write_report(case, res, ctx, a.outputs))
    pool = pooled(results)
    json.dump({"cases": a.cases, "pooled": pool}, open(Path(a.outputs) / "alignment_evaluation_v1.json", "w"), indent=1)
    lines = ["| experiment | cases | " + " | ".join(f"P/R/F1 @{t:g}s" for t in TOLERANCES) + " | mean IoU by case |", "|---" * (3 + len(TOLERANCES)) + "|"]
    for k, r in pool.items():
        lines.append(f"| {k} | {', '.join(r['cases'])} | " + " | ".join(f"{r[f'{t:g}s']['precision']:.2f}/{r[f'{t:g}s']['recall']:.2f}/{r[f'{t:g}s']['f1']:.2f}" for t in TOLERANCES)
                     + f" | {r['mean_iou_by_case']} |")
    Path(a.outputs, "alignment_evaluation_v1.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
