"""Evaluate semantic boundary verification (candidate ranking and boundary selection) against verified
annotations. Run only after aa-boundary-select has saved its predictions.

    aa-evaluate-boundary-verify case_a case_b
        # -> outputs/<case>/evaluation/boundary_verify_v1/{evaluation.json, report.html},
        #    outputs/boundary_verify_evaluation_v1.{json,md}

Ranking: recall of annotated boundaries (one-to-one) with the top 10 / 20 candidates, and ROC-AUC and
average precision for the label 'candidate within +/-tol of an annotated boundary' (3 and 5 s).
Selection: precision, recall, F1 (one-to-one) and the median distance from each annotated boundary to the
nearest selected boundary, next to the alignment_v1 uniform (E0, E0c) results. Oracle coverage is the
one-to-one recall of all retained candidates (and, for contrast, the nearest-candidate coverage).
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np

from .alignment import b64png, boundary_metrics, table
from .ground_truth import FPS, read_steps, step_boundaries, timeline_checks
from .metrics import TOLERANCES, match


def auc(scores, labels):
    """ROC-AUC with tied scores counted as one half (Mann-Whitney)."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return None
    return round(float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean()), 3)


def average_precision(ranked_labels):
    y = np.asarray(ranked_labels, bool)
    if not y.any():
        return None
    hits = np.cumsum(y)
    return round(float((hits[y] / (np.flatnonzero(y) + 1)).mean()), 3)


def by_distance(pred, dist):
    """Semantic change score summary by distance from the candidate to the nearest annotated boundary."""
    ch = np.array([c["semantic_change"] for c in pred["candidates"]])
    out = {}
    for name, m in (("<= 3 s", dist <= 3), ("3-10 s", (dist > 3) & (dist <= 10)), ("> 10 s", dist > 10)):
        out[name] = {"n": int(m.sum()), "mean_change": round(float(ch[m].mean()), 2) if m.any() else None,
                     "share_change_ge_3": round(float((ch[m] >= 3).mean()), 2) if m.any() else None}
    return out


def evaluate_case(case, outputs, data, config):
    o = Path(outputs) / case
    pred = json.load(open(o / "sequence_alignment" / "boundary_verify_v1" / "predictions.json"))
    status = json.load(open(config))["cases"][case]["status"]
    gt = read_steps(Path(data) / case / "ground_truth" / "steps.json")
    T = pred["video_s"][1]
    ok, checks = timeline_checks(gt, round(T * FPS), Path(data) / case / "ground_truth" / "clip_steps.csv",
                                 Path(outputs) / "timeline_checks" / "v1" / f"{case}.json")
    res = {"case": case, "annotation_status": status, "timeline_checks": checks}
    if status != "verified" or not ok:
        res["withheld"] = "annotation not verified or timeline checks failed"
        return res, None
    true = [b["time_s"] for b in step_boundaries(gt)[0]]
    cand = np.array([c["time_s"] for c in pred["candidates"]])
    dist = np.array([min(abs(t - g) for g in true) for t in cand])
    base = json.load(open(o / "evaluation" / "alignment_v1" / "evaluation.json"))["experiments"]
    res.update(n_gt_boundaries=len(true), n_selected=pred["n_selected"], gt_boundaries_s=true,
               oracle={f"{t:g}s": {"one_to_one_recall_all_candidates": round(len(match(cand, true, t)) / len(true), 3),
                                   "nearest_candidate_coverage": round(float(np.mean([min(abs(cand - g)) <= t for g in true])), 3),
                                   "candidates_within_tol": int((dist <= t).sum())} for t in TOLERANCES},
               semantic_distribution=pred["semantic_distribution"], spearman=pred["spearman"],
               semantic_by_distance=by_distance(pred, dist),
               methods={}, baselines={k: {"label": base[k]["label"], "boundaries": base[k]["boundaries"]} for k in ("E0", "E0c") if k in base})
    for name, m in pred["methods"].items():
        rank = m["ranking_s"]
        rk = {}
        for t in TOLERANCES:
            rk[f"{t:g}s"] = {f"recall@{n}": round(len(match(rank[:n], true, t)) / len(true), 3) for n in (10, 20)}
        for t in (3.0, 5.0):
            lab = dist <= t
            rk[f"{t:g}s"].update(auc=auc(m["scores"], lab),
                                 ap=average_precision([min(abs(r - g) for g in true) <= t for r in rank]))
        res["methods"][name] = {"weights": m["weights"], "ties_at_cutoff": m["ties_at_cutoff"], "ranking": rk,
                                "selection": boundary_metrics(m["selected_s"], true)}
    ex = []
    for c, d in zip(pred["candidates"], dist):
        kind = ("correct: change >= 3, within 3 s" if c["semantic_change"] >= 3 and d <= 3 else
                "false alarm: change >= 3, > 10 s from any boundary" if c["semantic_change"] >= 3 and d > 10 else
                "missed: change <= 1, within 3 s" if c["semantic_change"] <= 1 and d <= 3 else
                "correct rejection: change <= 1, > 10 s" if c["semantic_change"] <= 1 and d > 10 else None)
        if kind:
            ex.append({"kind": kind, "time_s": c["time_s"], "distance_to_gt_s": round(float(d), 1), "change": c["semantic_change"],
                       "evidence": c["semantic_evidence"], "support": c["support"], "alternative": c["alternative"]})
    res["examples"] = ex
    return res, (pred, true, dist)


def write_report(case, res, ctx, outputs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pred, true, dist = ctx
    t = [c["time_s"] for c in pred["candidates"]]
    fig, axes = plt.subplots(4, 1, figsize=(16, 8.5), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1, 1, 1.2, 0.35 * len(pred["methods"]) + 0.3]})
    axes[0].vlines(t, 0, [c["vjepa_pct"] for c in pred["candidates"]], color="#3b6ea5")
    axes[0].set_ylabel("V-JEPA pct")
    axes[1].vlines(t, 0, [c["dino_pct_used"] for c in pred["candidates"]], color="#6a994e")
    axes[1].set_ylabel("DINO pct")
    col = {"strong": "#bc4749", "moderate": "#f4a259", "limited": "#8d99ae", "none": "#cccccc", None: "#cccccc"}
    axes[2].vlines(t, 0, [c["semantic_change"] for c in pred["candidates"]], color=[col[c["semantic_evidence"]] for c in pred["candidates"]], lw=2)
    axes[2].set_ylim(0, 4.3)
    axes[2].set_ylabel("semantic change 0-4\n(colour = evidence)")
    axes[2].legend(handles=[plt.Line2D([0], [0], color=v, lw=3) for v in list(col.values())[:4]], labels=list(col)[:4], fontsize=7, ncol=4, loc="upper right")
    for r, (name, m) in enumerate(pred["methods"].items()):
        axes[3].scatter(m["selected_s"], [r] * len(m["selected_s"]), marker="|", s=250, color="k")
    axes[3].set_yticks(range(len(pred["methods"])), list(pred["methods"]))
    axes[3].invert_yaxis()
    axes[3].set_xlabel("recording time (s)")
    for a in axes:
        for g in true:
            a.axvline(g, color="k", ls=":", lw=0.8)
        a.set_xlim(*pred["video_s"])
    fig.suptitle(f"{case}: candidate scores and selected boundaries (dotted = annotated boundaries)")
    img = b64png(fig)
    rk_head = ["method", "ties at cutoff"] + [f"recall@{n} ±{t:g}s" for t in (3, 5) for n in (10, 20)] + ["AUC ±3s", "AP ±3s", "AUC ±5s", "AP ±5s"]
    rk_rows = [[n, m["ties_at_cutoff"]] + [m["ranking"][f"{t:g}s"][f"recall@{k}"] for t in (3, 5) for k in (10, 20)]
               + [m["ranking"][s][x] for s in ("3s", "5s") for x in ("auc", "ap")] for n, m in res["methods"].items()]
    sel_head = ["method"] + [f"F1 @{t:g}s" for t in TOLERANCES] + ["P @5s", "R @5s", "GT→nearest median s"]
    allsel = {**{f"{k} (alignment_v1)": v for k, v in res["baselines"].items()}, **res["methods"]}
    sel_rows = [[n] + [m.get("selection", m.get("boundaries"))[f"{t:g}s"]["f1"] for t in TOLERANCES]
                + [m.get("selection", m.get("boundaries"))["5s"][x] for x in ("precision", "recall")]
                + [(m.get("selection", m.get("boundaries"))["gt_to_nearest_prediction"] or {}).get("median_abs_s")] for n, m in allsel.items()]
    ex = res["examples"]
    pick = [e for k in ("correct", "false alarm", "missed", "correct rejection") for e in [x for x in ex if x["kind"].startswith(k)][:3]]
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{case} boundary verification v1</title><style>
body{{font:13px system-ui,sans-serif;margin:16px;max-width:1500px}} table{{border-collapse:collapse;margin:8px 0}}
td,th{{border:1px solid #ccc;padding:3px 6px;text-align:left;font-size:12px}} th{{background:#f2f2f2}} img{{max-width:100%}}</style></head><body>
<h1>{case}: semantic boundary verification (exploratory, v1)</h1>
<p>{len(t)} retained V-JEPA candidates · {res['n_gt_boundaries']} annotated boundaries · {res['n_selected']} selected per method (as alignment_v1). Scores were saved before the annotation was read.</p>
<img src='data:image/png;base64,{img}'>
<h2>Semantic score distribution</h2>{table([[k, v] for k, v in res['semantic_distribution']['change'].items()], ['change score', 'candidates'])}
{table([[k, v] for k, v in res['semantic_distribution']['evidence'].items()], ['evidence', 'candidates'])}
<p>Neutralised (evidence none): {res['semantic_distribution']['neutralised']}. Mean change score by distance to the nearest annotated boundary: {html.escape(json.dumps(res['semantic_by_distance']))}</p>
<h2>Spearman correlation (all candidates)</h2>{table([[k, v] for k, v in res['spearman'].items()], ['pair', 'rho'])}
<h2>Candidate ranking</h2>{table(rk_rows, rk_head)}
<h2>Boundary selection (one-to-one)</h2>{table(sel_rows, sel_head)}
<h3>Oracle coverage</h3>{table([[k] + list(v.values()) for k, v in res['oracle'].items()], ['tolerance', 'one-to-one recall, all candidates', 'nearest-candidate coverage', 'candidates within tol'])}
<h2>Representative candidates</h2>{table([[e['kind'], e['time_s'], e['distance_to_gt_s'], e['change'], e['evidence'], e['support'], e['alternative']] for e in pick], ['kind', 'time s', 'to nearest GT s', 'change', 'evidence', 'support', 'alternative'])}
</body></html>"""
    p = Path(outputs) / case / "evaluation" / "boundary_verify_v1" / "report.html"
    p.write_text(page)
    return p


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
        d = Path(a.outputs) / case / "evaluation" / "boundary_verify_v1"
        d.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(d / "evaluation.json", "w"), indent=1)
        results.append(res)
        if ctx:
            print(write_report(case, res, ctx, a.outputs))
    rs = [r for r in results if "methods" in r]
    pool = {}
    for name in list(rs[0]["methods"]) + [f"{k} (alignment_v1)" for k in rs[0]["baselines"]]:
        get = lambda r: r["methods"][name]["selection"] if name in r["methods"] else r["baselines"][name.split(" ")[0]]["boundaries"]
        row = {}
        for t in TOLERANCES:
            tp = sum(get(r)[f"{t:g}s"]["tp"] for r in rs)
            npred, ntrue = sum(r["n_selected"] for r in rs), sum(r["n_gt_boundaries"] for r in rs)
            pr, rc = tp / npred, tp / ntrue
            row[f"{t:g}s"] = {"tp": tp, "precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / (pr + rc), 3) if tp else 0.0}
        row["auc_3s_by_case"] = {r["case"]: r["methods"][name]["ranking"]["3s"]["auc"] for r in rs if name in r["methods"]}
        pool[name] = row
    json.dump({"cases": [r["case"] for r in rs], "pooled_selection": pool}, open(Path(a.outputs) / "boundary_verify_evaluation_v1.json", "w"), indent=1)
    lines = ["| method | " + " | ".join(f"P/R/F1 @{t:g}s" for t in TOLERANCES) + " | ranking AUC ±3 s by case |", "|---" * (2 + len(TOLERANCES)) + "|"]
    for n, r in pool.items():
        lines.append(f"| {n} | " + " | ".join(f"{r[f'{t:g}s']['precision']:.2f}/{r[f'{t:g}s']['recall']:.2f}/{r[f'{t:g}s']['f1']:.2f}" for t in TOLERANCES) + f" | {r['auc_3s_by_case']} |")
    Path(a.outputs, "boundary_verify_evaluation_v1.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
