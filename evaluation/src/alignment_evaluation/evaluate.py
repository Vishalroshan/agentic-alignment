"""Evaluate label-free boundary proposals against ground-truth step boundaries.

Reads only the proposal artifacts (boundary_peaks.csv, boundary_scores.csv,
inference_manifest.json), optionally the V-JEPA cache for embedding counts, and the
annotation. Ground-truth metrics are reported only when the case is marked 'verified'
in the alignment config AND the automatic timeline checks pass; otherwise the output
records why they were withheld.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from .ground_truth import FPS, read_steps, step_boundaries, anatomy_boundaries, timeline_checks
from .metrics import TOLERANCES, recall, f1, recall_at_k, k_for_recall, nearest


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def embedding_stats(cache):
    """Row counts over the cache: tubelet timesteps, real (no padding), valid."""
    root = Path(cache)
    units = json.loads((root / "units.json").read_text())
    tot = real = valid = 0
    for u in units:
        with np.load(root / "emb" / f"{u['name']}.npz", allow_pickle=False) as z:
            tot += len(z["valid"])
            real += int(z["real"].reshape(-1, 2).all(1).sum())
            valid += int(z["valid"].sum())
    return {"n_timesteps": tot, "n_real_timesteps": real, "n_valid_embeddings": valid,
            "n_invalid_real_timesteps": real - valid}


def compare_previous(prev, scores, peaks, steps_ok, anat_true, ranked_rec):
    """Old run (same algorithm) vs this one: score field, NMS ranking, old metrics."""
    out = {"previous_dir": os.path.abspath(prev)}
    old = {round(float(r["time_s"]), 3): r["rbf_mmd"] for r in read_csv(os.path.join(prev, "boundary_scores.csv"))}
    new = {round(float(r["time_s"]), 3): r["rbf_mmd"] for r in scores}
    common = sorted(set(old) & set(new))
    both = [(float(old[t]), float(new[t])) for t in common if old[t] and new[t]]
    out.update(n_score_times_old=len(old), n_score_times_new=len(new), n_common=len(common),
               n_scored_both=len(both),
               n_scored_mismatch=sum(bool(old[t]) != bool(new[t]) for t in common),
               score_max_abs_diff=max((abs(a - b) for a, b in both), default=None))
    op = [round(float(r["time_s"]), 3) for r in read_csv(os.path.join(prev, "boundary_peaks.csv"))]
    npk = [round(float(r["time_s"]), 3) for r in peaks]
    out.update(n_nms_old=len(op), n_nms_new=len(npk), nms_ranking_identical=op == npk)
    ev = os.path.join(prev, "evaluation.json")
    if os.path.exists(ev):
        e = json.load(open(ev))
        bm = e.get("boundary_metrics", {})
        out["previous_reported"] = {
            "definition": "anatomy-level boundaries, top-K NMS peaks with K = number of GT boundaries",
            "n_gt_boundaries": e.get("n_gt_boundaries"), "n_predicted": e.get("n_predicted"),
            "f1": {k: bm[k]["f1"] for k in ("1s", "3s", "5s", "10s") if k in bm}}
        if steps_ok:
            k = len(anat_true)
            out["this_run_same_definition"] = {
                "n_gt_boundaries": k,
                "f1": {f"{int(t)}s": f1(ranked_rec[:k], anat_true, t) for t in TOLERANCES}}
    return out


def plot_eval(path, case, t_off, scores, ranked_rec, gt, k_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([float(r["time_s"]) for r in scores]) + t_off
    s = np.array([float(r["rbf_mmd"]) if r["rbf_mmd"] else np.nan for r in scores])
    fig, ax = plt.subplots(figsize=(16, 5), constrained_layout=True)
    ax.plot(t, s, color="#3b6ea5", lw=1.0, label="RBF-MMD")
    lookup = dict(zip(np.round(t, 3), s))
    ys = [lookup.get(round(x, 3), np.nan) for x in ranked_rec]
    ax.scatter(ranked_rec, ys, s=18, color="#d1495b", zorder=3, label=f"NMS candidates ({len(ranked_rec)})")
    for r, (x, y) in enumerate(zip(ranked_rec[:k_label], ys[:k_label]), 1):
        ax.annotate(str(r), (x, y), xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=7, color="#7a1f2b")
    top = np.nanmax(s)
    for g in gt:
        ax.axvline(g["time_s"], color="#2a9d8f", ls="--", lw=1.1)
        ax.text(g["time_s"], top * 1.95, g["transition"].split(" -> ")[-1][:34], rotation=90,
                fontsize=7, va="top", ha="right", color="#1d6b61")
    ax.plot([], [], color="#2a9d8f", ls="--", label=f"GT step boundaries ({len(gt)})")
    ax.set_ylim(top=top * 2.0)
    ax.set_xlabel("recording time (s)")
    ax.set_ylabel("RBF-MMD")
    ax.set_title(f"{case}: proposals vs ground-truth step boundaries (EVALUATION ONLY; "
                 f"top {k_label} ranks labelled)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_recall(path, case, curves, n_gt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for (tol, c), ls in zip(curves.items(), ("-", "--", "-.", ":")):
        ax.plot(range(1, len(c) + 1), c, lw=1.6, ls=ls, label=f"±{tol:g} s")
    ax.axvline(n_gt, color="grey", ls=":", lw=1, label=f"K = #GT ({n_gt})")
    ax.set_xlabel("top-K ranked candidates")
    ax.set_ylabel("step-boundary recall (one-to-one)")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{case}: recall vs number of candidates")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate(case, proposals, steps_path, alignment, out_dir, cache=None, clip_steps=None,
             timeline_check=None, previous=None):
    os.makedirs(out_dir, exist_ok=True)
    man = json.load(open(os.path.join(proposals, "inference_manifest.json")))
    peaks = read_csv(os.path.join(proposals, "boundary_peaks.csv"))
    scores = read_csv(os.path.join(proposals, "boundary_scores.csv"))
    off = int(man.get("source_offset_frames", 0))
    n_proc = int(round(man["video_duration_s"] * FPS))
    t_off = off / FPS
    ranked_rec = [float(r["time_s"]) + t_off for r in peaks]          # recording seconds
    res = {"case": case, "proposals": os.path.abspath(proposals),
           "processed_duration_s": man["video_duration_s"], "processed_frames": n_proc,
           "source_offset_frames": off, "recording_frames": n_proc + off,
           "n_trajectory_rows": man.get("n_trajectory_rows"),
           "n_dense_candidates": man["n_candidates"], "n_scored_candidates": man["n_scored"],
           "n_nms_candidates": man["n_nms_peaks"], "selection_mode": man["selection_mode"],
           "issues": []}
    if cache:
        res.update(embedding_stats(cache))
    cfg = json.load(open(alignment))["cases"].get(case, {"status": "missing"})
    res["alignment_status"] = cfg["status"]
    res["alignment_note"] = cfg.get("reason") or cfg.get("evidence")
    steps = read_steps(steps_path) if steps_path and os.path.exists(steps_path) else None
    if steps is None:
        res["metrics_reported"] = False
        res["issues"].append("no ground-truth file")
        json.dump(res, open(os.path.join(out_dir, "evaluation.json"), "w"), indent=1)
        return res
    ok, checks = timeline_checks(steps, n_proc + off, clip_steps, timeline_check)
    res["timeline_checks"] = checks
    gt, gaps = step_boundaries(steps)
    res["issues"] += gaps
    if not ok:
        res["issues"].append("automatic ground-truth timeline checks failed")
    report = cfg["status"] == "verified" and ok
    res["metrics_reported"] = report
    if not report:
        res["metrics_withheld_reason"] = (f"alignment status '{cfg['status']}'"
                                          + ("" if ok else "; timeline checks failed"))
    else:
        true = [g["time_s"] for g in gt]
        curves = recall_at_k(ranked_rec, true)
        near = nearest(ranked_rec, true)
        res["n_gt_step_boundaries"] = len(true)
        res["candidate_recall"] = {f"{int(t)}s": recall(ranked_rec, true, t) for t in TOLERANCES}
        res["nearest_distance_s"] = {"median": float(np.median([n["abs_distance_s"] for n in near])),
                                     "mean": float(np.mean([n["abs_distance_s"] for n in near])),
                                     "max": float(np.max([n["abs_distance_s"] for n in near]))}
        res["k_for_full_recall"] = {f"{int(t)}s": k_for_recall(c) for t, c in curves.items()}
        res["recall_at_k"] = {f"K={k}": {f"{int(t)}s": c[k - 1] for t, c in curves.items()}
                              for k in sorted({len(true), 10, 20, 30, len(ranked_rec)})
                              if k <= len(ranked_rec)}
        res["gt_boundaries"] = [dict(g, **n) for g, n in zip(gt, near)]
        anat = [a["time_s"] for a in anatomy_boundaries(steps)]
        res["anatomy_level"] = {"n_gt_boundaries": len(anat),
                                "candidate_recall": {f"{int(t)}s": recall(ranked_rec, anat, t)
                                                     for t in TOLERANCES}}
        with open(os.path.join(out_dir, "gt_boundaries.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(res["gt_boundaries"][0]))
            w.writeheader()
            w.writerows(res["gt_boundaries"])
        with open(os.path.join(out_dir, "recall_at_k.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["k"] + [f"recall_{int(t)}s" for t in TOLERANCES])
            for k in range(len(ranked_rec)):
                w.writerow([k + 1] + [round(curves[t][k], 4) for t in TOLERANCES])
        plot_eval(os.path.join(out_dir, "evaluation_plot.png"), case, t_off, scores, ranked_rec,
                  gt, len(true))
        plot_recall(os.path.join(out_dir, "recall_at_k.png"), case, curves, len(true))
    if previous:
        anat = [a["time_s"] for a in anatomy_boundaries(steps)]
        res["previous_comparison"] = compare_previous(previous, scores, peaks, report, anat, ranked_rec)
    json.dump(res, open(os.path.join(out_dir, "evaluation.json"), "w"), indent=1)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True)
    p.add_argument("--proposals", required=True, help="boundary_proposals output directory")
    p.add_argument("--steps", required=True, help="ground_truth/steps.json")
    p.add_argument("--alignment", required=True, help="configs/ground_truth_alignment.json")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cache", help="V-JEPA cache, for embedding counts")
    p.add_argument("--clip-steps", help="ground_truth/clip_steps.csv (default: next to --steps)")
    p.add_argument("--timeline-check", help="microclips/verify_timelines.py output for this case")
    p.add_argument("--previous", help="previous boundary run directory to compare against")
    a = p.parse_args()
    cs = a.clip_steps or os.path.join(os.path.dirname(a.steps), "clip_steps.csv")
    res = evaluate(a.case, a.proposals, a.steps, a.alignment, a.out_dir, a.cache,
                   cs if os.path.exists(cs) else None, a.timeline_check, a.previous)
    print(json.dumps({k: res.get(k) for k in ("case", "alignment_status", "metrics_reported",
                                               "candidate_recall", "issues")}))


if __name__ == "__main__":
    main()
