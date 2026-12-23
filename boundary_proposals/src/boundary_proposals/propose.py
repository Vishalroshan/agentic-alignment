"""Label-free candidate proposals. No ground truth or operative notes are read."""
import argparse
import csv
import os
import numpy as np
from .constants import GRID_SECONDS, TRAJ_DT
from alignment_common.timeline import (write_json, timeline_from_masks_run, load_timeline,
                                       timeline_clips, timeline_lengths, TIMELINE_FILE)
from alignment_common.legacy_cache import load_full_scene, verify_cache
from alignment_common.trajectory import load_trajectory
from alignment_common.provenance import git_revision
from .numerics import dense_candidates, pool_grid, prep_mat, case_sigma, rbf_mmd, nms

WINDOW_SECONDS = 16.0
BANDWIDTH_MULTIPLIER = 0.5
NMS_SECONDS = 8.0
MIN_SUPPORT_FRACTION = 0.75

def candidate_times(clips, t, X):
    """Dense 2 s candidates that have full trajectory support."""
    mc = dense_candidates(clips)
    Z, _ = pool_grid(mc, t, X)
    _, V = prep_mat(Z, False)
    mcs = [mc[i] for i in np.where(V)[0]]
    bt = np.array([m["start_time"] for m in mcs[1:]])
    bf = np.array([m["start_frame"] for m in mcs[1:]])
    return bt, bf, mcs, clips


def score_field(t, X, bt, sigma):
    """RBF-MMD between the 16 s left and right trajectory windows at each candidate."""
    exp_n = int(round(WINDOW_SECONDS / TRAJ_DT))
    need = int(np.ceil(MIN_SUPPORT_FRACTION * exp_n))
    s = np.full(len(bt), np.nan)
    nl = np.zeros(len(bt), int)
    nr = np.zeros(len(bt), int)
    for i, b in enumerate(bt):
        lo, mid, hi = np.searchsorted(t, [b-WINDOW_SECONDS,b,b+WINDOW_SECONDS])
        nl[i], nr[i] = mid-lo, hi-mid
        if nl[i] < need or nr[i] < need:
            continue
        s[i] = rbf_mmd(X[lo:mid], X[mid:hi], sigma)
    return s, nl, nr, exp_n, need


def select(peaks, bt, s, num_boundaries=None, min_score=None):
    """Precedence: --num-boundaries, then --min-score, else every NMS peak."""
    if num_boundaries is not None:
        return peaks[:int(num_boundaries)], "num_boundaries"
    if min_score is not None:
        return [i for i in peaks if s[i] >= float(min_score)], "min_score"
    return list(peaks), "all_nms_peaks"


def resolve_timeline(timeline=None, masks_run=None, cache_dir=None):
    """(timeline dict, source description). Precedence: explicit timeline, masks run,
    then <cache>/timeline.json written by aa-vjepa."""
    if isinstance(timeline, dict):
        return timeline, "given"
    if timeline:
        return load_timeline(timeline), os.path.abspath(timeline)
    if masks_run:
        return timeline_from_masks_run(masks_run), os.path.abspath(masks_run)
    if cache_dir and os.path.exists(os.path.join(cache_dir, TIMELINE_FILE)):
        p = os.path.join(cache_dir, TIMELINE_FILE)
        return load_timeline(p), os.path.abspath(p)
    raise ValueError("No timeline: pass --timeline or --masks-run, or use a cache with timeline.json")


def run_inference(case, cache_dir, out_dir, num_boundaries=None,
                  min_score=None, masks_run=None, trajectory=None, timeline=None, plot=False):
    """Everything here is label-free. No annotation file is opened."""
    os.makedirs(out_dir, exist_ok=True)
    tl, tl_source = resolve_timeline(timeline, masks_run, cache_dir)
    clips = timeline_clips(tl)
    t, X = load_trajectory(trajectory) if trajectory else load_full_scene(cache_dir)
    if t[-1] >= clips[-1]["end_s"]:
        raise ValueError("Trajectory extends outside processed clip timeline")
    bt, bf, mcs, clips = candidate_times(clips, t, X)
    med, sigma = case_sigma(X, BANDWIDTH_MULTIPLIER)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Degenerate trajectory: RBF bandwidth is not positive")
    s, nl, nr, exp_n, need = score_field(t, X, bt, sigma)
    peaks = nms(bt, s, NMS_SECONDS)         # already ranked by score, descending
    sel, mode = select(peaks, bt, s, num_boundaries, min_score)
    sel_sorted = sorted(sel, key=lambda i: bt[i])

    valid = ~np.isnan(s)
    pc = np.full(len(s), np.nan)
    pc[valid] = np.argsort(np.argsort(s[valid])) / max(1, int(valid.sum()) - 1)

    with open(os.path.join(out_dir, "boundary_scores.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "time_s", "frame", "rbf_mmd", "n_left", "n_right",
                    "support_fraction", "sigma"])
        for i in range(len(bt)):
            w.writerow([case, round(float(bt[i]), 3), int(bf[i]),
                        "" if np.isnan(s[i]) else repr(float(s[i])),
                        int(nl[i]), int(nr[i]),
                        round(min(nl[i], nr[i]) / exp_n, 4), repr(float(sigma))])
    with open(os.path.join(out_dir, "boundary_peaks.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "time_s", "frame", "raw_rbf_mmd", "percentile",
                    "gap_to_prev_selected_s", "n_left", "n_right", "selected"])
        prev = None
        for rank, i in enumerate(peaks, 1):
            gap = "" if prev is None else round(abs(float(bt[i]) - prev), 3)
            w.writerow([rank, round(float(bt[i]), 3), int(bf[i]), repr(float(s[i])),
                        round(float(pc[i]), 5), gap, int(nl[i]), int(nr[i]),
                        int(i in sel)])
            prev = float(bt[i])

    dur = float(clips[-1]["end_s"])
    man = {"case": case, "representation": "external normalized trajectory" if trajectory else "full_scene V-JEPA trajectory",
           "timeline": "processed_video", "schema_version": 1,
           "module_version": "0.1.0", "code_revision": git_revision(os.path.dirname(__file__)),
           "upstream_artifact": os.path.abspath(trajectory or cache_dir),
           "masks_run": os.path.abspath(masks_run) if masks_run else None,
           "timeline_source": tl_source,
           "source_offset_frames": int(tl.get("source_offset_frames", 0)),
           "score": "RBF-MMD (biased, diagonal included)",
           "window_seconds": WINDOW_SECONDS,
           "bandwidth_multiplier": BANDWIDTH_MULTIPLIER,
           "case_median_distance": med, "sigma": sigma,
           "nms_seconds": NMS_SECONDS, "min_support_fraction": MIN_SUPPORT_FRACTION,
           "grid_seconds": GRID_SECONDS, "traj_dt": TRAJ_DT,
           "expected_samples_per_side": exp_n, "required_samples_per_side": need,
           "n_candidates": int(len(bt)), "n_scored": int(valid.sum()),
           "n_nms_peaks": len(peaks), "selection_mode": mode,
           "n_selected": len(sel),
           "selected_times_s": [round(float(bt[i]), 3) for i in sel_sorted],
           "video_duration_s": round(dur, 3), "n_trajectory_rows": int(len(t))}
    write_json(man, os.path.join(out_dir, "inference_manifest.json"))
    if plot:
        from .plot import plot_scores
        plot_scores(os.path.join(out_dir, "boundary_scores.png"), case, bt, s, peaks, dur)
    return {"bt": bt, "bf": bf, "s": s, "pc": pc, "peaks": peaks, "sel": sel_sorted,
            "manifest": man, "duration": dur}



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", help="legacy V-JEPA cache directory")
    source.add_argument("--trajectory", help="model-independent normalized trajectory NPZ")
    p.add_argument("--masks-run", help="legacy masks run; only anchors.jsonl is read")
    p.add_argument("--timeline", help="generic timeline.json (default: <cache>/timeline.json)")
    p.add_argument("--plot", action="store_true", help="also write boundary_scores.png (matplotlib)")
    p.add_argument("--out-dir",required=True)
    p.add_argument("--num-boundaries",type=int)
    p.add_argument("--min-score",type=float)
    a = p.parse_args()
    if a.num_boundaries is not None and a.num_boundaries<0:
        p.error("num-boundaries must be nonnegative")
    import json
    from pathlib import Path
    if a.masks_run and a.timeline:
        p.error("give at most one of --masks-run / --timeline")
    try:
        tl, _ = resolve_timeline(a.timeline, a.masks_run, a.cache)
    except ValueError as e:
        p.error(str(e))
    if a.cache:
        verify_cache(a.cache)
        units = json.loads((Path(a.cache)/"units.json").read_text())
        actual = [(c,n) for u in units for c,n in zip(u["clips"],u["lengths"])]
        if actual != timeline_lengths(tl):
            p.error("cache and clip timeline disagree; do not score a partial --limit run")
        meta_path = Path(a.cache)/"meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("limit") or meta.get("status", "complete") != "complete":
                p.error("cache is incomplete or limited")
    res = run_inference(a.case,a.cache,a.out_dir,a.num_boundaries,a.min_score,a.masks_run,
                        a.trajectory,a.timeline,a.plot)
    print(res["manifest"])

if __name__ == "__main__":
    main()
