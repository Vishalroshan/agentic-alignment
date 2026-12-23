"""Operated-region DINOv2 feature per anchor (v2; no annotations read).

    aa-dino-embeddings-local            # case_b case_c case_a case_d

Activity comes only from existing Run C artifacts in the anchor's tracking.run_dir:
  history     tips with tip_status "reliable" in the frames Run C fitted to this
              reference (tracks.npz ref_index == ref index, samples.csv used == True),
              taken in base coordinates (tip_ref_x/y = T^-1 tip) and mapped into the
              reference with its link r<i>_base_T. Nothing is re-tracked or chained.
  anchor_tip  if the reference has no such frames: the anchor frame's own tip, when
              its status is "reliable" (already in the anchor's image coordinates).
  none        otherwise: the local feature is unavailable.
The ROI is the union of discs of radius ROI_FRAC x view radius around those tips
(fixed a priori). Patches pooled: in the ROI (area >= 0.5) and in the view and not
instrument (v1 rules). No tool mask -> unavailable (instrument cover unknown).
The same DINOv2 forward pass and preprocessing as v1; v1's full-scene features are
recomputed only to check they match outputs/<case>/dino_embeddings/v1/features.npz.
Writes features.npz, similarities.npz, consecutive_similarity.csv, activity_rois.jpg.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .similarity import CASES, GRID, cosine_matrix, load_model, patch_tokens, pool, preprocess, view_masks

ROI_FRAC = 0.25
SHEET = 16


def affine(M, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    return pts @ M[:, :2].T + M[:, 2]


def load_run(run_dir):
    z = np.load(os.path.join(run_dir, "tracks.npz"))
    rows = list(csv.DictReader(open(os.path.join(run_dir, "samples.csv"))))
    if len(rows) != len(z["ref_index"]):
        raise ValueError(f"{run_dir}: samples.csv and tracks.npz disagree on frame count")
    return {"z": z, "rows": rows, "circle": json.load(open(os.path.join(run_dir, "view_circle.json")))}


def activity_points(run, ref_index, frame):
    """(tips in the anchor image (N, 2), source)."""
    z, rows = run["z"], run["rows"]
    hist = [(float(s["tip_ref_x"]), float(s["tip_ref_y"])) for t, s in enumerate(rows)
            if z["ref_index"][t] == ref_index and s["used"] == "True" and s["tip_status"] == "reliable"]
    if hist:
        return affine(z[f"r{ref_index}_base_T"], hist), "history"
    s = rows[frame]
    if s["tip_status"] == "reliable":
        return np.array([[float(s["tip_x"]), float(s["tip_y"])]]), "anchor_tip"
    return np.zeros((0, 2)), "none"


def roi_grid(shape, box, tips, radius):
    m = np.zeros(shape, np.uint8)
    for x, y in tips:
        cv2.circle(m, (int(round(x)), int(round(y))), int(round(radius)), 1, -1)
    y0, y1, x0, x1 = box
    return cv2.resize(m[y0:y1, x0:x1].astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA) >= 0.5


def tile(img, box, valid, toolp, sel, tips, caption, side=256):
    y0, y1, x0, x1 = box
    t = cv2.resize(img[y0:y1, x0:x1], (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
    up = lambda g: cv2.resize(g.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST).astype(bool)
    t[~up(valid)] *= 0.3
    if toolp is not None:
        t[up(toolp)] = 0.5 * t[up(toolp)] + 0.5 * np.array([0, 0, 255])
    t[up(sel)] = 0.6 * t[up(sel)] + 0.4 * np.array([0, 255, 0])
    t = t.astype(np.uint8)
    for x, y in tips:
        cv2.circle(t, (int((x - x0) * side / (x1 - x0)), int((y - y0) * side / (y1 - y0))), 2, (0, 255, 255), -1)
    cv2.rectangle(t, (0, side - 16), (side, side), (0, 0, 0), -1)
    cv2.putText(t, caption, (3, side - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def process_case(case, model, outputs, device="cuda", batch_size=16, run="v2", base_run="v1"):
    outputs = Path(outputs)
    src = outputs / case / "anchor_frames" / "v1"
    v1 = np.load(outputs / case / "dino_embeddings" / base_run / "features.npz")
    out = outputs / case / "dino_embeddings" / run
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; use a new run id")
    anchors = json.load(open(src / "anchors.json"))["anchors"]
    n = len(anchors)
    if list(v1["anchor_id"]) != [a["anchor_id"] for a in anchors]:
        raise ValueError(f"{case}: v1 features do not match anchors.json")
    local, full = np.full((n, 768), np.nan, np.float32), np.full((n, 768), np.nan, np.float32)
    source, reason = np.full(n, "none", object), np.full(n, "", object)
    n_tips, n_roi = np.zeros(n, int), np.zeros(n, int)
    show = set(np.linspace(0, n - 1, min(SHEET, n)).round().astype(int).tolist())
    tiles, runs, jobs, metas = {}, {}, [], []

    def flush():
        if not jobs:
            return
        tok = patch_tokens(model, jobs, device)
        for k, (i, valid, sel) in enumerate(metas):
            full[i] = pool(tok[k], valid)
            if sel is not None:
                local[i] = pool(tok[k], sel)
        jobs.clear()
        metas.clear()

    for i, a in enumerate(anchors):
        tr = a["tracking"]
        if tr["run_dir"] not in runs:
            runs[tr["run_dir"]] = load_run(tr["run_dir"])
        r = runs[tr["run_dir"]]
        img = cv2.imread(str(src / a["image"]))
        tool = cv2.imread(str(src / a["tool_mask"]), cv2.IMREAD_GRAYSCALE) if a["tool_mask"] else None
        box, valid, toolp = view_masks(img.shape[:2], r["circle"], tool)
        tips, source[i] = activity_points(r, tr["ref_index"], a["proxy_frame"])
        n_tips[i] = len(tips)
        sel = None
        if source[i] == "none":
            reason[i] = "no_reliable_tip"
        elif toolp is None:
            reason[i] = "no_tool_mask"
        else:
            sel = valid & ~toolp & roi_grid(img.shape[:2], box, tips, ROI_FRAC * r["circle"]["radius"])
            n_roi[i] = int(sel.sum())
            if not n_roi[i]:
                reason[i], sel = "roi_no_usable_patch", None
        if i in show:
            cap = f"{a['clip']} f{a['proxy_frame']} {source[i]} n={n_tips[i]} {reason[i] or n_roi[i]}"
            tiles[i] = tile(img, box, valid, toolp, sel if sel is not None else np.zeros_like(valid),
                            tips, cap)
        jobs.append(preprocess(img, box))
        metas.append((i, valid, sel))
        if len(jobs) == batch_size:
            flush()
    flush()
    check = float(np.nanmax(np.abs(full - v1["full"])))
    if not check < 1e-4:
        raise RuntimeError(f"{case}: recomputed full-scene features differ from {base_run} by {check}")
    lv = np.isfinite(local).all(1)
    ids, clips = v1["anchor_id"], v1["clip"]
    t, rec = v1["surgery_time_s"], v1["recording_frame"]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "features.npz", anchor_id=ids, local=local, local_valid=lv,
                        local_source=source.astype(str), local_reason=reason.astype(str),
                        n_tips=n_tips, n_roi_patches=n_roi, roi_frac_of_view_radius=ROI_FRAC,
                        global_features=f"../{base_run}/features.npz")
    S = cosine_matrix(np.nan_to_num(local), lv)
    np.savez_compressed(out / "similarities.npz", anchor_id=ids, local=S, local_valid=lv)
    fmt = lambda x: "" if np.isnan(x) else round(float(x), 6)
    with open(out / "consecutive_similarity.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "anchor_a", "anchor_b", "clip_a", "clip_b", "same_clip", "time_a_s", "time_b_s",
                    "recording_frame_a", "recording_frame_b", "dt_s", "local_cosine", "local_distance"])
        for i in range(n - 1):
            w.writerow([i, ids[i], ids[i + 1], clips[i], clips[i + 1], int(clips[i] == clips[i + 1]),
                        round(t[i], 4), round(t[i + 1], 4), rec[i], rec[i + 1], round(t[i + 1] - t[i], 4),
                        fmt(S[i, i + 1]), fmt(1 - S[i, i + 1])])
    rows_ = [np.hstack([tiles[i] for i in sorted(tiles)[k:k + 4]]) for k in range(0, len(tiles), 4)]
    if rows_ and rows_[-1].shape != rows_[0].shape:
        rows_[-1] = np.hstack([rows_[-1], np.zeros((256, rows_[0].shape[1] - rows_[-1].shape[1], 3), np.uint8)])
    cv2.imwrite(str(out / "activity_rois.jpg"), np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"case": case, "anchors": n, "local_valid": int(lv.sum()),
            "source": {s: int((source == s).sum()) for s in ("history", "anchor_tip", "none")},
            "missing_reason": {s: int((reason == s).sum()) for s in sorted(set(reason) - {""})},
            "consecutive_local_valid": int((lv[:-1] & lv[1:]).sum()), "v1_full_max_abs_diff": check}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*", default=list(CASES))
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--run", default="v2")
    a = p.parse_args()
    model = load_model(a.device)
    for c in a.cases:
        print(json.dumps(process_case(c, model, a.outputs, a.device, a.batch_size, a.run)), flush=True)


if __name__ == "__main__":
    main()
