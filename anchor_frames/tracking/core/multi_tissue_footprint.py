#!/usr/bin/env python
"""Camera-compensated nine-region tool-tissue footprints from tracked tissues.

Uses tissue masks already tracked by temporal_tissue_tracking.py (SAM2 video
propagation, persistent ids H1, H2, ...) for two jobs:

  A. Camera motion. Shi-Tomasi features inside each tissue mask (away from
     the tool) are tracked frame to frame with forward-backward Lucas-Kanade.
     Each tissue gets its own RANSAC affine T_i; a common T_camera is fitted on
     equal-sized, spatially balanced samples from every reliable tissue, so a
     large mask does not dominate. Spatial blocks of features are held out of
     every fit and used to measure registration error independently.
     Compared against no compensation, the existing global registration
     (optical_flow_test._estimate_affine on all tool-free tissue) and each
     single tissue alone. T is an image-registration approximation of
     camera-induced motion, not a 3D camera pose; parallax between tissues
     is reported, not modelled.
  B. Association. Distance from the tool's distal working contour
     (temporal_tissue_tracking.distal_contour, no instrument-specific logic)
     to every tissue, dwell time below a width-normalized threshold from real
     timestamps, and a dominant tissue only with enough observation time and
     margin. Proximity dwell is a proxy for likely TTI, not confirmed contact.

Footprints: the working location (contour centroid) is assigned to the
nine-region grid in camera coordinates (raw) and, after mapping into the
sequence's reference view, in reference coordinates (stabilized). Both use
the same observations and are time-weighted. Points outside the reference
FOV are counted, never clipped. Reference chains restart when registration
fails or accumulated error grows too large; chains are never pooled.

    python multi_tissue_footprint.py --video media/test_clip_2_15fps.mp4 \\
        --sequences 57:82 207:217 \\
        --tissue-run results/temporal_tracking_15fps/contour_gate \\
        --output results/multi_tissue_footprints

No SAM2/SAM3 inference: tool masks come from the SAM3 cache, tissues from the
tissue run's saved propagated masks. Existing scripts are imported, not changed.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _project import ROOT  # noqa: E402  project root; puts every code folder on sys.path

import argparse
import csv
import importlib
import json
import math
import os
from dataclasses import asdict, dataclass

import cv2
import numpy as np

import prompt_geometry as pg
import temporal_tissue_tracking as ttt
from motion import Config as FlowConfig
from motion import estimate_affine as _estimate_affine
from motion import safe_background_mask as _safe_masks

TISSUE_RGB = [(40, 110, 255), (255, 140, 0), (170, 60, 220), (0, 200, 200)]
LK = dict(winSize=(25, 25), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
IDENTITY = np.array([[1.0, 0, 0], [0, 1.0, 0]])


@dataclass
class FootprintConfig:
    # Feature tracking inside tissue masks
    max_corners: int = 200
    quality: float = 0.01
    min_distance: int = 7
    erode_px: int = 4                # stay off mask edges (segmentation jitter)
    tool_margin_px: int = 7
    fb_error_px: float = 2.5
    # Robust fits
    ransac_px: float = 3.0
    min_inliers: int = 12
    min_inlier_ratio: float = 0.45
    holdout_frac: float = 0.3        # share of spatial blocks held out
    block_px: int = 32               # block size for hold-out and balancing
    reject_mult: float = 2.0         # tissue residual this many times others -> reject
    reject_min_px: float = 3.0
    parallax_px: float = 4.0         # tissues disagreeing by more -> flag
    max_drift_frac: float = 0.05     # accumulated error (x R) before re-referencing
    # Association
    tau_width: float = 0.5           # near: contour distance < tau_width * tool width
    tau_min_px: float = 10.0
    present_frac: float = 0.0005
    occluded_logit: float = 0.0      # SAM2 object score below this -> uncertain
    min_obs_s: float = 1.0           # dominance needs this much valid time
    dominance_margin: float = 0.25   # relative margin between normalized dwells
    window_s: float = 4.0
    window_step_s: float = 1.0
    min_motion_frac: float = 0.03    # camera motion below this (x R) is "too small"
    seed: int = 0


# --------------------------------------------------------------------------
# geometry helpers


def compose(M2, M1):
    return ttt.compose(M2, M1)


def apply(M, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    return pts @ M[:, :2].T + M[:, 2]


def invert(M):
    return cv2.invertAffineTransform(M.astype(np.float64))


def decompose(M):
    """(translation px at origin, rotation deg, scale) of a 2x3 affine."""
    a, b = M[0, 0], M[1, 0]
    return float(np.hypot(M[0, 2], M[1, 2])), float(np.degrees(np.arctan2(b, a))), float(np.hypot(a, b))


def usable(c):
    """Chain row with valid reference coordinates (stabilized, or a reference itself)."""
    return bool(c) and (c["status"] == "stabilized" or c["status"] == "reference"
                        or c["status"].startswith("new_reference"))


def region_of_point(x, y, geom, fov=None):
    """Nine-region id in a view with grid `geom`; 0 when outside the FOV.

    Points are never clipped: anything beyond the fitted FOV circle (or off
    the image / outside fov when given) is reported as 0 = outside.
    """
    if not (np.isfinite(x) and np.isfinite(y)):
        return 0
    if math.hypot(x - geom.cx, y - geom.cy) > geom.radius:
        return 0
    if fov is not None:
        h, w = fov.shape
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h) or not fov[yi, xi]:
            return 0
    return int(pg.region_of_offset(x - geom.cx, y - geom.cy, geom))


# --------------------------------------------------------------------------
# Experiment 2A/B: features and per-tissue motion


def track_features(g0, g1, region0, exclude1, fov):
    """Shi-Tomasi in region0, LK t->t+1 with forward-backward check."""
    cfg = _CFG
    pts = cv2.goodFeaturesToTrack(g0, maxCorners=cfg.max_corners, qualityLevel=cfg.quality,
                                  minDistance=cfg.min_distance,
                                  mask=region0.astype(np.uint8) * 255, blockSize=7)
    if pts is None:
        return np.zeros((0, 2)), np.zeros((0, 2)), 0
    p1, ok1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, **LK)
    pb, ok2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **LK)
    src, dst, back = pts.reshape(-1, 2), p1.reshape(-1, 2), pb.reshape(-1, 2)
    h, w = g0.shape
    xy = np.rint(dst).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    valid = np.zeros(len(src), bool)
    valid[inside] = fov[xy[inside, 1], xy[inside, 0]] & ~exclude1[xy[inside, 1], xy[inside, 0]]
    fb = np.linalg.norm(back - src, axis=1)
    good = (ok1.ravel() > 0) & (ok2.ravel() > 0) & valid & (fb <= cfg.fb_error_px)
    return src[good], dst[good], len(src)


def split_holdout(src, rng):
    """Hold out whole spatial blocks (not single points) so neighbours do not leak."""
    cfg = _CFG
    if len(src) == 0:
        return np.zeros(0, bool)
    cells = [tuple(c) for c in (src // cfg.block_px).astype(int)]
    uniq = sorted(set(cells))
    n_ho = max(1, int(round(cfg.holdout_frac * len(uniq)))) if len(uniq) >= 3 else 0
    ho_cells = set(map(tuple, np.array(uniq)[rng.choice(len(uniq), n_ho, replace=False)])) if n_ho else set()
    return np.array([c in ho_cells for c in cells])


def fit_affine(src, dst):
    """RANSAC affine; returns (M or None, inlier mask, info)."""
    cfg = _CFG
    info = {"n": len(src), "inliers": 0, "inlier_ratio": float("nan"), "reproj_px": float("nan")}
    if len(src) < max(6, cfg.min_inliers):
        return None, np.zeros(len(src), bool), {**info, "status": "too_few_features"}
    M, inl = cv2.estimateAffine2D(src.astype(np.float32), dst.astype(np.float32),
                                  method=cv2.RANSAC, ransacReprojThreshold=cfg.ransac_px,
                                  maxIters=2000, confidence=0.99, refineIters=10)
    if M is None or not np.isfinite(M).all():
        return None, np.zeros(len(src), bool), {**info, "status": "fit_failed"}
    inl = inl.ravel().astype(bool)
    err = np.linalg.norm(apply(M, src[inl]) - dst[inl], axis=1)
    info.update(inliers=int(inl.sum()), inlier_ratio=float(inl.mean()),
                reproj_px=float(np.median(err)) if len(err) else float("nan"))
    ok = info["inliers"] >= cfg.min_inliers and info["inlier_ratio"] >= cfg.min_inlier_ratio
    return (M if ok else None), inl, {**info, "status": "ok" if ok else "low_confidence"}


def coverage(src, mask):
    """Share of the mask's spatial blocks that hold at least one tracked feature."""
    b = _CFG.block_px
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0.0
    cells = set(zip(xs // b, ys // b))
    have = set(map(tuple, (src // b).astype(int))) if len(src) else set()
    return len(cells & have) / len(cells)


def balanced_sample(src_by_tissue, n_each, rng):
    """Up to n_each points per tissue, spread over spatial blocks (round robin)."""
    out = {}
    for k, src in src_by_tissue.items():
        cells = {}
        for idx, c in enumerate(map(tuple, (src // _CFG.block_px).astype(int))):
            cells.setdefault(c, []).append(idx)
        for v in cells.values():
            rng.shuffle(v)
        order, keys = [], list(cells)
        rng.shuffle(keys)
        while len(order) < min(n_each, len(src)):
            for c in keys:
                if cells[c]:
                    order.append(cells[c].pop())
                    if len(order) == n_each:
                        break
        out[k] = np.array(order, int)
    return out


def fit_multi(fit_src, fit_dst, rng):
    """Common affine from equal, spatially balanced samples of every reliable tissue.

    With three or more tissues, one whose residual under the common model is
    far above the others' (non-rigid deformation, parallax, bad tracking) is
    rejected and the model refitted. With two, neither can be singled out;
    their disagreement is reported instead. Returns (M or None, used, rejected).
    """
    cfg = _CFG
    rel = [h for h in fit_src if len(fit_src[h]) >= cfg.min_inliers]
    rejected, M = [], None
    while rel:
        n_each = min(len(fit_src[h]) for h in rel)
        pick = balanced_sample({h: fit_src[h] for h in rel}, n_each, rng)
        S = np.vstack([fit_src[h][pick[h]] for h in rel])
        D = np.vstack([fit_dst[h][pick[h]] for h in rel])
        M, _, _ = fit_affine(S, D)
        if M is None or len(rel) < 3:
            break
        res = {h: float(np.median(np.linalg.norm(apply(M, fit_src[h]) - fit_dst[h], axis=1)))
               for h in rel}
        worst = max(res, key=res.get)
        others = np.median([res[h] for h in rel if h != worst])
        if res[worst] > max(cfg.reject_min_px, cfg.reject_mult * others):
            rejected.append(worst)
            rel.remove(worst)
            continue
        break
    return (M if rel else None), rel, rejected


def direct_correspondences(g_ref, g_t, tissues_ref, tool_ref, tool_t, fov, rng):
    """Tissue features tracked straight from the reference frame to frame t.

    Used (a) to measure the true accumulated error of chained transforms,
    which per-pair errors cannot reveal when small biases repeat, and (b) to
    fit the multi_direct registration. Returns {tissue: (src, dst, holdout)}.
    """
    cfg = _CFG
    ex0 = pg.dilate(tool_ref, cfg.tool_margin_px) if tool_ref is not None else np.zeros_like(fov)
    ex1 = pg.dilate(tool_t, cfg.tool_margin_px) if tool_t is not None else np.zeros_like(fov)
    out = {}
    for h, m in tissues_ref.items():
        region = pg.erode(m, cfg.erode_px) & ~ex0 & pg.erode(fov, 5)
        src, dst, _ = track_features(g_ref, g_t, region, ex1, fov)
        out[h] = (src, dst, split_holdout(src, rng))
    return out


def check_error(T, corr):
    """Median error of a ref->t transform on direct correspondences."""
    if T is None or not corr:
        return float("nan"), 0
    s = np.vstack([v[0] for v in corr.values()]) if corr else np.zeros((0, 2))
    d = np.vstack([v[1] for v in corr.values()]) if corr else np.zeros((0, 2))
    if len(s) < _CFG.min_inliers:
        return float("nan"), len(s)
    return float(np.median(np.linalg.norm(apply(T, s) - d, axis=1))), len(s)


def register_pair(t, g0, g1, tissues0, tool0, tool1, fov, rng):
    """All registrations for frame pair t -> t+1.

    Returns {method: M or None} for none / global / single:<id> / multi,
    per-tissue records, held-out correspondences and diagnostics.
    """
    cfg = _CFG
    exclude0 = pg.dilate(tool0, cfg.tool_margin_px) if tool0 is not None else np.zeros_like(fov)
    exclude1 = pg.dilate(tool1, cfg.tool_margin_px) if tool1 is not None else np.zeros_like(fov)
    inner = pg.erode(fov, 5)
    per, fit_src, fit_dst, ho = {}, {}, {}, {}
    for hid, m in tissues0.items():
        region = pg.erode(m, cfg.erode_px) & ~exclude0 & inner
        src, dst, detected = track_features(g0, g1, region, exclude1, fov)
        hold = split_holdout(src, rng)
        M, inl, info = fit_affine(src[~hold], dst[~hold])
        c = np.array(np.nonzero(m)[::-1]).mean(axis=1) if m.any() else np.array([np.nan, np.nan])
        per[hid] = {"M": M, "detected": detected, "tracked": len(src), "heldout": int(hold.sum()),
                    "coverage": coverage(src, m), **info,
                    "centroid": c, "fit_inliers_src": src[~hold][inl], "fit_inliers_dst": dst[~hold][inl]}
        ho[hid] = (src[hold], dst[hold])
        if M is not None:
            fit_src[hid], fit_dst[hid] = src[~hold][inl], dst[~hold][inl]

    methods = {"none": IDENTITY.copy()}
    # Existing global registration: all tool-free FOV tissue, minus held-out blocks.
    bg = _safe_masks(tool0 if tool0 is not None else np.zeros_like(fov),
                     tool1 if tool1 is not None else np.zeros_like(fov), fov)
    for s, _ in ho.values():
        for x, y in s:
            cv2.circle(bg.view(np.uint8), (int(x), int(y)), 8, 0, -1)
    Mg, gq, gfail = _estimate_affine(g0, g1, bg.astype(bool), FlowConfig())
    methods["global"] = Mg
    for hid in tissues0:
        methods[f"single:{hid}"] = per[hid]["M"]

    Mm, rel, rejected = fit_multi(fit_src, fit_dst, rng)
    methods["multi"] = Mm
    disagreement = float("nan")
    # Disagreement between tissues (parallax / non-rigid motion), on their own points.
    ms = [h for h in fit_src if per[h]["M"] is not None]
    if len(ms) >= 2:
        pts = np.vstack([fit_src[h] for h in ms])
        disagreement = max(float(np.median(np.linalg.norm(apply(per[a]["M"], pts) - apply(per[b]["M"], pts), axis=1)))
                           for i, a in enumerate(ms) for b in ms[i + 1:])
    return {"t": t, "methods": methods, "per_tissue": per, "heldout": ho,
            "global_quality": {**gq, "status": gfail or "ok"}, "multi_rejected": rejected,
            "multi_tissues": rel, "disagreement_px": disagreement}


def heldout_error(M, ho):
    """Median error of M on held-out tissue correspondences (all tissues pooled)."""
    if M is None:
        return float("nan"), {}
    per, allerr = {}, []
    for hid, (s, d) in ho.items():
        if len(s):
            e = np.linalg.norm(apply(M, s) - d, axis=1)
            per[hid] = float(np.median(e))
            allerr.append(e)
    return (float(np.median(np.concatenate(allerr))) if allerr else float("nan")), per


# --------------------------------------------------------------------------
# Experiment 2D: reference chains


def build_chains(first, last, pairs, methods, R, check=None):
    """Per method: T_{ref->t}, reference frame, segment id and accumulated error.

    A chain continues while every pair transform exists. Its accumulated
    error is measured directly when `check(ref, t, T)` can (features tracked
    from the reference straight to t, independent of the pair fits), and
    otherwise bounded by sqrt(sum of squared per-pair held-out errors) --
    which assumes independent errors and misses repeated small biases. When
    a pair fails or the error exceeds max_drift_frac * R, the frame starts a
    new reference (new segment) instead of receiving falsely precise
    coordinates.
    """
    cfg = _CFG
    chains = {}
    for m in methods:
        rows = {first: {"T": IDENTITY.copy(), "ref": first, "segment": 0, "acc_err": 0.0,
                        "status": "reference"}}
        seg = 0
        for t in range(first, last):
            p = pairs[t]
            M = p["methods"].get(m)
            e = p["errors"].get(m, float("nan"))
            prev = rows[t]
            if m == "none":
                ce = check(first, t + 1, IDENTITY) if check is not None else float("nan")
                rows[t + 1] = {"T": IDENTITY.copy(), "ref": first, "segment": 0,
                               "acc_err": ce, "acc_measured": ce == ce, "status": "uncompensated"}
                continue
            acc = math.sqrt(prev["acc_err"] ** 2 + (e if e == e else 0.0) ** 2)
            measured = False
            if M is not None and check is not None:
                ce = check(prev["ref"], t + 1, compose(M, prev["T"]))
                if ce == ce:
                    acc, measured = ce, True
            if M is None or e != e or acc > cfg.max_drift_frac * R:
                seg += 1
                reason = "registration_failed" if M is None or e != e else "drift_limit"
                rows[t + 1] = {"T": IDENTITY.copy(), "ref": t + 1, "segment": seg, "acc_err": 0.0,
                               "status": f"new_reference ({reason})"}
            else:
                rows[t + 1] = {"T": compose(M, prev["T"]), "ref": prev["ref"], "segment": seg,
                               "acc_err": acc, "acc_measured": measured, "status": "stabilized"}
        chains[m] = rows
    return chains


def build_direct_chain(first, last, get_corr, R):
    """multi_direct: fit T_{ref->t} straight from reference-to-t correspondences.

    Per tissue a RANSAC affine on the non-held-out features keeps its inliers;
    the common transform uses equal, balanced samples (fit_multi). Its error
    is measured on the held-out blocks. Nothing is composed, so per-pair
    biases cannot accumulate. A frame that cannot be registered (or whose
    held-out error exceeds max_drift_frac * R) is left unstabilized; two such
    frames in a row start a new reference.
    """
    cfg = _CFG
    rows = {first: {"T": IDENTITY.copy(), "ref": first, "segment": 0, "acc_err": 0.0,
                    "acc_measured": True, "status": "reference"}}
    ref, seg, fails = first, 0, 0
    for t in range(first + 1, last + 1):
        corr = get_corr(ref, t)
        fit_src, fit_dst, ho = {}, {}, {}
        for h, (src, dst, hold) in corr.items():
            M, inl, _ = fit_affine(src[~hold], dst[~hold])
            if M is not None:
                fit_src[h], fit_dst[h] = src[~hold][inl], dst[~hold][inl]
            ho[h] = (src[hold], dst[hold])
        M, used, rejected = fit_multi(fit_src, fit_dst, np.random.default_rng(cfg.seed + t))
        err, _ = heldout_error(M, ho)
        if M is not None and err == err and err <= cfg.max_drift_frac * R:
            fails = 0
            rows[t] = {"T": M, "ref": ref, "segment": seg, "acc_err": err, "acc_measured": True,
                       "status": "stabilized", "tissues": " ".join(used)}
            continue
        fails += 1
        reason = "no transform" if M is None else ("no held-out check" if err != err else "error too large")
        if fails >= 2:
            ref, seg, fails = t, seg + 1, 0
            rows[t] = {"T": IDENTITY.copy(), "ref": t, "segment": seg, "acc_err": 0.0,
                       "acc_measured": True, "status": f"new_reference ({reason})"}
        else:
            rows[t] = {"T": None, "ref": ref, "segment": seg, "acc_err": float("nan"),
                       "acc_measured": False, "status": f"unstabilized ({reason})"}
    return rows


# --------------------------------------------------------------------------
# Experiment 3/4: tool geometry, distances, dwell


def tool_observations(seq, tool, tips, fov, geom, frames, pcfg, tcfg):
    """Distal working contour, its centroid, width and status per frame."""
    first, last = seq
    areas = {t: int(m.sum()) for t, m in tool.items()}
    obs, prev_ok = {}, None
    for t in range(first, last + 1):
        if t not in tool:
            obs[t] = {"status": "no_tool_mask"}
            prev_ok = None
            continue
        if t not in tips:
            obs[t] = {"status": "no_tip"}
            prev_ok = None
            continue
        metal = pg.pixel_quality_masks(frames[t], fov, pcfg)["metal_like"]
        tq = ttt.tip_quality(t, tool, tips, fov, geom, metal, areas, prev_ok, pcfg, tcfg)
        con = ttt.distal_contour(tool[t], tips[t], fov, geom, pcfg, tcfg)
        o = {"tip": tips[t], "tip_status": tq["status"], "tip_flags": tq["flags"],
             "contour": con, "width": con["width"]}
        if tq["status"] == "unreliable" or con["xs"] is None:
            o["status"] = "geometry_unreliable"
        else:
            o["status"] = "ok" if con["status"] == "ok" and tq["status"] == "reliable" else "uncertain"
            o["work"] = (float(np.mean(con["xs"])), float(np.mean(con["ys"])))
        obs[t] = o
        prev_ok = (tips[t], None) if tq["status"] in ("reliable", "uncertain") else None
    return obs


def tissue_status(t, hid, mask, metrics, fov_area):
    cfg = _CFG
    area = int(mask.sum()) if mask is not None else 0
    r = metrics.get((t, hid), {})
    logit = float(r.get("object_score_logit", "nan") or "nan")
    if area < cfg.present_frac * fov_area:
        return "not_visible", logit
    if logit == logit and logit < cfg.occluded_logit:
        return "uncertain", logit
    return "visible", logit


def dwell_summary(samples, hids, t0, t1):
    """Dwell per tissue between times t0 and t1 (inclusive start, exclusive end)."""
    cfg = _CFG
    sel = [s for s in samples if t0 <= s["time_s"] < t1]
    out = {"t0": t0, "t1": t1, "frames": len(sel)}
    tool_t = sum(s["dt"] for s in sel if s["tool_status"] in ("ok", "uncertain"))
    out["tool_evaluable_s"] = tool_t
    out["no_tool_mask_s"] = sum(s["dt"] for s in sel if s["tool_status"] == "no_tool_mask")
    out["tool_unreliable_s"] = sum(s["dt"] for s in sel if s["tool_status"] in ("geometry_unreliable", "no_tip"))
    stats = {}
    for h in hids:
        valid = [s for s in sel if s[f"valid_{h}"]]
        vt = sum(s["dt"] for s in valid)
        dw = sum(s["dt"] for s in valid if s[f"near_{h}"])
        stats[h] = {"valid_s": vt, "dwell_s": dw, "dwell_frac": dw / vt if vt else float("nan"),
                    "valid_frames": len(valid)}
    out["tissues"] = stats
    amb = [s for s in sel if s["near_label"].count("+")]
    out["ambiguous_frames"] = len(amb)
    cands = [(v["dwell_frac"], h) for h, v in stats.items()
             if v["valid_s"] >= cfg.min_obs_s and v["dwell_s"] > 0]
    cands.sort(reverse=True)
    if not cands:
        out["dominant"], out["decision"] = "", "insufficient_observation"
    elif len(cands) == 1:
        out["dominant"], out["decision"] = cands[0][1], "dominant (only candidate with dwell)"
    else:
        (f1, h1), (f2, h2) = cands[0], cands[1]
        margin = (f1 - f2) / f1 if f1 else 0.0
        out["margin"] = margin
        if margin >= cfg.dominance_margin:
            out["dominant"], out["decision"] = h1, f"dominant (margin {margin:.2f})"
        else:
            out["dominant"], out["decision"] = "", f"ambiguous {h1}~{h2} (margin {margin:.2f})"
    return out


# --------------------------------------------------------------------------
# footprints


def histogram(samples, key, weight="dt"):
    """Time-weighted 9-bin histogram (regions 1..9), normalized; plus counts."""
    h = np.zeros(9)
    n = 0
    for s in samples:
        r = s[key]
        if 1 <= r <= 9:
            h[r - 1] += s[weight]
            n += 1
    tot = h.sum()
    return (h / tot if tot > 0 else h), n, tot


def jsd(p, q):
    """Jensen-Shannon distance (base 2, 0..1). NaN if either is empty."""
    if p.sum() == 0 or q.sum() == 0:
        return float("nan")
    m = 0.5 * (p + q)

    def kl(a, b):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return math.sqrt(max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m)))


def concentration(p):
    """(max share, normalized entropy) -- entropy 0 = one region, 1 = uniform."""
    if p.sum() == 0:
        return float("nan"), float("nan")
    nz = p[p > 0]
    return float(p.max()), max(0.0, float(-(nz * np.log(nz)).sum() / math.log(9)))


# --------------------------------------------------------------------------
# plots


def draw_donut(ax, hist, title, geom_ratio=1.0 / 3.0, offset_deg=0.0, n=None, cmap="Blues"):
    """Nine-region donut: region 1 centre, regions 2-9 clockwise from 12:00."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Wedge
    cm = plt.get_cmap(cmap)
    vmax = max(hist.max(), 1e-9)
    for k in range(2, 10):
        a = offset_deg + 45 * (k - 2)                 # clock degrees
        th1, th2 = 90 - (a + 45), 90 - a              # matplotlib: CCW from +x
        v = hist[k - 1]
        ax.add_patch(Wedge((0, 0), 1.0, th1, th2, width=1 - geom_ratio,
                           facecolor=cm(0.08 + 0.85 * v / vmax) if v > 0 else "#f3f4f6",
                           edgecolor="white", lw=1.5))
        mid = math.radians(90 - (a + 22.5))
        rr = (1 + geom_ratio) / 2
        ax.text(rr * math.cos(mid), rr * math.sin(mid), f"{k}\n{100 * v:.0f}%" if v > 0 else f"{k}",
                ha="center", va="center", fontsize=8,
                color="white" if v / vmax > 0.55 else "#111827")
    v = hist[0]
    ax.add_patch(Circle((0, 0), geom_ratio, facecolor=cm(0.08 + 0.85 * v / vmax) if v > 0 else "#f3f4f6",
                        edgecolor="white", lw=1.5))
    ax.text(0, 0, f"1\n{100 * v:.0f}%" if v > 0 else "1", ha="center", va="center", fontsize=8,
            color="white" if v / vmax > 0.55 else "#111827")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title + (f"\n(n={n} frames)" if n is not None else ""), fontsize=9)


def figure_layout(path, frame_bgr, fov, geom):
    """Visual check of the nine-region numbering on the real view and the donut."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.4), dpi=110, layout="constrained")
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    regions = pg.region_map(fov, geom)
    tint = rgb.copy()
    pal = (np.array(plt.get_cmap("tab10").colors[:9]) * 255).astype(np.uint8)
    for r in range(1, 10):
        sel = regions == r
        tint[sel] = (0.6 * tint[sel] + 0.4 * pal[r - 1]).astype(np.uint8)
    ax[0].imshow(tint)
    for r in range(1, 10):
        x, y = pg.region_anchor(r, geom, 0.0 if r == 1 else 0.6)
        ax[0].text(x, y, str(r), color="white", fontsize=14, ha="center", va="center", fontweight="bold")
    ax[0].set_xlim(geom.cx - geom.radius - 10, geom.cx + geom.radius + 10)
    ax[0].set_ylim(geom.cy + geom.radius + 10, geom.cy - geom.radius - 10)
    ax[0].set_axis_off()
    ax[0].set_title("Grid on the camera view (region 2 = 12:00-1:30, clockwise)", fontsize=9)
    draw_donut(ax[1], np.arange(1, 10) / 45.0, "Donut plot numbering")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# experiment per sequence

_CFG = FootprintConfig()


def load_tissues(tissue_run, seq):
    first, last = seq
    sdir = os.path.join(tissue_run, f"seq_{first:03d}_{last:03d}")
    pdir = os.path.join(sdir, "propagated")
    if not os.path.isdir(pdir):
        return [], {}, {}
    hids = sorted(os.listdir(pdir))
    masks = {h: {} for h in hids}
    for h in hids:
        for t in range(first, last + 1):
            p = os.path.join(pdir, h, f"frame_{t:03d}.png")
            if os.path.exists(p):
                masks[h][t] = cv2.imread(p, 0) > 0
    metrics = {}
    mp = os.path.join(sdir, "per_frame_metrics.csv")
    if os.path.exists(mp):
        for r in csv.DictReader(open(mp)):
            metrics[(int(r["frame"]), r["hypothesis"])] = r
    return hids, masks, metrics


def run_sequence(seq, frames, timestamps, tool, tips, fov, geom, tissue_run, out_dir,
                 pcfg, tcfg, stab_method="multi"):
    cfg = _CFG
    first, last = seq
    sdir = os.path.join(out_dir, f"seq_{first:03d}_{last:03d}")
    os.makedirs(sdir, exist_ok=True)
    R = geom.radius
    fov_area = int(fov.sum())
    rng = np.random.default_rng(cfg.seed)
    hids, tmasks, tmetrics = load_tissues(tissue_run, seq)
    if not hids:
        raise SystemExit(f"no propagated tissue masks for {first}:{last} in {tissue_run}")
    gray = {t: cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY) for t in range(first, last + 1)}

    # ---- Experiment 2: registration for every pair, every method
    pairs = {}
    for t in range(first, last):
        tis0 = {h: tmasks[h][t] & fov for h in hids if t in tmasks[h]
                and tissue_status(t, h, tmasks[h][t], tmetrics, fov_area)[0] != "not_visible"}
        p = register_pair(t, gray[t], gray[t + 1], tis0, tool.get(t), tool.get(t + 1), fov, rng)
        p["errors"], p["errors_per_tissue"] = {}, {}
        for m, M in p["methods"].items():
            p["errors"][m], p["errors_per_tissue"][m] = heldout_error(M, p["heldout"])
        pairs[t] = p
    # A tissue that drops out leaves its single-tissue method undefined for
    # that pair: record it as a failed registration, not a missing key.
    methods = list(dict.fromkeys(m for p in pairs.values() for m in p["methods"])) or ["none"]
    for p in pairs.values():
        for m in methods:
            p["methods"].setdefault(m, None)
            p["errors"].setdefault(m, float("nan"))
            p["errors_per_tissue"].setdefault(m, {})
    direct_cache = {}

    def get_corr(ref, t):
        if (ref, t) not in direct_cache:
            tis = {h: tmasks[h][ref] & fov for h in hids if ref in tmasks[h]
                   and tissue_status(ref, h, tmasks[h][ref], tmetrics, fov_area)[0] != "not_visible"}
            direct_cache[(ref, t)] = direct_correspondences(
                gray[ref], gray[t], tis, tool.get(ref), tool.get(t), fov,
                np.random.default_rng(cfg.seed + 1000 * ref + t))
        return direct_cache[(ref, t)]

    chains = build_chains(first, last, pairs, methods, R,
                          check=lambda ref, t, T: check_error(T, get_corr(ref, t))[0])
    chains["multi_direct"] = build_direct_chain(first, last, get_corr, R)
    methods = methods + ["multi_direct"]

    # Landmark alignment: tissues mapped into each method's reference view.
    landmark = []
    for m in methods:
        for t in range(first + 1, last + 1):
            c = chains[m][t]
            if c["status"] not in ("stabilized", "uncompensated"):
                continue
            Tinv = invert(c["T"])
            for h in hids:
                if t not in tmasks[h] or c["ref"] not in tmasks[h]:
                    continue
                mt, mr = tmasks[h][t] & fov, tmasks[h][c["ref"]] & fov
                if not mt.any() or not mr.any():
                    continue
                warped = cv2.warpAffine(mt.astype(np.uint8), Tinv.astype(np.float32),
                                        fov.shape[::-1], flags=cv2.INTER_NEAREST).astype(bool)
                ct = apply(Tinv, np.array(np.nonzero(mt)[::-1]).mean(axis=1))[0]
                cr = np.array(np.nonzero(mr)[::-1]).mean(axis=1)
                landmark.append({"method": m, "frame": t, "tissue": h, "ref": c["ref"],
                                 "centroid_err_px": float(np.linalg.norm(ct - cr)),
                                 "iou_with_ref": ats_iou(warped, mr)})

    # ---- Experiment 1: per-frame tissue records
    tissue_rows = []
    for t in range(first, last + 1):
        for h in hids:
            m = tmasks[h].get(t)
            st, logit = tissue_status(t, h, m, tmetrics, fov_area) if m is not None else ("not_visible", float("nan"))
            row = {"frame": t, "time_s": timestamps[t], "tissue": h, "status": st,
                   "object_score_logit": logit,
                   "area_px": int((m & fov).sum()) if m is not None else 0}
            if m is not None and m.any():
                c = np.array(np.nonzero(m & fov)[::-1]).mean(axis=1)
                row.update(centroid_x=round(c[0], 1), centroid_y=round(c[1], 1))
            p = pairs.get(t)
            if p and h in p["per_tissue"]:
                pt = p["per_tissue"][h]
                row.update(features_detected=pt["detected"], features_tracked=pt["tracked"],
                           heldout=pt["heldout"], inliers=pt["inliers"],
                           inlier_ratio=round(pt["inlier_ratio"], 3),
                           reproj_px=round(pt["reproj_px"], 3), coverage=round(pt["coverage"], 3),
                           motion_status=pt["status"])
                if pt["M"] is not None and np.isfinite(pt["centroid"]).all():
                    own = apply(pt["M"], pt["centroid"])[0] - pt["centroid"]
                    row.update(displacement_px=round(float(np.linalg.norm(own)), 2))
                    Mc = p["methods"].get("multi")
                    if Mc is not None:
                        cam = apply(Mc, pt["centroid"])[0] - pt["centroid"]
                        row.update(displacement_vs_camera_px=round(float(np.linalg.norm(own - cam)), 2))
            tissue_rows.append(row)

    # ---- Experiments 3/4: tool geometry, distances, dwell
    obs = tool_observations(seq, tool, tips, fov, geom, frames, pcfg, tcfg)
    samples = []
    for t in range(first, last + 1):
        o = obs[t]
        dt = (timestamps[t + 1] - timestamps[t]) if t + 1 < len(timestamps) else (timestamps[t] - timestamps[t - 1])
        s = {"frame": t, "time_s": timestamps[t], "dt": dt, "tool_status": o["status"]}
        width = o.get("width", float("nan"))
        tau = max(cfg.tau_min_px, cfg.tau_width * width) if width == width else float("nan")
        s.update(tool_width_px=width, tau_px=tau)
        near = []
        for h in hids:
            m = tmasks[h].get(t)
            st = tissue_status(t, h, m, tmetrics, fov_area)[0] if m is not None else "not_visible"
            s[f"tissue_{h}"] = st
            d_c = d_tip = float("nan")
            if o["status"] in ("ok", "uncertain") and st != "not_visible":
                d_tip, _, _, d_c = ttt.mask_distances(m & fov, o["tip"], o["contour"])
            s[f"dist_{h}"] = d_c
            s[f"dist_norm_{h}"] = d_c / width if width == width and width > 0 else float("nan")
            s[f"tipdist_{h}"] = d_tip
            s[f"valid_{h}"] = o["status"] in ("ok", "uncertain") and st == "visible"
            s[f"near_{h}"] = bool(s[f"valid_{h}"] and d_c < tau)
            if s[f"near_{h}"]:
                near.append(h)
        s["near_label"] = "+".join(near) if near else ("none" if o["status"] in ("ok", "uncertain")
                                                      else o["status"])
        # Working location: raw and in each method's reference view
        if "work" in o:
            x, y = o["work"]
            s.update(work_x=round(x, 1), work_y=round(y, 1), region_raw=region_of_point(x, y, geom, fov),
                     # How far the point could move before its region changes.
                     boundary_dist_px=round(min(pg.distance_to_region_boundary(x, y, geom),
                                                geom.radius - math.hypot(x - geom.cx, y - geom.cy)), 1))
            for m in ("global", "multi", "multi_direct"):
                c = chains.get(m, {}).get(t)
                if usable(c):
                    xr, yr = apply(invert(c["T"]), [x, y])[0]
                    s[f"correction_px_{m}"] = round(float(math.hypot(xr - x, yr - y)), 1)
                    s.update({f"ref_{m}": c["ref"], f"segment_{m}": c["segment"],
                              f"work_ref_x_{m}": round(xr, 1), f"work_ref_y_{m}": round(yr, 1),
                              f"region_stab_{m}": region_of_point(xr, yr, geom),
                              f"acc_err_{m}": round(c["acc_err"], 2)})
                else:
                    s.update({f"region_stab_{m}": -1, f"segment_{m}": c["segment"] if c else -1})
            # Exploratory anatomy-relative position (relative to each near tissue)
            for h in near:
                mm = tmasks[h][t] & fov
                ys, xs = np.nonzero(mm)
                sc = math.sqrt(len(xs))
                s[f"rel_{h}_x"] = round((x - xs.mean()) / sc, 3)
                s[f"rel_{h}_y"] = round((y - ys.mean()) / sc, 3)
        else:
            s.update(region_raw=-1, region_stab_global=-1, region_stab_multi=-1,
                     region_stab_multi_direct=-1)
        samples.append(s)

    t_start, t_end = timestamps[first], samples[-1]["time_s"] + samples[-1]["dt"]
    dwell_all = dwell_summary(samples, hids, t_start, t_end)
    windows = []
    if t_end - t_start <= cfg.window_s:
        windows.append(dwell_all)
    else:
        w0 = t_start
        while w0 + cfg.window_s <= t_end + 1e-9:
            windows.append(dwell_summary(samples, hids, w0, w0 + cfg.window_s))
            w0 += cfg.window_step_s
    for s in samples:
        s["dominant_window"] = next((w["dominant"] for w in windows if w["t0"] <= s["time_s"] < w["t1"]), "")

    # ---- Experiment 5: footprints
    assoc = [s for s in samples if s.get("region_raw", -1) != -1 and s["near_label"] not in
             ("none", "no_tool_mask", "no_tip", "geometry_unreliable")]
    fp = {}
    for m in ("global", "multi", "multi_direct"):
        comp = [s for s in assoc if s.get(f"region_stab_{m}", -1) != -1]
        segs = sorted({s[f"segment_{m}"] for s in comp})
        per_seg = {}
        for g in segs:
            cs = [s for s in comp if s[f"segment_{m}"] == g]
            raw, n_raw, _ = histogram(cs, "region_raw")
            stab, n_stab, _ = histogram(cs, f"region_stab_{m}")
            per_seg[g] = {"n": len(cs), "raw": raw, "stab": stab, "n_raw": n_raw, "n_stab": n_stab,
                          "outside_ref_fov": sum(1 for s in cs if s[f"region_stab_{m}"] == 0),
                          "ref_frame": cs[0][f"ref_{m}"] if cs else None,
                          "duration_s": sum(s["dt"] for s in cs)}
            cats = {}
            for lab in sorted({s["near_label"] for s in cs}):
                sub = [s for s in cs if s["near_label"] == lab]
                cats[lab] = {"n": len(sub), "raw": histogram(sub, "region_raw")[0],
                             "stab": histogram(sub, f"region_stab_{m}")[0]}
            dom = [s for s in cs if s["dominant_window"] and s["dominant_window"] in s["near_label"].split("+")]
            cats["dominant_tissue"] = {"n": len(dom), "raw": histogram(dom, "region_raw")[0],
                                       "stab": histogram(dom, f"region_stab_{m}")[0]}
            per_seg[g]["categories"] = cats
            # Temporal consistency: first vs second half of the comparison samples.
            half = len(cs) // 2
            if half >= 2:
                a, b = cs[:half], cs[half:]
                per_seg[g]["jsd_halves_raw"] = jsd(histogram(a, "region_raw")[0], histogram(b, "region_raw")[0])
                per_seg[g]["jsd_halves_stab"] = jsd(histogram(a, f"region_stab_{m}")[0],
                                                    histogram(b, f"region_stab_{m}")[0])
            per_seg[g]["jsd_raw_vs_stab"] = jsd(raw, stab)
            per_seg[g]["conc_raw"], per_seg[g]["conc_stab"] = concentration(raw), concentration(stab)
            per_seg[g]["acc_err_max"] = max((s.get(f"acc_err_{m}", 0) or 0) for s in cs) if cs else float("nan")
        fp[m] = {"segments": per_seg, "unstabilized": sum(1 for s in assoc if s.get(f"region_stab_{m}", -1) == -1)}
    raw_all = histogram(assoc, "region_raw")

    # Camera motion magnitude (stabilization method): how far the view moved.
    pts = np.array([[geom.cx, geom.cy]] + [list(pg.region_anchor(r, geom, 0.9)) for r in range(2, 10)])
    motion = []
    for t in range(first, last + 1):
        c = chains[stab_method][t]
        if usable(c):
            d = np.linalg.norm(apply(c["T"], pts) - pts, axis=1)
            tr, rot, sc = decompose(c["T"])
            motion.append({"frame": t, "segment": c["segment"], "mean_disp_px": float(d.mean()),
                           "max_disp_px": float(d.max()), "rotation_deg": rot, "scale": sc})

    result = {"sequence": f"{first}:{last}", "hypotheses": hids, "pairs": pairs, "chains": chains,
              "landmark": landmark, "tissue_rows": tissue_rows, "samples": samples,
              "dwell": dwell_all, "windows": windows, "footprints": fp, "raw_all": raw_all,
              "motion": motion, "obs": obs, "methods": methods}
    write_outputs(sdir, seq, result, frames, tool, tmasks, fov, geom, stab_method)
    return result


def ats_iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else float("nan")


# --------------------------------------------------------------------------
# outputs


def _round(v):
    if isinstance(v, (float, np.floating)):
        return round(float(v), 4)
    return v


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _round(v) for k, v in r.items()})


def registration_rows(result):
    rows = []
    for t, p in sorted(result["pairs"].items()):
        for m in result["methods"]:
            c = result["chains"][m][t + 1]
            # multi_direct has no pair transform: report its ref->t transform.
            M = p["methods"].get(m) if m != "multi_direct" else c["T"]
            tr, rot, sc = decompose(M) if M is not None else (np.nan, np.nan, np.nan)
            rows.append({"pair": f"{t}->{t + 1}", "method": m, "available": M is not None,
                         "heldout_err_px": p["errors"].get(m, float("nan")),
                         **{f"heldout_err_{h}_px": v for h, v in p["errors_per_tissue"].get(m, {}).items()},
                         "translation_px": tr, "rotation_deg": rot, "scale": sc,
                         "chain_status": c["status"], "segment": c["segment"], "reference": c["ref"],
                         "acc_err_px": c["acc_err"], "acc_measured": c.get("acc_measured", False),
                         "matrix": json.dumps(np.round(M, 5).tolist()) if M is not None else "",
                         "multi_tissues": " ".join(p["multi_tissues"]) if m == "multi" else "",
                         "multi_rejected": " ".join(p["multi_rejected"]) if m == "multi" else "",
                         "tissue_disagreement_px": p["disagreement_px"] if m == "multi" else ""})
    return rows


def write_outputs(sdir, seq, res, frames, tool, tmasks, fov, geom, stab_method):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first, last = seq
    hids = res["hypotheses"]

    # masks with persistent ids
    for h in hids:
        d = os.path.join(sdir, "tissue_masks", h)
        os.makedirs(d, exist_ok=True)
        for t, m in tmasks[h].items():
            cv2.imwrite(os.path.join(d, f"frame_{t:03d}.png"), (m & fov).astype(np.uint8) * 255)
    write_csv(os.path.join(sdir, "tissue_tracks.csv"), res["tissue_rows"])
    write_csv(os.path.join(sdir, "registration.csv"), registration_rows(res))
    write_csv(os.path.join(sdir, "landmark_alignment.csv"), res["landmark"])
    write_csv(os.path.join(sdir, "tool_tissue_samples.csv"), res["samples"])
    write_csv(os.path.join(sdir, "windows.csv"),
              [{"t0": w["t0"], "t1": w["t1"], "dominant": w["dominant"], "decision": w["decision"],
                **{f"{h}_{k}": v for h, st in w["tissues"].items() for k, v in st.items()}}
               for w in res["windows"]])
    with open(os.path.join(sdir, "dwell_summary.json"), "w") as f:
        json.dump(res["dwell"], f, indent=1, default=float)
    fp_json = {m: {"unstabilized": v["unstabilized"],
                   "segments": {g: {k: (x.tolist() if isinstance(x, np.ndarray) else
                                        ({c: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                                              for kk, vv in cv.items()} for c, cv in x.items()}
                                         if k == "categories" else x))
                                    for k, x in seg.items()} for g, seg in v["segments"].items()}}
               for m, v in res["footprints"].items()}
    with open(os.path.join(sdir, "footprints.json"), "w") as f:
        json.dump(fp_json, f, indent=1, default=float)

    ts = [s["time_s"] for s in res["samples"]]
    # distances vs time
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), dpi=110, layout="constrained", sharex=True)
    for k, h in enumerate(hids):
        col = np.array(TISSUE_RGB[k % 4]) / 255
        ax[0].plot(ts, [s[f"dist_{h}"] for s in res["samples"]], "-o", ms=3, color=col, label=f"{h} contour")
        ax[0].plot(ts, [s[f"tipdist_{h}"] for s in res["samples"]], "--", color=col, alpha=0.6,
                   label=f"{h} skeleton tip")
        ax[1].plot(ts, [s[f"dist_norm_{h}"] for s in res["samples"]], "-o", ms=3, color=col, label=h)
    ax[0].plot(ts, [s["tau_px"] for s in res["samples"]], ":", color="black", label="tau (px)")
    ax[1].axhline(_CFG.tau_width, ls=":", color="black", label=f"tau = {_CFG.tau_width} x width")
    for s in res["samples"]:
        if s["tool_status"] not in ("ok", "uncertain"):
            for a in ax:
                a.axvspan(s["time_s"], s["time_s"] + s["dt"], color="#fecaca", lw=0, zorder=0)
        elif "+" in s["near_label"]:
            for a in ax:
                a.axvspan(s["time_s"], s["time_s"] + s["dt"], color="#fde68a", lw=0, zorder=0)
    ax[0].set_ylabel("distance (px)")
    ax[1].set_ylabel("distance / tool width")
    ax[1].set_xlabel("time (s)")
    ax[0].set_title("MEASURED tool-to-tissue distance (red = tool geometry unavailable, "
                    "yellow = near several tissues)", fontsize=9, loc="left")
    for a in ax:
        a.legend(fontsize=7, frameon=False, ncol=3)
        a.grid(alpha=0.3)
    fig.savefig(os.path.join(sdir, "distances.png"), facecolor="white")
    plt.close(fig)

    # dwell bars
    d = res["dwell"]
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=110, layout="constrained")
    for k, h in enumerate(hids):
        st = d["tissues"][h]
        ax.bar(k, st["valid_s"], color="#e5e7eb", label="valid observation" if k == 0 else None)
        ax.bar(k, st["dwell_s"], color=np.array(TISSUE_RGB[k % 4]) / 255, label="dwell (near)" if k == 0 else None)
        ax.text(k, st["valid_s"], f"{st['dwell_s']:.2f}s / {st['valid_s']:.2f}s", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(hids)), hids)
    ax.set_ylabel("seconds")
    ax.set_title(f"Dwell (proxy, not confirmed contact): {d['decision']}", fontsize=9, loc="left")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(os.path.join(sdir, "dwell.png"), facecolor="white")
    plt.close(fig)

    # registration comparison
    rr = registration_rows(res)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), dpi=110, layout="constrained")
    for m in res["methods"]:
        x = [int(r["pair"].split("->")[0]) for r in rr if r["method"] == m]
        ax[0].plot(x, [r["heldout_err_px"] for r in rr if r["method"] == m], "-o", ms=3, label=m)
        if m != "none":
            ax[1].plot(x, [r["acc_err_px"] if r["chain_status"] == "stabilized" else np.nan
                           for r in rr if r["method"] == m], "-o", ms=3, label=m)
    ax[0].set_title("Held-out tissue correspondence error per frame pair (px)", fontsize=9, loc="left")
    ax[1].set_title("Accumulated chain error (px); gaps = new reference", fontsize=9, loc="left")
    for a in ax:
        a.legend(fontsize=7, frameon=False)
        a.grid(alpha=0.3)
    fig.savefig(os.path.join(sdir, "registration.png"), facecolor="white")
    plt.close(fig)

    # footprint donuts
    fpm = res["footprints"][stab_method]["segments"]
    for g, seg in fpm.items():
        fig, ax = plt.subplots(1, 2, figsize=(9, 4.6), dpi=110, layout="constrained")
        draw_donut(ax[0], seg["raw"], "Raw (camera coordinates)", n=seg["n"])
        draw_donut(ax[1], seg["stab"], f"Camera-compensated ({stab_method}, ref frame {seg['ref_frame']})",
                   n=seg["n_stab"], cmap="Greens")
        fig.suptitle(f"Sequence {first}-{last}: tool working location while near a tissue "
                     f"(time-weighted; {seg['outside_ref_fov']} outside reference FOV)", fontsize=9)
        fig.savefig(os.path.join(sdir, f"footprint_raw_vs_stabilized_seg{g}.png"), facecolor="white")
        plt.close(fig)
        cats = seg["categories"]
        fig, ax = plt.subplots(2, len(cats), figsize=(3.6 * len(cats), 7.4), dpi=105, squeeze=False,
                               layout="constrained")
        for c, (lab, v) in enumerate(cats.items()):
            draw_donut(ax[0, c], v["raw"], f"{lab}: raw", n=v["n"])
            draw_donut(ax[1, c], v["stab"], f"{lab}: compensated", n=v["n"], cmap="Greens")
        fig.suptitle("Tissue-specific footprints (H1+H2 = near both: kept separate, not assigned)", fontsize=9)
        fig.savefig(os.path.join(sdir, f"footprint_by_tissue_seg{g}.png"), facecolor="white")
        plt.close(fig)

    # heatmap of working locations in the reference view(s)
    samp = [s for s in res["samples"] if f"work_ref_x_{stab_method}" in s]
    if samp:
        ref = samp[0][f"ref_{stab_method}"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 5.4), dpi=110, layout="constrained")
        seg0 = [s for s in samp if s.get(f"segment_{stab_method}") == 0]
        for a, (kx, ky, title, img_f, sel) in zip(ax, (
                ("work_x", "work_y", "raw camera coordinates", first, seg0),
                (f"work_ref_x_{stab_method}", f"work_ref_y_{stab_method}",
                 f"reference view (frame {ref}, segment 0)", ref, seg0))):
            a.imshow(cv2.cvtColor(frames[img_f], cv2.COLOR_BGR2RGB), alpha=0.55)
            xs = np.array([s[kx] for s in sel])
            ys = np.array([s[ky] for s in sel])
            H, xe, ye = np.histogram2d(xs, ys, bins=[np.arange(0, 1281, 16), np.arange(0, 721, 16)],
                                       weights=[s["dt"] for s in sel])
            H = cv2.GaussianBlur(H.T.astype(np.float32), (0, 0), 1.5)
            a.imshow(np.ma.masked_less_equal(H, H.max() * 0.05), extent=(0, 1280, 720, 0),
                     cmap="inferno", alpha=0.75)
            a.scatter(xs, ys, s=8, c="cyan", edgecolors="none")
            _draw_grid(a, geom)
            a.set_xlim(geom.cx - geom.radius - 10, geom.cx + geom.radius + 10)
            a.set_ylim(geom.cy + geom.radius + 10, geom.cy - geom.radius - 10)
            a.set_axis_off()
            a.set_title(f"Working-end locations, {title}", fontsize=9)
        fig.savefig(os.path.join(sdir, "working_location_heatmap.png"), facecolor="white")
        plt.close(fig)

    # per-frame region assignment strip
    fig, ax = plt.subplots(figsize=(11, 3), dpi=110, layout="constrained")
    ax.plot(ts, [s.get("region_raw", -1) if s.get("region_raw", -1) > 0 else np.nan for s in res["samples"]],
            "o-", ms=4, label="raw region")
    ax.plot(ts, [s.get(f"region_stab_{stab_method}", -1) if s.get(f"region_stab_{stab_method}", -1) > 0
                 else np.nan for s in res["samples"]], "s--", ms=4, label="compensated region")
    ax.set_yticks(range(1, 10))
    ax.set_ylabel("region")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    ax.set_title("Per-frame nine-region assignment of the working location (all frames with tool geometry)",
                 fontsize=9, loc="left")
    fig.savefig(os.path.join(sdir, "region_assignment.png"), facecolor="white")
    plt.close(fig)

    write_videos(sdir, seq, res, frames, tool, tmasks, fov, geom, stab_method)


def _draw_grid(ax, geom):
    from matplotlib.patches import Circle
    ax.add_patch(Circle((geom.cx, geom.cy), geom.radius, fill=False, ec="white", lw=0.8))
    ax.add_patch(Circle((geom.cx, geom.cy), geom.center_radius, fill=False, ec="white", lw=0.8))
    for i in range(8):
        a = math.radians(geom.sector_offset_deg + 45 * i)
        ax.plot([geom.cx + geom.center_radius * math.sin(a), geom.cx + geom.radius * math.sin(a)],
                [geom.cy - geom.center_radius * math.cos(a), geom.cy - geom.radius * math.cos(a)],
                color="white", lw=0.8)


def _cv_grid(img, geom, color=(255, 255, 255)):
    c = (int(geom.cx), int(geom.cy))
    cv2.circle(img, c, int(geom.radius), color, 1, cv2.LINE_AA)
    cv2.circle(img, c, int(geom.center_radius), color, 1, cv2.LINE_AA)
    for i in range(8):
        a = math.radians(geom.sector_offset_deg + 45 * i)
        p1 = (int(geom.cx + geom.center_radius * math.sin(a)), int(geom.cy - geom.center_radius * math.cos(a)))
        p2 = (int(geom.cx + geom.radius * math.sin(a)), int(geom.cy - geom.radius * math.cos(a)))
        cv2.line(img, p1, p2, color, 1, cv2.LINE_AA)


def _caption(width, lines, h=112):
    cap = np.full((h, width, 3), 255, np.uint8)
    for n, (text, col) in enumerate(lines[:7]):
        cv2.putText(cap, text, (6, 15 + 15 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return cap


def write_videos(sdir, seq, res, frames, tool, tmasks, fov, geom, stab_method, fps=3.0):
    first, last = seq
    hids = res["hypotheses"]
    x0, x1, y0, y1 = ttt._crop_box(fov)
    trail = []
    comps = []
    for s in res["samples"]:
        t = s["frame"]
        rgb = cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB)
        # Left: camera view
        a = rgb.copy()
        _cv_grid(a, geom, (230, 230, 230))
        for k, h in enumerate(hids):
            m = tmasks[h].get(t)
            if m is not None and m.any():
                col = TISSUE_RGB[k % 4]
                a[m & fov] = (0.65 * a[m & fov] + 0.35 * np.array(col)).astype(np.uint8)
                cnts, _ = cv2.findContours((m & fov).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(a, cnts, -1, col, 2)
                ys, xs = np.nonzero(m & fov)
                cv2.putText(a, h, (int(xs.mean()) - 15, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (255, 255, 255), 3, cv2.LINE_AA)
        tm = tool.get(t)
        if tm is not None:
            cnts, _ = cv2.findContours(tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(a, cnts, -1, (0, 230, 0), 2)
        o = res["obs"][t]
        if o.get("contour") and o["contour"]["xs"] is not None:
            a[o["contour"]["ys"], o["contour"]["xs"]] = (255, 0, 255)
        if "work_x" in s:
            cv2.drawMarker(a, (int(s["work_x"]), int(s["work_y"])), (255, 230, 0), cv2.MARKER_DIAMOND, 22, 3)
        c = res["chains"][stab_method][t]
        lines = [(f"frame {t}  t={s['time_s']:.2f}s  CAMERA VIEW", (0, 0, 0)),
                 (f"tool: {s['tool_status']}  width {s['tool_width_px']:.0f}px  tau {s['tau_px']:.0f}px"
                  if s["tool_width_px"] == s["tool_width_px"] else f"tool: {s['tool_status']}", (0, 0, 0)),
                 ("dist: " + "  ".join(f"{h} {s[f'dist_{h}']:.0f}px" if s[f"dist_{h}"] == s[f"dist_{h}"]
                                       else f"{h} -" for h in hids), (0, 0, 0)),
                 (f"near: {s['near_label']}   window dominant: {s['dominant_window'] or 'ambiguous/none'}",
                  (0, 70, 160)),
                 (f"raw region: {s.get('region_raw', -1) if s.get('region_raw', -1) > 0 else '-'}", (0, 0, 0)),
                 (f"registration ({stab_method}): {c['status']}", (0, 0, 0) if c["status"] in
                  ("stabilized", "reference") else (200, 0, 0))]
        crop = a[y0:y1, x0:x1]
        crop = cv2.resize(crop, (int(crop.shape[1] * 400 / crop.shape[0]), 400), interpolation=cv2.INTER_AREA)
        left = np.vstack([crop, _caption(crop.shape[1], lines)])

        # Right: reference view
        ref = c["ref"]
        b = (0.55 * cv2.cvtColor(frames[ref], cv2.COLOR_BGR2RGB)).astype(np.uint8)
        _cv_grid(b, geom, (255, 255, 255))
        rlines = [(f"REFERENCE VIEW (frame {ref}, segment {c['segment']})", (0, 0, 0))]
        if usable(c):
            Tinv = invert(c["T"]).astype(np.float32)
            for k, h in enumerate(hids):
                m = tmasks[h].get(t)
                if m is not None and m.any():
                    w = cv2.warpAffine((m & fov).astype(np.uint8), Tinv, fov.shape[::-1], flags=cv2.INTER_NEAREST)
                    cnts, _ = cv2.findContours(w, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(b, cnts, -1, TISSUE_RGB[k % 4], 2)
            if f"work_ref_x_{stab_method}" in s:
                trail.append((c["segment"], s[f"work_ref_x_{stab_method}"], s[f"work_ref_y_{stab_method}"],
                              s["near_label"]))
            for g, xr, yr, lab in trail:
                if g == c["segment"]:
                    col = (255, 230, 0) if "+" not in lab and lab not in ("none",) else (200, 200, 200)
                    cv2.circle(b, (int(xr), int(yr)), 4, col, -1)
            reg = s.get(f"region_stab_{stab_method}", -1)
            rlines.append((f"compensated region: {reg if reg > 0 else ('outside FOV' if reg == 0 else '-')}",
                           (0, 0, 0)))
            rlines.append((f"accumulated error {c['acc_err']:.1f}px", (0, 0, 0)))
        else:
            rlines.append(("UNSTABILIZED: registration unreliable", (200, 0, 0)))
        rlines.append(("dots: working locations (yellow = near one tissue, grey = several/none)", (90, 90, 90)))
        crop = b[y0:y1, x0:x1]
        crop = cv2.resize(crop, (int(crop.shape[1] * 400 / crop.shape[0]), 400), interpolation=cv2.INTER_AREA)
        right = np.vstack([crop, _caption(crop.shape[1], rlines)])
        comps.append(np.hstack([left, right]))
    h, w = comps[0].shape[:2]
    vw = cv2.VideoWriter(os.path.join(sdir, "overlay_and_stabilized.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for cimg in comps:
        vw.write(cv2.cvtColor(cimg, cv2.COLOR_RGB2BGR))
    vw.release()
    keys = list(range(0, len(comps), max(1, len(comps) // 8)))[:8]
    sheet = np.vstack([np.hstack([comps[k] for k in keys[i:i + 2]]) if len(keys[i:i + 2]) == 2
                       else np.hstack([comps[keys[i]], np.full_like(comps[keys[i]], 255)])
                       for i in range(0, len(keys), 2)])
    cv2.imwrite(os.path.join(sdir, "contact_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


# --------------------------------------------------------------------------
# report


def _f(v, fmt="{:.2f}"):
    return fmt.format(v) if isinstance(v, (int, float, np.floating)) and v == v else "-"


def report(results, cfg, video):
    L = ["# Multi-tissue camera compensation and nine-region footprints", "",
         f"Video: `{video}`. Registration is an image-plane affine approximation of camera "
         "motion, not a 3D pose. Dwell is proximity of the distal working contour, a proxy for "
         "likely TTI, not confirmed contact. Aligning frames within one clip does not give a "
         "shared anatomical coordinate system across patients or cases.", "",
         f"Near threshold tau = max({cfg.tau_min_px:g}px, {cfg.tau_width} x local tool width); "
         f"dominance needs >= {cfg.min_obs_s}s valid observation and a relative margin >= "
         f"{cfg.dominance_margin} in normalized dwell.", ""]
    for r in results:
        L += [f"## Sequence {r['sequence']}", "", f"Tissue tracks: {', '.join(r['hypotheses'])}" +
              (" (only one: tissue-selection comparison is not possible)" if len(r["hypotheses"]) < 2 else ""), ""]
        rr = registration_rows(r)
        L += ["### Registration (held-out tissue correspondences)", "",
              "| Method | Frames stabilized | Median per-pair held-out error (px) | "
              "Drift vs reference, median / max (px) | "
              "New references | Mean landmark centroid error (px) | Mean landmark IoU |",
              "|---|---|---|---|---|---|---|"]
        for m in r["methods"]:
            mr = [x for x in rr if x["method"] == m]
            errs = [x["heldout_err_px"] for x in mr if x["heldout_err_px"] == x["heldout_err_px"]]
            acc = [x["acc_err_px"] for x in mr if x["acc_err_px"] == x["acc_err_px"]
                   and x["chain_status"] in ("stabilized", "uncompensated")]
            lm = [x for x in r["landmark"] if x["method"] == m]
            stab = sum(1 for x in mr if x["chain_status"] in ("stabilized", "uncompensated"))
            L.append(f"| {m} | {stab}/{len(mr)} | "
                     f"{_f(np.median(errs)) if errs else '-'} | "
                     f"{(_f(np.median(acc)) + ' / ' + _f(max(acc))) if acc else '-'} | "
                     f"{sum(1 for x in mr if x['chain_status'].startswith('new_reference'))} | "
                     f"{_f(np.mean([x['centroid_err_px'] for x in lm])) if lm else '-'} | "
                     f"{_f(np.mean([x['iou_with_ref'] for x in lm])) if lm else '-'} |")
        dis = [p["disagreement_px"] for p in r["pairs"].values() if p["disagreement_px"] == p["disagreement_px"]]
        if dis:
            L += ["", f"Tissue-to-tissue motion disagreement (parallax / non-rigid): median "
                  f"{np.median(dis):.2f}px, max {max(dis):.2f}px; pairs above {cfg.parallax_px}px: "
                  f"{sum(1 for d in dis if d > cfg.parallax_px)}/{len(dis)}."]
        mot = r["motion"]
        if mot:
            mx = max(m_["max_disp_px"] for m_ in mot)
            L += ["", f"Camera motion (multi chain, grid anchors vs reference): max displacement "
                  f"{mx:.1f}px ({mx / pg_radius(r):.1%} of R), rotation up to "
                  f"{max(abs(m_['rotation_deg']) for m_ in mot):.1f} deg, scale "
                  f"{min(m_['scale'] for m_ in mot):.3f}-{max(m_['scale'] for m_ in mot):.3f}."
                  + (" **Camera motion is too small to evaluate stabilization meaningfully.**"
                     if mx < cfg.min_motion_frac * pg_radius(r) else "")]
        d = r["dwell"]
        L += ["", "### Dwell (proximity proxy)", "",
              "| Tissue | Valid observation (s) | Dwell near (s) | Share of valid time |", "|---|---|---|---|"]
        for h, st in d["tissues"].items():
            L.append(f"| {h} | {st['valid_s']:.2f} ({st['valid_frames']} frames) | {st['dwell_s']:.2f} | "
                     f"{_f(st['dwell_frac'], '{:.0%}')} |")
        n = len(r["samples"])
        amb = sum(1 for s in r["samples"] if "+" in s["near_label"])
        unrel = sum(1 for s in r["samples"] if s["tool_status"] in ("geometry_unreliable", "no_tip"))
        L += ["", "Threshold sensitivity (same distances, dwell recomputed; default "
              f"{cfg.tau_width} x width):", "",
              "| tau (x tool width) | " + " | ".join(f"{h} dwell / valid" for h in r["hypotheses"]) +
              " | near several | decision |", "|---|" + "---|" * (len(r["hypotheses"]) + 2)]
        for mult in (0.1, 0.25, 0.5, 0.75):
            alt = []
            for x in r["samples"]:
                y = dict(x)
                tau = max(cfg.tau_min_px, mult * x["tool_width_px"]) if x["tool_width_px"] == x["tool_width_px"] else float("nan")
                near = [h for h in r["hypotheses"] if x[f"valid_{h}"] and x[f"dist_{h}"] < tau]
                for h in r["hypotheses"]:
                    y[f"near_{h}"] = h in near
                y["near_label"] = "+".join(near) or "none"
                alt.append(y)
            ds = dwell_summary(alt, r["hypotheses"], r["dwell"]["t0"], r["dwell"]["t1"])
            L.append(f"| {mult} | " + " | ".join(f"{ds['tissues'][h]['dwell_s']:.2f}s / {ds['tissues'][h]['valid_s']:.2f}s"
                                                 for h in r["hypotheses"]) +
                     f" | {ds['ambiguous_frames']}/{n} | {(ds['dominant'] + ' ') if ds['dominant'] else ''}{ds['decision']} |")
        L += ["", f"Decision: **{d['decision']}**. Frames near several tissues at once: {amb}/{n} "
              f"({amb / n:.0%}); tool geometry unreliable: {unrel}/{n}; no tool mask: "
              f"{sum(1 for s in r['samples'] if s['tool_status'] == 'no_tool_mask')}/{n}.", ""]
        for m in ("global", "multi", "multi_direct"):
            fpm = r["footprints"][m]
            for g, seg in fpm["segments"].items():
                L += [f"### Footprint ({m} compensation, segment {g}, reference frame {seg['ref_frame']})", "",
                      f"{seg['n']} associated frames ({seg['duration_s']:.2f}s); "
                      f"{seg['outside_ref_fov']} outside the reference FOV; unstabilized associated frames "
                      f"(all segments): {fpm['unstabilized']}.", "",
                      "| | " + " | ".join(f"R{k}" for k in range(1, 10)) + " | max share | norm. entropy |",
                      "|---|" + "---|" * 11]
                for lab, key, conc in (("raw", "raw", seg["conc_raw"]), ("compensated", "stab", seg["conc_stab"])):
                    L.append(f"| {lab} | " + " | ".join(f"{v:.0%}" if v else "·" for v in seg[key]) +
                             f" | {_f(conc[0], '{:.0%}')} | {_f(conc[1])} |")
                cs = [x for x in r["samples"] if x.get(f"segment_{m}") == g and f"correction_px_{m}" in x
                      and x.get("region_raw", -1) != -1]
                if cs:
                    corr = [x[f"correction_px_{m}"] for x in cs]
                    bd = [x["boundary_dist_px"] for x in cs]
                    flips = sum(1 for x in cs if x["region_raw"] != x.get(f"region_stab_{m}"))
                    L += ["", f"Correction applied to the working point: median {np.median(corr):.1f}px, "
                          f"max {max(corr):.1f}px; distance to the nearest grid boundary: median "
                          f"{np.median(bd):.1f}px, min {min(bd):.1f}px; region changed by compensation in "
                          f"{flips} of the segment's {len(cs)} frames with a working location "
                          "(associated or not)."]
                L += ["", f"JSD raw vs compensated: {_f(seg['jsd_raw_vs_stab'])}; JSD first vs second half: "
                      f"raw {_f(seg.get('jsd_halves_raw', float('nan')))}, compensated "
                      f"{_f(seg.get('jsd_halves_stab', float('nan')))}; max accumulated registration "
                      f"error in these frames {_f(seg['acc_err_max'])}px.", ""]
    return "\n".join(L)


def pg_radius(r):
    return r["_R"]


def main(argv=None):
    global _CFG
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default="media/test_clip_2_15fps.mp4")
    p.add_argument("--sequences", nargs="+", default=["57:82", "207:217"])
    p.add_argument("--tissue-run", default="results/temporal_tracking_15fps/contour_gate",
                   help="temporal_tissue_tracking.py output holding propagated tissue masks")
    p.add_argument("--output", default="results/multi_tissue_footprints")
    p.add_argument("--stabilization", choices=("multi", "multi_direct", "global"), default="multi",
                   help="registration used for the main footprint figures (all are reported)")
    p.add_argument("--tau-width", type=float, default=0.5, help="near threshold, in tool widths")
    p.add_argument("--window-s", type=float, default=4.0)
    args = p.parse_args(argv)
    _CFG = FootprintConfig(tau_width=args.tau_width, window_s=args.window_s)

    analyze_clip = importlib.import_module("01_tool_mask").analyze_clip
    frames, fps, tool, tips, fov = analyze_clip(
        args.video, mask_cache=importlib.import_module("01_tool_mask").cache_path(args.video))
    cap = cv2.VideoCapture(args.video)
    timestamps = []
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    if len(timestamps) != len(frames) or not np.all(np.diff(timestamps) > 0):
        print("note: container timestamps unusable; using frame index / fps")
        timestamps = [i / fps for i in range(len(frames))]
    geom = pg.fit_fov_circle(fov)
    pcfg, tcfg = pg.PromptConfig(), ttt.TrackConfig()
    os.makedirs(args.output, exist_ok=True)
    figure_layout(os.path.join(args.output, "nine_region_layout.png"), frames[0], fov, geom)

    results = []
    for s in args.sequences:
        a, b = (int(v) for v in s.split(":"))
        if not (0 <= a < b < len(frames)):
            raise SystemExit(f"sequence {s} outside 0..{len(frames) - 1}")
        if a not in tool:
            raise SystemExit(f"frame {a} has no SAM3 tool mask; frame numbers index {args.video}")
        print(f"sequence {s}")
        r = run_sequence((a, b), frames, timestamps, tool, tips, fov, geom, args.tissue_run,
                         args.output, pcfg, tcfg, args.stabilization)
        r["_R"] = geom.radius
        results.append(r)
    md = report(results, _CFG, args.video)
    with open(os.path.join(args.output, "report.md"), "w") as f:
        f.write(md)
    with open(os.path.join(args.output, "config.json"), "w") as f:
        json.dump(asdict(_CFG), f, indent=1)
    print(md)


if __name__ == "__main__":
    main()
