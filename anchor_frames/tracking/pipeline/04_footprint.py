#!/usr/bin/env python
"""Step 4: camera motion from three tissue anchors, and the nine-region
tool-tip footprint, raw and camera-compensated.

    python 04_footprint.py media/test_clip_2_15fps.mp4 [--output results/footprints]

Reads step 1's cached tool masks, tips and intervals and runs step 2's tip
check. Tissues are segmented (tissue_regions: DINOv2 + depth + position
clustering, SAM2 grouping) only when anchors are chosen.

  anchors   every tissue of at least 2% of the view is scored over the next
            --lookahead-s, frame step by frame step as registration will use
            it (anchor_scores): Shi-Tomasi corners inside it (eroded, off the
            tool), forward-backward Lucas-Kanade to the next frame, and its
            own RANSAC affine, which carries the mask on:
              richness     corners, and the share of the tissue they cover
              stability    mean share of corners surviving a step
              deformation  how well its own affine explains their motion
                           (inlier ratio, residual): tissue being pushed or
                           pulled fits badly
              visibility   share of the tissue in view and off the tool,
                           less its dark or specular pixels
            Quality is the geometric mean of the four; a tissue passes with
            30 corners and its own affine fitting on half the steps. The
            anchors are the three passing tissues with the best mean quality
            x sqrt(spread),
            spread = area of the triangle of their centroids against an
            equilateral one inscribed at 0.5 R (choose_anchors). They need
            not be near the tool.
  camera    for every frame pair t -> t+1, with or without a tool: Shi-Tomasi
            + LK correspondences in each anchor, and one affine T_{t->t+1}
            fitted by RANSAC on equal, spatially balanced samples of the
            anchors, dropping an anchor that disagrees with the others
            (multi_tissue_footprint.register_pair; spatial blocks held out of
            every fit measure its error). SAM2 video follows each anchor
            (A_t -> A_{t+1}) from the frame it is chosen on, so its mask
            stays on its anatomy through zoom, parallax and deformation; one
            unusable for --lost-s (its own fit fails, SAM2 loses it, or less
            than 2% of the view is left off the tool) is replaced from a new
            segmentation, and the reference stays. T_{ref->t} is chained from
            the clip's reference frame. Where the reference's anchors can
            still be followed straight to t (LK started where the chain puts
            them), that direct fit measures the chain's drift, and replaces
            the chain when it is better. Past 5% of R of drift, SIFT matches
            against the reference frame (inside the reference's anchors still
            followed, else the whole view) re-link the camera to it. A failed
            pair is bridged over up to 5 frames (left unstabilized); after
            that, or when the SIFT re-link fails, a new reference starts: a
            new segment, never pooled with the others (register_clip). It
            keeps the anchors that are still trackable (SAM2 sees them, their
            own affine fits on to the next frame); only if none is left are
            anchors chosen afresh. Whenever anchors are kept -- at a new
            reference, after a tool switch, after one is lost -- fresh ones
            top them up to three at once, so that there are always three.
            Only the frames of step 1's tool intervals are registered.
  moves     the endoscope pushed in or pulled out (zoom rate = log-scale of
            the camera fit summed over 0.5 s, above 0.25 ~ 28%) breaks the
            chain with parallax. Before such a move the anchors and their
            reference are saved (the last 3 states, plus the reference). Once
            it has passed, if a restart left the chain elsewhere, SAM2
            re-finds the saved anchors, SIFT re-links the camera to them, and
            if each old mask, moved by that link, overlaps its re-found mask
            (IoU >= 0.5, for 2 anchors) the chain goes back to that state:
            its reference, segment and anchors, topped up to three.
  switches  when a tool leaves and the next one enters, the endoscope is
            pulled out and put back: LK cannot follow. The anchors' masks on
            3 frames before the exit become SAM2 video's conditioning
            memories, which it always attends to, and SAM2 propagates them
            through the gap, holding on to them while the tool is out (they
            stay drawn wherever SAM2 sees them): it re-finds the same anatomy
            after re-entry (object score > 0). SIFT matches inside each re-found anchor,
            against the same anchor before the exit, give one shared RANSAC
            affine across the jump (checked on held-out matches), and the
            chain goes on in the same reference (sam2_reacquire,
            match_anchors). If that fails, the re-found anchors start a new
            reference; if SAM2 re-finds none, anchors are chosen afresh.
  footprint every frame whose step-1 tip passes step 2's tip check gives the
            tip's region in camera coordinates (raw) and, mapped by
            T_{ref->t}^-1, in the reference view (stabilized; 0 = outside it,
            counted, never clipped). Both footprints use the same frames:
            those with a transform in the main reference segment. Dwell is
            time-weighted, in seconds per region, for the clip and per tool
            interval (tip_samples, footprints).

Outputs in <output>/<clip>/ (default results/footprints_v2.3): samples.csv (per frame), registration.csv (per
frame pair), anchors.csv (every tissue scored at every anchor choice),
footprint.json, report.md, config.json, footprint.png (raw vs stabilized
donuts), anchors_frame_<t>.png (each anchor choice: anchors in colour, other
tissues outlined grey, the tool grey) and stabilized.mp4 (camera view with
anchors and tip | reference view with the tip's trail). Pictures and video
carry no text. T is an image-plane approximation of camera motion, not a 3D
pose. Needs a GPU for the segmentations.

Like 01-03, load it with importlib.import_module("04_footprint").
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _project import ROOT  # noqa: E402  project root; puts every code folder on sys.path
import argparse
import contextlib
import importlib
import itertools
import json
import math
import os
import shutil
import tempfile
import types
from dataclasses import asdict, dataclass

import cv2
import numpy as np

import auto_tissue_segmentation as ats
import multi_tissue_footprint as mtf
import prompt_geometry as pg
import temporal_tissue_tracking as tracking
import tissue_regions

tool_mask = importlib.import_module("01_tool_mask")

FOOTPRINT_DIR = os.path.join(ROOT, "results",
                             "footprints_v2.3")
ANCHOR_BGR = [(0, 215, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 255, 0),
              (255, 128, 128), (128, 0, 255), (0, 255, 128)]
TOOL_BGR = (200, 200, 200)
TIP_BGR = (0, 0, 255)
TRAIL_BGR = (0, 255, 255)
NAN = float("nan")
# LK from a predicted position only corrects drift (at most max_drift_frac x
# R): one pyramid level reaches ~25 px. More levels start from images too
# coarse to keep a good prediction and can walk away from it.
GUIDED_LK = dict(mtf.LK, maxLevel=1)


@dataclass
class AnchorConfig:
    n_anchors: int = 3
    min_area_frac: float = 0.02     # tissues smaller than this share of the view are not scored
    lookahead_s: float = 1.0        # anchors are scored over this long
    rich_corners: int = 100         # corners for full richness
    residual_px: float = 3.0        # own-affine residual at which deformation scores 0
    min_corners: int = 30           # gates: corners, and its own affine fits on this
    min_fit_rate: float = 0.5       # share of look-ahead frame steps
    bad_frame_survival: float = 0.05  # fewer tracks surviving one step: a bad frame, bridged
    spread_radius: float = 0.5      # spread 1 = equilateral triangle inscribed at this x R
    top_k: int = 8                  # anchor sets are searched among this many best tissues
    lost_s: float = 0.5             # an anchor unusable this long is replaced
    refill_s: float = 2.0           # with fewer anchors than wanted, look for more this often
    min_visible: float = 0.3        # share of an anchor still in view and off the tool
    max_overlap: float = 0.3        # a new anchor may overlap a kept one this much (IoU)
    bridge_max: int = 5             # a failed pair is bridged over at most this many frames
    max_drift_frac: float = 0.05    # drift (x R) that ends a reference segment
    # tool switches: SAM2 re-finds the anchors, SIFT re-links the camera
    cond_frames: int = 3            # anchor masks from this many frames before the exit ...
    cond_step_s: float = 0.33       # ... this far apart become SAM2's conditioning memories
    reacquire_s: float = 2.0        # look for the re-found anchors this long after re-entry
    sift_ratio: float = 0.75        # Lowe's ratio test for SIFT matches
    # camera pushed in / pulled out: a zoom this fast is a move; afterwards
    # the anchors saved before it are re-found and gone back to if they fit
    move_window_s: float = 0.5      # zoom rate = summed log-scale over this long
    move_tau: float = 0.25          # |zoom rate| above this starts a move (~28% per window)
    return_iou: float = 0.5         # re-found vs old mask, moved by the re-link
    max_states: int = 3             # anchor states saved before moves (plus the reference)
    seed: int = 0


# --------------------------------------------------------------------------
# anchors


def _warp(mask, M, shape):
    h, w = shape
    return cv2.warpAffine(mask.astype(np.uint8), np.asarray(M, np.float32), (w, h),
                          flags=cv2.INTER_NEAREST).astype(bool)


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    return (float(xs.mean()), float(ys.mean())) if xs.size else (NAN, NAN)


def _follow(g0, g1, pts, guess, exclude1, fov):
    """LK g0 -> g1 for pts started from `guess` (predicted positions in g1),
    with multi_tissue_footprint.track_features' checks (forward-backward
    error, lands in the view and off the tool). Returns (ok, new positions)."""
    if not len(pts):
        return np.zeros(0, bool), pts
    p0 = pts.reshape(-1, 1, 2).astype(np.float32)
    init = guess.reshape(-1, 1, 2).astype(np.float32)
    p1, ok1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, init.copy(),
                                          flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **GUIDED_LK)
    pb, ok2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, p0.copy(),
                                          flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **GUIDED_LK)
    dst, back = p1.reshape(-1, 2), pb.reshape(-1, 2)
    h, w = g0.shape
    xy = np.rint(dst).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    valid = np.zeros(len(pts), bool)
    valid[inside] = fov[xy[inside, 1], xy[inside, 0]] & ~exclude1[xy[inside, 1], xy[inside, 0]]
    fb = np.linalg.norm(back - pts.reshape(-1, 2), axis=1)
    ok = (ok1.ravel() > 0) & (ok2.ravel() > 0) & valid & (fb <= mtf._CFG.fb_error_px)
    return ok, dst


def anchor_scores(gray, frames, t0, t1, tissues, tool, fov, cfg):
    """Each tissue {name: mask on frame t0} scored as an anchor over frames
    t0..t1, step by step as registration will use it: at every frame step
    its corners are found again, followed with LK and fitted with its own
    RANSAC affine, which also carries the mask on. richness (from frame t0),
    stability (mean share of corners surviving a step), deformation (mean
    inlier ratio x residual score), visibility (mean share in view and off
    the tool, less dark/specular pixels), each 0..1; `quality` = their
    geometric mean; `passes` = big enough, enough corners, its own affine
    fits on at least cfg.min_fit_rate of the steps. A step where nearly all
    corners fail at once (blur, a blank frame) is bridged, as registration
    bridges it. Tracks are not chained across steps: on endoscopy a few
    percent survive a second."""
    mc = mtf._CFG
    inner = pg.erode(fov, 5)
    excl = {t: (pg.dilate(tool[t], mc.tool_margin_px) if tool.get(t) is not None
                else np.zeros_like(fov)) for t in range(t0, t1 + 1)}
    pq = pg.pixel_quality_masks(frames[t0], fov, pg.PromptConfig())
    poor = pq["dark"] | pq["specular"]
    min_area = cfg.min_area_frac * fov.sum()
    out = {}
    for name, mask in tissues.items():
        area = int(mask.sum())
        region = pg.erode(mask, mc.erode_px) & ~excl[t0] & inner
        pts = cv2.goodFeaturesToTrack(gray[t0], maxCorners=mc.max_corners, qualityLevel=mc.quality,
                                      minDistance=mc.min_distance,
                                      mask=region.astype(np.uint8) * 255, blockSize=7)
        corners = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2), np.float32)
        n = len(corners)
        richness = min(1.0, n / cfg.rich_corners) * mtf.coverage(corners, mask) if n else 0.0
        vis = [float((mask & fov & ~excl[t0]).sum() / area) if area else 0.0]
        steps, cur, base = [], mask, t0
        for t in range(t0 + 1, t1 + 1):
            src, dst, det = mtf.track_features(gray[base], gray[t],
                                               pg.erode(cur, mc.erode_px) & ~excl[base] & inner,
                                               excl[t], fov)
            surv = len(src) / det if det else 0.0
            if det and surv < cfg.bad_frame_survival and t - base <= cfg.bridge_max:
                continue
            M, _, info = mtf.fit_affine(src, dst)
            if M is not None:
                cur = _warp(cur, M, fov.shape)
            steps.append((surv, M is not None, info["inlier_ratio"], info["reproj_px"]))
            vis.append(min(1.0, float((cur & fov & ~excl[t]).sum() / area)) if area else 0.0)
            base = t
        if steps:
            stability = float(np.mean([s[0] for s in steps]))
            fit_rate = float(np.mean([s[1] for s in steps]))
            fits = [(r, e) for _, _, r, e in steps if r == r and e == e]
            deformation = (float(np.mean([r * (1.0 - min(1.0, e / cfg.residual_px)) for r, e in fits]))
                           if fits else 0.0)
            ratio = float(np.median([r for r, _ in fits])) if fits else NAN
            resid = float(np.median([e for _, e in fits])) if fits else NAN
        else:                                           # no look-ahead (last frame)
            stability, fit_rate, deformation, ratio, resid = 1.0, 1.0, 1.0, NAN, NAN
        visibility = float(np.mean(vis)) * (1.0 - float(poor[mask].mean()) if area else 0.0)
        quality = (richness * stability * deformation * visibility) ** 0.25
        out[name] = {"area_px": area, "centroid": _centroid(mask), "corners": n,
                     "richness": richness, "stability": stability, "fit_rate": fit_rate,
                     "inlier_ratio": ratio, "residual_px": resid, "deformation": deformation,
                     "visibility": visibility, "quality": quality,
                     "passes": bool(area >= min_area and n >= cfg.min_corners
                                    and fit_rate >= cfg.min_fit_rate)}
    return out


def spread(points, R, cfg):
    """How spread out the anchors are: 1 = an equilateral triangle inscribed
    at cfg.spread_radius x R or more (for two, its side; one is always 1)."""
    r = cfg.spread_radius * R
    if len(points) >= 3:
        (x1, y1), (x2, y2), (x3, y3) = points[:3]
        area = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) / 2
        return min(1.0, area / (3 * math.sqrt(3) / 4 * r * r))
    if len(points) == 2:
        return min(1.0, math.dist(*points) / (math.sqrt(3) * r))
    return 1.0


def set_score(names, scores, R, cfg):
    return (float(np.mean([scores[k]["quality"] for k in names]))
            * math.sqrt(spread([scores[k]["centroid"] for k in names], R, cfg)))


def choose_anchors(scores, R, cfg, keep=None):
    """Names of the anchors: kept ones ({name: {"quality", "centroid"}}),
    then of the tissues passing the gates the set that, with them, makes
    cfg.n_anchors (fewer if fewer pass) with the best mean quality x
    sqrt(spread), searched among the cfg.top_k best."""
    keep = keep or {}
    pool = sorted((k for k, s in scores.items() if s["passes"] and k not in keep),
                  key=lambda k: -scores[k]["quality"])[:cfg.top_k]
    need = cfg.n_anchors - len(keep)
    if need <= 0 or not pool:
        return list(keep)
    every = {**scores, **keep}
    best = max(itertools.combinations(pool, min(need, len(pool))),
               key=lambda c: set_score(list(keep) + list(c), every, R, cfg))
    return list(keep) + list(best)


# --------------------------------------------------------------------------
# camera motion


def direct_correspondences(g_ref, g_t, anchors_ref, tool_ref, tool_t, fov, T_guess, rng):
    """Corners of the reference frame's anchors followed straight to frame t,
    LK started where the chained T_{ref->t} puts them. Unguided LK over the
    whole camera move (multi_tissue_footprint.direct_correspondences) locks
    onto wrong matches that pass the forward-backward check once the view
    has moved some 15 px; guided, it only has to correct the drift. Returns
    {anchor: (src, dst, held-out mask)}."""
    mc = mtf._CFG
    ex0 = pg.dilate(tool_ref, mc.tool_margin_px) if tool_ref is not None else np.zeros_like(fov)
    ex1 = pg.dilate(tool_t, mc.tool_margin_px) if tool_t is not None else np.zeros_like(fov)
    inner = pg.erode(fov, 5)
    out = {}
    for k, m in anchors_ref.items():
        region = pg.erode(m, mc.erode_px) & ~ex0 & inner
        pts = cv2.goodFeaturesToTrack(g_ref, maxCorners=mc.max_corners, qualityLevel=mc.quality,
                                      minDistance=mc.min_distance,
                                      mask=region.astype(np.uint8) * 255, blockSize=7)
        src = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2), np.float32)
        ok, dst = _follow(g_ref, g_t, src, mtf.apply(T_guess, src), ex1, fov)
        src, dst = src[ok], dst[ok]
        out[k] = (src, dst, mtf.split_holdout(src, rng))
    return out


def direct_fit(corr, seed):
    """Shared affine ref -> t from multi_tissue_footprint.direct_correspondences,
    as its build_direct_chain fits it: (M or None, held-out error)."""
    fit_src, fit_dst, ho = {}, {}, {}
    for k, (src, dst, hold) in corr.items():
        M, inl, _ = mtf.fit_affine(src[~hold], dst[~hold])
        if M is not None:
            fit_src[k], fit_dst[k] = src[~hold][inl], dst[~hold][inl]
        ho[k] = (src[hold], dst[hold])
    M, _, _ = mtf.fit_multi(fit_src, fit_dst, np.random.default_rng(seed))
    return M, mtf.heldout_error(M, ho)[0]


def _row(T, ref, segment, status, acc=NAN, measured=False, source="", anchors=None, bridged=0):
    anchors = anchors or {}
    return {"T": T, "ref": ref, "segment": segment, "status": status, "acc_err": acc,
            "measured": measured, "source": source, "bridged": bridged,
            "anchors": " ".join(anchors),
            "contours": {k: cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                             cv2.CHAIN_APPROX_SIMPLE)[0]
                         for k, m in anchors.items()}}


def _pair_record(g, t, p, err):
    M = p["methods"]["multi"]
    tr, rot, sc = mtf.decompose(M) if M is not None else (NAN, NAN, NAN)
    return {"pair": f"{g}->{t}", "from": g, "to": t, "anchors": " ".join(p["per_tissue"]),
            "used": " ".join(p["multi_tissues"]), "rejected": " ".join(p["multi_rejected"]),
            "inliers": " ".join(f"{k}:{v['inliers']}" for k, v in p["per_tissue"].items()),
            "heldout_err_anchors_px": err["multi"], "heldout_err_global_px": err["global"],
            "heldout_err_none_px": err["none"], "anchor_disagreement_px": p["disagreement_px"],
            "translation_px": tr, "rotation_deg": rot, "scale": sc}


def match_anchors(g0, g1, masks0, masks1, tool0, tool1, fov, cfg, rng):
    """SIFT matches of each anchor with itself between two frames far apart
    (across a tool switch, where LK cannot follow the camera): keypoints
    inside the anchor's mask on each frame (eroded, off the tool), Lowe's
    ratio test. Returns {anchor: (src, dst, held-out mask)}, as
    direct_correspondences does."""
    mc = mtf._CFG
    ex0 = pg.dilate(tool0, mc.tool_margin_px) if tool0 is not None else np.zeros_like(fov)
    ex1 = pg.dilate(tool1, mc.tool_margin_px) if tool1 is not None else np.zeros_like(fov)
    inner = pg.erode(fov, 5)
    sift, bf = cv2.SIFT_create(), cv2.BFMatcher(cv2.NORM_L2)
    out = {}
    for k in masks0:
        if k not in masks1:
            continue
        kp0, d0 = sift.detectAndCompute(
            g0, (pg.erode(masks0[k], mc.erode_px) & ~ex0 & inner).astype(np.uint8) * 255)
        kp1, d1 = sift.detectAndCompute(
            g1, (pg.erode(masks1[k], mc.erode_px) & ~ex1 & inner).astype(np.uint8) * 255)
        good = []
        if d0 is not None and d1 is not None and len(kp0) >= 2 and len(kp1) >= 2:
            good = [m for m, m2 in (p for p in bf.knnMatch(d0, d1, k=2) if len(p) == 2)
                    if m.distance < cfg.sift_ratio * m2.distance]
        src = np.float32([kp0[m.queryIdx].pt for m in good]).reshape(-1, 2)
        dst = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 2)
        out[k] = (src, dst, mtf.split_holdout(src, rng))
    return out


def sam2_reacquire(vpred, frames, cond, last, workdir):
    """SAM2 video propagation of the anchors: follows them from the frame
    they are chosen on, and re-finds them after a tool switch.

    Each anchor's mask on every conditioning frame of `cond` {t: {name:
    mask}} is added as a prompt, so SAM2 keeps them all as conditioning
    memories -- always attended, unlike the few latest frames it otherwise
    remembers -- and can re-detect that anatomy when the endoscope comes
    back. Propagates from the earliest conditioning frame to `last`, written
    like temporal_tissue_tracking.propagate. Returns ({name: {t: mask}},
    {name: {t: object-score logit}})."""
    first = min(cond)
    names = sorted({k for masks in cond.values() for k in masks})
    fdir = tempfile.mkdtemp(prefix="frames_", dir=workdir)
    try:
        for i, t in enumerate(range(first, last + 1)):
            cv2.imwrite(os.path.join(fdir, f"{i}.jpg"), frames[t], [cv2.IMWRITE_JPEG_QUALITY, 95])
        state = vpred.init_state(video_path=fdir, offload_video_to_cpu=True)
        for t in sorted(cond):
            for k, m in cond[t].items():
                vpred.add_new_mask(state, frame_idx=t - first, obj_id=names.index(k) + 1, mask=m)
        masks = {k: {} for k in names}
        logits = {k: {} for k in names}
        for fi, obj_ids, res in vpred.propagate_in_video(state):
            for j, oid in enumerate(obj_ids):
                k = names[oid - 1]
                masks[k][first + fi] = (res[j, 0] > 0).cpu().numpy()
                out = state["output_dict_per_obj"][j]
                o = (out["cond_frame_outputs"].get(fi) or out["non_cond_frame_outputs"].get(fi))
                logits[k][first + fi] = (float(o["object_score_logits"].float().item())
                                         if o is not None else NAN)
        vpred.reset_state(state)
    finally:
        shutil.rmtree(fdir, ignore_errors=True)
    return masks, logits


def register_clip(gray, frames, tool, fov, R, fps, segment, cfg, spans=None, reacquire=None,
                  track=None):
    """T_{ref->t} for the frames of the tool intervals `spans` [(start, end)]
    (default the whole clip) from three anchors (module docstring).

    gray, frames: per-frame lists; segment(t) -> ({name: tissue mask}, seg
    for pictures or None); reacquire(cond {t: {name: mask}}, last) ->
    ({name: {t: mask}}, {name: {t: logit}}): SAM2 propagation from the
    earliest conditioning frame (sam2_reacquire), used across tool
    switches, or None; track(cond, last), the same, follows the anchors
    frame by frame from wherever they are chosen -- without it they move on
    with their own affine. Frames between intervals are not registered ("no
    tool"). Returns (rows {t: row}, pair records, anchor choice events)."""
    n = len(gray)
    spans = spans or [(0, n - 1)]
    look_n = max(1, int(round(cfg.lookahead_s * fps)))
    lost_n = max(1, int(round(cfg.lost_s * fps)))
    refill_n = max(1, int(round(cfg.refill_s * fps)))
    cond_n = max(1, int(round(cfg.cond_step_s * fps)))
    find_n = max(1, int(round(cfg.reacquire_s * fps)))
    max_drift = cfg.max_drift_frac * R
    min_area = cfg.min_area_frac * fov.sum()
    rng = np.random.default_rng(cfg.seed)
    rows = {t: _row(None, None, -1, "no tool") for t in range(n)}
    pairs, events, quality = [], [], {}
    segments = [0]
    move_n = max(1, int(round(cfg.move_window_s * fps)))
    zoom = {}                                   # frame -> log scale per frame of its pair fit
    mv = types.SimpleNamespace(on=False, start=None, peak=0.0, quiet=0, states=[])

    def select(t, keep=None, reason="reference"):
        tissues, seg = segment(t)
        keep = keep or {}
        tissues = {k: m for k, m in tissues.items()
                   if all(mtf.ats_iou(m, km) <= cfg.max_overlap for km in keep.values())}
        scores = anchor_scores(gray, frames, t, min(t + look_n, n - 1), tissues, tool, fov, cfg)
        kept = {k: {"quality": quality[k], "centroid": _centroid(m)} for k, m in keep.items()}
        new = [k for k in choose_anchors(scores, R, cfg, kept) if k not in kept]
        for k in new:
            quality[k] = scores[k]["quality"]
        events.append({"frame": t, "reason": reason, "scores": scores, "chosen": new,
                       "kept_masks": dict(keep), "tissues": tissues, "seg": seg, "used": True})
        return {k: tissues[k] for k in new}

    def follow(ch, t, end):
        """SAM2 video follows ch's anchors from their masks on frame t to end."""
        if track is not None:
            ch.tmasks, ch.tlogits = track({t: dict(ch.anchors)}, end)

    def masks_at(ch, u):
        """ch's anchors on frame u as SAM2 follows them."""
        return {k: ch.tmasks[k][u] & fov for k in ch.anchors if u in ch.tmasks.get(k, {})}

    def new_chain(t, anchors, end, followed=None):
        """A new reference segment at frame t with these anchors; `followed`
        (masks, logits): SAM2 already follows them, else it starts here."""
        rows[t] = _row(mtf.IDENTITY.copy(), t, segments[0], "reference", 0.0, True, "reference",
                       anchors)
        segments[0] += 1
        ch = types.SimpleNamespace(
            ref=t, seg=segments[0] - 1, g=t, T=mtf.IDENTITY.copy(), acc=0.0, anchors=dict(anchors),
            area0={k: int(m.sum()) for k, m in anchors.items()}, bad={k: 0 for k in anchors},
            ref_anchors={k: m.copy() for k, m in anchors.items()}, last_select=t,
            history=[(t, dict(anchors))], tmasks={}, tlogits={})
        if followed is None:
            follow(ch, t, end)
        else:
            ch.tmasks, ch.tlogits = followed
        return ch

    def off_tool(t):
        return ~pg.dilate(tool[t], mtf._CFG.tool_margin_px) if tool.get(t) is not None \
            else np.ones_like(fov)

    def seen(masks, logits, u):
        """The anchors SAM2 sees on frame u, from one of its runs."""
        return {k: masks[k][u] & fov for k in masks
                if u in masks[k] and logits[k].get(u, NAN) > 0 and masks[k][u].any()}

    def top_up(ch, t, end, reason):
        """Fresh anchors on frame t that bring ch back to cfg.n_anchors, next
        to the ones it keeps; SAM2 then follows them all from t. True if any
        were added."""
        if len(ch.anchors) >= cfg.n_anchors:
            return False
        new = select(t, dict(ch.anchors), reason)
        ch.last_select = t
        if not new:
            return False
        ch.anchors = {**ch.anchors, **new}
        ch.area0.update({k: int(m.sum()) for k, m in new.items()})
        ch.bad.update({k: 0 for k in new})
        if t == ch.ref:
            ch.ref_anchors.update({k: m.copy() for k, m in new.items()})
        r = _row(None, None, -1, "", anchors=ch.anchors)
        rows[t].update(anchors=r["anchors"], contours=r["contours"])
        follow(ch, t, end)
        return True

    def hold(ch, t, end):
        """A new reference at frame t that keeps those of ch's anchors that
        are still trackable -- SAM2 sees them (big enough off the tool), not
        counting as lost, and their own affine fits from t to t+1 -- topped up
        with fresh ones to cfg.n_anchors. None without SAM2 or with none
        left, and anchors are chosen afresh."""
        if track is None:
            return None
        held = {k: m for k, m in seen(ch.tmasks, ch.tlogits, t).items()
                if k in ch.anchors and ch.bad.get(k, 0) < lost_n
                and (m & off_tool(t)).sum() >= min_area}
        if held and t + 1 <= end:
            p = mtf.register_pair(t, gray[t], gray[t + 1], held, tool.get(t), tool.get(t + 1),
                                  fov, rng)
            held = {k: m for k, m in held.items() if p["per_tissue"][k]["M"] is not None}
        if not held:
            return None
        events.append({"frame": t, "reason": "kept, new reference", "scores": {},
                       "chosen": list(held), "kept_masks": {}, "tissues": held, "seg": None,
                       "used": True})
        ch = new_chain(t, held, end, ({k: ch.tmasks[k] for k in held},
                                      {k: ch.tlogits[k] for k in held}))
        top_up(ch, t, end, "top up")
        return ch

    def relink_to_reference(ch, t, now):
        """T_{ref->t} from SIFT matches against the reference frame, when the
        chain has drifted: inside the reference's anchors still followed at t,
        else over the whole view off the tool. (M, held-out error) or (None,
        nan)."""
        common = [k for k in ch.ref_anchors if k in now and now[k].sum() >= min_area]
        tries = ([({k: ch.ref_anchors[k] for k in common}, {k: now[k] for k in common})]
                 if common else []) + [({"view": fov}, {"view": fov})]
        for m0, m1 in tries:
            corr = match_anchors(gray[ch.ref], gray[t], m0, m1, tool.get(ch.ref), tool.get(t),
                                 fov, cfg, np.random.default_rng(cfg.seed + 15485863 * t))
            M, err = direct_fit(corr, cfg.seed + t)
            if M is not None and err == err and err <= max_drift:
                return M, err
        return None, NAN

    def start_reference(t0, end):
        """A chain at the first frame of t0..end (tried every lost_n frames)
        that gives any anchors; missing ones are added later (refill)."""
        for t in range(t0, end + 1, lost_n):
            anchors = select(t)
            if anchors:
                return new_chain(t, anchors, end)
            events[-1]["used"] = False
            for u in range(t, min(t + lost_n, end + 1)):
                rows[u] = _row(None, None, -1, "no reference")
        return None

    def refind(cond, g, T_g, acc_g, masks_g, r, last, what, shape=False):
        """SAM2 re-finds the anchors of `cond` (its memory of them, frames up
        to g) on frames r..last; SIFT inside each re-found anchor re-links the
        camera to frame g. With `shape`, each old mask moved by that link must
        also overlap its re-found mask (IoU >= cfg.return_iou) for at least
        min(2, n) anchors. Returns (masks, logits, hit, first): hit = (t,
        found, M, acc) for the first frame that passes, first = (t, found) for
        the first with anchors re-found."""
        masks, logits = reacquire(cond, last)
        need = min(2, len(masks_g))
        first = None
        for t in range(r, last + 1):
            found = {k: masks[k][t] & fov for k in masks
                     if t in masks[k] and logits[k].get(t, NAN) > 0
                     and (masks[k][t] & fov).sum() >= min_area}
            if len(found) < need:
                continue
            first = first or (t, found)
            corr = match_anchors(gray[g], gray[t], {k: masks_g[k] for k in found}, found,
                                 tool.get(g), tool.get(t), fov, cfg,
                                 np.random.default_rng(cfg.seed + 104729 * t))
            M, err = direct_fit(corr, cfg.seed + t)
            acc = math.sqrt(acc_g ** 2 + err ** 2) if err == err else NAN
            ok = M is not None and acc == acc and err <= max_drift and acc <= max_drift
            ious = {}
            if ok and shape:
                ious = {k: mtf.ats_iou(_warp(masks_g[k], M, fov.shape) & fov, found[k])
                        for k in found}
                ok = sum(v >= cfg.return_iou for v in ious.values()) >= need
            tr, rot, sc = mtf.decompose(M) if M is not None else (NAN, NAN, NAN)
            pairs.append({"pair": f"{g}->{t}", "from": g, "to": t, "anchors": " ".join(found),
                          "inliers": " ".join(f"{k}:{len(v[0])}" for k, v in corr.items()),
                          "heldout_err_anchors_px": err, "translation_px": tr,
                          "rotation_deg": rot, "scale": sc, "chain_err_px": acc,
                          "transform": "sift",
                          "ious": " ".join(f"{k}:{v:.2f}" for k, v in ious.items()),
                          "status": (f"{what[0]}" if ok else f"{what[1]}")})
            if ok:
                return masks, logits, (t, found, M, acc), first
        return masks, logits, None, first

    def save_state(ch, t):
        """Before a camera move: ch's anchors at the last frame k of its
        history before the zoom rose (t - move_n), with T_{ref->k}, and its
        reference frame; newest first, at most cfg.max_states + 1."""
        ks = [u for u, _ in ch.history if u <= t - move_n and rows[u]["T"] is not None
              and rows[u]["segment"] == ch.seg] or [ch.g]
        k = max(ks)
        at = dict(ch.history).get(k, ch.anchors)
        cond = {u: {n: m for n, m in a.items() if n in at} for u, a in ch.history
                if u <= k and (k - u) % cond_n == 0 and k - u < cond_n * cfg.cond_frames}
        cond = {u: a for u, a in cond.items() if a} or {k: dict(at)}
        state = dict(k=k, ref=ch.ref, seg=ch.seg, T=rows[k]["T"], acc=rows[k]["acc_err"],
                     anchors=dict(at), cond=cond, ref_anchors=dict(ch.ref_anchors))
        reference = dict(k=ch.ref, ref=ch.ref, seg=ch.seg, T=mtf.IDENTITY.copy(), acc=0.0,
                         anchors=dict(ch.ref_anchors), cond={ch.ref: dict(ch.ref_anchors)},
                         ref_anchors=dict(ch.ref_anchors))
        mv.states = [state] + [s for s in mv.states if s["k"] != k]
        if not any(s["k"] == ch.ref for s in mv.states):
            mv.states.append(reference)
        mv.states = mv.states[:cfg.max_states + 1]

    def sense(ch, t, rate, failed):
        """The camera-move detector at frame t (zoom rate, a failed pair).
        True when a move has just passed."""
        if not mv.on:
            if abs(rate) > cfg.move_tau:
                mv.on, mv.start, mv.peak, mv.quiet = True, t, rate, 0
                save_state(ch, t)
            return False
        if abs(rate) > abs(mv.peak):
            mv.peak = rate
        if failed or abs(rate) >= cfg.move_tau / 2:
            mv.quiet = 0
            return False
        mv.quiet += 1
        if mv.quiet < move_n:
            return False
        mv.on = False
        way = "in" if mv.peak > 0 else "out"
        events.append({"frame": mv.start, "reason": f"camera move {way} {mv.start}-{t}",
                       "move": (mv.start, t, way), "scores": {}, "chosen": [], "kept_masks": {},
                       "tissues": {}, "seg": None, "used": False})
        return True

    def go_back(ch, s, end):
        """After a camera move (passed at frame s): if a restart left ch in
        another segment, try the saved states, newest first. One whose anchors
        SAM2 re-finds, SIFT re-links and whose masks fit (refind with the
        shape check) becomes ch again -- its reference, segment and anchors,
        topped up to three. Returns the frame gone back at, or None."""
        if reacquire is None:
            return None
        for st in mv.states:
            if st["seg"] == ch.seg:
                continue
            masks, logits, hit, _ = refind(st["cond"], st["k"], st["T"], st["acc"],
                                           st["anchors"], s, min(end, s + find_n),
                                           ("returned after camera move", "return failed"),
                                           shape=True)
            if hit is None:
                continue
            t, found, M, acc = hit
            for u in range(s + 1, t):
                rows[u] = _row(None, st["ref"], st["seg"], "unstabilized (returning after move)",
                               anchors=seen(masks, logits, u))
            T = mtf.compose(M, st["T"])
            ch.ref, ch.seg, ch.T, ch.acc, ch.g = st["ref"], st["seg"], T, acc, t
            ch.ref_anchors = dict(st["ref_anchors"])
            ch.anchors, ch.last_select = dict(found), t
            ch.area0 = {k: int(m.sum()) for k, m in found.items()}
            ch.bad = {k: 0 for k in found}
            ch.history = [(t, {k: m.copy() for k, m in found.items()})]
            rows[t] = _row(T, ch.ref, ch.seg, "stabilized", acc, False,
                           "returned after camera move", found, t - st["k"] - 1)
            events.append({"frame": t, "reason": f"returned to frame {st['k']} after camera move",
                           "scores": {}, "chosen": list(found), "kept_masks": {},
                           "tissues": found, "seg": None, "used": True})
            if not top_up(ch, t, end, "top up after camera move"):
                follow(ch, t, end)
            return t
        return None

    def advance(ch, t, end):
        """Register frames t..end onto chain ch. Returns the frame a new
        reference has to start at, or None at the end."""
        while t <= end:
            g = ch.g
            p = mtf.register_pair(g, gray[g], gray[t], ch.anchors, tool.get(g), tool.get(t), fov,
                                  rng)
            err = {m: mtf.heldout_error(p["methods"][m], p["heldout"])[0]
                   for m in ("none", "global", "multi")}
            M, e = p["methods"]["multi"], err["multi"]
            rec = _pair_record(g, t, p, err)
            pairs.append(rec)
            # zoom rate: log-scale per frame of the anchors' fit (else the
            # whole view's), summed over the last move window
            Ms = M if M is not None and e == e else p["methods"].get("global")
            if Ms is not None:
                for u in range(g + 1, t + 1):
                    zoom[u] = math.log(max(mtf.decompose(Ms)[2], 1e-6)) / (t - g)
            rate = sum(zoom.get(u, 0.0) for u in range(t - move_n + 1, t + 1))
            rec["zoom_rate"] = rate
            if M is None or e != e:
                sense(ch, t, rate, True)
                rec["status"] = "failed"
                if t - g <= cfg.bridge_max:
                    rows[t] = _row(None, ch.ref, ch.seg, "unstabilized (registration failed)",
                                   anchors=masks_at(ch, t) if track is not None else None)
                    t += 1
                    continue
                rec["status"] = "failed: new reference"
                return t
            T = mtf.compose(M, ch.T)
            acc, measured, source = math.sqrt(ch.acc ** 2 + e ** 2), False, "chain"
            corr = direct_correspondences(gray[ch.ref], gray[t], ch.ref_anchors, tool.get(ch.ref),
                                          tool.get(t), fov, T,
                                          np.random.default_rng(cfg.seed + 7919 * t))
            ce, _ = mtf.check_error(T, corr)
            if ce == ce:
                acc, measured = ce, True
            Md, ed = direct_fit(corr, cfg.seed + t)
            if Md is not None and ed == ed and ed <= max_drift and not (measured and acc <= ed):
                T, acc, measured, source = Md, ed, True, "direct"
            rec.update(status="ok", chain_err_px=acc, transform=source)
            # the anchors on frame t: as SAM2 follows them, or moved on with
            # their own affine (the shared one where theirs failed)
            own = {k: p["per_tissue"].get(k, {}).get("M") for k in ch.anchors}
            now = masks_at(ch, t) if track is not None else \
                {k: _warp(m, own[k] if own[k] is not None else M, fov.shape) & fov
                 for k, m in ch.anchors.items()}
            if acc > max_drift:
                # drift: re-link to the reference with SIFT before giving it up
                Mr, er = relink_to_reference(ch, t, now)
                if Mr is None:
                    rec["status"] = "drift: new reference"
                    return t
                T, acc, measured, source = Mr, er, True, "SIFT to reference"
                rec.update(status="drift corrected: SIFT to reference", chain_err_px=acc,
                           transform=source)
            free = off_tool(t)
            for k in list(ch.anchors):
                ch.anchors[k] = now.get(k, np.zeros_like(fov))
                if track is not None:       # SAM2 still sees it, big enough off the tool
                    visible = (ch.tlogits.get(k, {}).get(t, NAN) > 0
                               and (ch.anchors[k] & free).sum() >= min_area)
                else:
                    visible = (ch.anchors[k] & free).sum() / max(ch.area0[k], 1) >= cfg.min_visible
                ch.bad[k] = 0 if own[k] is not None and visible else ch.bad[k] + (t - g)
            rows[t] = _row(T, ch.ref, ch.seg, "stabilized", acc, measured, source, ch.anchors,
                           t - g - 1)
            ch.g, ch.T, ch.acc = t, T, acc
            lost = [k for k in ch.anchors if ch.bad[k] >= lost_n]
            if lost:
                ch.anchors = {k: m for k, m in ch.anchors.items() if k not in lost}
                ch.bad = {k: ch.bad[k] for k in ch.anchors}
                top_up(ch, t, end, "replace " + " ".join(lost))
            elif len(ch.anchors) < cfg.n_anchors and t - ch.last_select >= refill_n:
                top_up(ch, t, end, "refill")
            ch.history = [(u, a) for u, a in ch.history
                          if u > t - cond_n * cfg.cond_frames - move_n]
            ch.history.append((t, {k: m.copy() for k, m in ch.anchors.items()}))
            back = go_back(ch, t, end) if sense(ch, t, rate, False) else None
            t = (back if back is not None else t) + 1
        return None

    def across_switch(ch, r, end):
        """After a tool switch: SAM2 re-finds ch's anchors from its memory of
        them before the exit; SIFT inside each re-found anchor re-links the
        camera to the last frame before it. Returns (chain or None, the
        frame to go on from)."""
        g = ch.g
        cond = {u: {k: m for k, m in a.items() if k in ch.anchors} for u, a in ch.history
                if (g - u) % cond_n == 0 and g - u < cond_n * cfg.cond_frames}
        cond = {u: a for u, a in cond.items() if a}
        last = min(end, r + find_n)
        masks, logits, hit, first_found = refind(
            cond, g, ch.T, ch.acc, ch.anchors, r, last,
            ("re-linked after tool switch", "re-link failed"))
        for u in range(g + 1, r):           # the tool is out: SAM2 holds on to the anchors
            if rows[u]["status"] == "no tool":
                rows[u] = _row(None, None, -1, "no tool", anchors=seen(masks, logits, u))
        if hit is not None:
            t, found, M, acc = hit
            for u in range(r, t):
                rows[u] = _row(None, ch.ref, ch.seg, "unstabilized (re-finding anchors)",
                               anchors=seen(masks, logits, u))
            T = mtf.compose(M, ch.T)
            rows[t] = _row(T, ch.ref, ch.seg, "stabilized", acc, False, "re-linked", found, t - g - 1)
            ch.anchors, ch.g, ch.T, ch.acc, ch.last_select = found, t, T, acc, t
            ch.area0 = {k: int(m.sum()) for k, m in found.items()}
            ch.bad = {k: 0 for k in found}
            ch.history = [(t, {k: m.copy() for k, m in found.items()})]
            events.append({"frame": t, "reason": "re-found after tool switch", "scores": {},
                           "chosen": list(found), "kept_masks": {}, "tissues": found, "seg": None,
                           "used": True})
            if not top_up(ch, t, end, "top up after tool switch"):
                follow(ch, t, end)
            return ch, t + 1
        if first_found is None:
            return None, r
        t, found = first_found
        for u in range(r, t):
            rows[u] = _row(None, None, -1, "unstabilized (re-finding anchors)",
                           anchors=seen(masks, logits, u))
        events.append({"frame": t, "reason": "re-found, new reference", "scores": {},
                       "chosen": list(found), "kept_masks": {}, "tissues": found, "seg": None,
                       "used": True})
        ch = new_chain(t, found, end, ({}, {}))
        if not top_up(ch, t, end, "top up after tool switch"):
            follow(ch, t, end)
        return ch, t + 1

    ch = None
    for a, b in spans:
        t = a
        if ch is not None:
            ch, t = across_switch(ch, a, b) if reacquire is not None else (None, a)
            mv.on, mv.states = False, []    # a tool switch has its own handling
        while t <= b:
            if ch is None:
                ch = start_reference(t, b)
                if ch is None:
                    break
                t = ch.g + 1
            restart = advance(ch, t, b)
            if restart is None:
                break
            ch = hold(ch, restart, b)       # same anchors, new reference; else afresh
            t = ch.g + 1 if ch is not None else restart
    return rows, pairs, events


# --------------------------------------------------------------------------
# footprint


def tip_samples(n, timestamps, tips, tipq, rows, geom, fov, intervals):
    """Per frame: the tip if step 2 trusts it (reliable/uncertain), its raw
    region and, where the frame has a transform, its reference-view
    position and stabilized region (`used`)."""
    of = {t: iv["interval"] for iv in intervals for t in range(iv["start_frame"], iv["end_frame"] + 1)}
    out = []
    for t in range(n):
        dt = (timestamps[t + 1] - timestamps[t]) if t + 1 < n else \
            (timestamps[t] - timestamps[t - 1] if n > 1 else 0.0)
        st = tipq.get(t, {}).get("status", "no_tip") if t in tips else "no_tip"
        r = rows.get(t, {})
        s = {"frame": t, "time_s": timestamps[t], "dt": dt, "interval": of.get(t, ""),
             "tip_status": st, "valid": st in ("reliable", "uncertain"),
             "chain_status": r.get("status", "no reference"), "segment": r.get("segment", -1),
             "reference": r.get("ref", ""), "transform": r.get("source", ""),
             "acc_err_px": r.get("acc_err", NAN), "drift_measured": r.get("measured", False),
             "anchors": r.get("anchors", ""), "region_raw": -1, "region_stab": -1, "used": False}
        if s["valid"]:
            x, y = (float(v) for v in tips[t])
            s.update(tip_x=x, tip_y=y, region_raw=mtf.region_of_point(x, y, geom, fov),
                     boundary_px=round(min(pg.distance_to_region_boundary(x, y, geom),
                                           geom.radius - math.hypot(x - geom.cx, y - geom.cy)), 1))
            if r.get("T") is not None:
                xr, yr = mtf.apply(mtf.invert(r["T"]), [x, y])[0]
                s.update(tip_ref_x=round(float(xr), 1), tip_ref_y=round(float(yr), 1),
                         correction_px=round(float(math.hypot(xr - x, yr - y)), 1),
                         region_stab=mtf.region_of_point(xr, yr, geom), used=True)
        out.append(s)
    return out


def _seconds(samples, key):
    """Seconds per region: index 0 = outside the view, 1..9 the regions."""
    sec = np.zeros(10)
    for s in samples:
        if 0 <= s[key] <= 9:
            sec[s[key]] += s["dt"]
    return sec


def _share(sec):
    tot = sec[1:].sum()
    return sec[1:] / tot if tot > 0 else np.zeros(9)


def summarize(samples):
    """Raw and stabilized dwell of the same samples, and how they compare."""
    raw, stab = _seconds(samples, "region_raw"), _seconds(samples, "region_stab")
    out = {"frames": len(samples), "seconds": float(sum(s["dt"] for s in samples)),
           "raw_s": raw[1:], "stab_s": stab[1:], "raw_outside_s": float(raw[0]),
           "stab_outside_s": float(stab[0]), "raw": _share(raw), "stab": _share(stab)}
    out["conc_raw"], out["conc_stab"] = mtf.concentration(out["raw"]), mtf.concentration(out["stab"])
    out["jsd_raw_vs_stab"] = mtf.jsd(out["raw"], out["stab"])
    half = len(samples) // 2
    if half >= 2:
        a, b = samples[:half], samples[half:]
        for key, tag in (("region_raw", "raw"), ("region_stab", "stab")):
            out[f"jsd_halves_{tag}"] = mtf.jsd(_share(_seconds(a, key)), _share(_seconds(b, key)))
    out["region_changed"] = sum(1 for s in samples if s["region_raw"] != s["region_stab"])
    out["boundary_px_median"] = (float(np.median([s["boundary_px"] for s in samples]))
                                 if samples else NAN)
    return out


def footprints(samples, intervals, main=None):
    """Footprints of the main reference segment (the one with the most
    stabilized tip time, unless `main` names one), for the clip and per tool
    interval; what was left out is counted."""
    used = [s for s in samples if s["used"]]
    per_seg = {}
    for s in used:
        per_seg[s["segment"]] = per_seg.get(s["segment"], 0.0) + s["dt"]
    if main is None:
        main = max(per_seg, key=per_seg.get) if per_seg else -1
    mu = [s for s in used if s["segment"] == main]
    valid = [s for s in samples if s["valid"]]
    unstab = [s for s in valid if not s["used"]]
    return {"main_segment": main, "reference": mu[0]["reference"] if mu else None,
            "valid_frames": len(valid), "valid_s": float(sum(s["dt"] for s in valid)),
            "unstabilized_frames": len(unstab),
            "unstabilized_s": float(sum(s["dt"] for s in unstab)),
            "other_segment_frames": len(used) - len(mu),
            "other_segment_s": float(sum(s["dt"] for s in used if s["segment"] != main)),
            "segments_s": per_seg, "clip": summarize(mu),
            "intervals": {iv["interval"]: summarize(sub) for iv in intervals
                          for sub in [[s for s in mu if s["interval"] == iv["interval"]]] if sub}}


# --------------------------------------------------------------------------
# outputs


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_jsonable(x) for x in (v.tolist() if isinstance(v, np.ndarray) else v)]
    if isinstance(v, (np.floating, float)):
        return None if v != v else round(float(v), 5)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _tint(img, mask, colour, alpha):
    if mask is None or not mask.any():
        return
    img[mask] = ((1 - alpha) * img[mask] + alpha * np.array(colour)).astype(np.uint8)


def _outline(img, mask, colour, thickness):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, colour, thickness)


def anchors_picture(frame, fov, tool_t, ev, colour_of):
    """An anchor choice: the scored tissues outlined grey, the tool grey,
    kept and new anchors tinted and outlined in their colours. No text."""
    img = frame.copy()
    for m in ev["tissues"].values():
        _outline(img, m, (150, 150, 150), 1)
    _tint(img, tool_t, TOOL_BGR, 0.35)
    for k, m in {**ev["kept_masks"], **{k: ev["tissues"][k] for k in ev["chosen"]}}.items():
        _tint(img, m, colour_of[k], 0.35)
        _outline(img, m, colour_of[k], 3)
    x0, x1, y0, y1 = tracking._crop_box(fov)
    return img[y0:y1, x0:x1]


def write_video(path, frames, fov, geom, tool, rows, samples, colour_of, fps):
    """Camera view (tool grey, anchors outlined, grid, tip) | reference view
    (grid, the tip's stabilized trail in this segment, the tip now). No text."""
    x0, x1, y0, y1 = tracking._crop_box(fov)
    trail, vw = [], None
    for t, f in enumerate(frames):
        s, r = samples[t], rows.get(t, {})
        a = f.copy()
        _tint(a, tool.get(t), TOOL_BGR, 0.35)
        for k, cnts in r.get("contours", {}).items():
            cv2.drawContours(a, cnts, -1, colour_of.get(k, (255, 255, 255)), 2)
        mtf._cv_grid(a, geom, (230, 230, 230))
        if s["valid"]:
            cv2.drawMarker(a, (int(s["tip_x"]), int(s["tip_y"])), TIP_BGR, cv2.MARKER_CROSS, 20, 2)
        if r.get("ref") is None:
            b = np.zeros_like(f)
        else:
            b = (0.55 * frames[r["ref"]]).astype(np.uint8)
            mtf._cv_grid(b, geom, (255, 255, 255))
            if s["used"]:
                trail.append((s["segment"], s["tip_ref_x"], s["tip_ref_y"]))
            for g, xr, yr in trail:
                if g == r["segment"]:
                    cv2.circle(b, (int(xr), int(yr)), 3, TRAIL_BGR, -1)
            if s["used"]:
                cv2.drawMarker(b, (int(s["tip_ref_x"]), int(s["tip_ref_y"])), TIP_BGR,
                               cv2.MARKER_CROSS, 20, 2)
        comp = np.hstack([a[y0:y1, x0:x1], b[y0:y1, x0:x1]])
        if vw is None:
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (comp.shape[1], comp.shape[0]))
        vw.write(comp)
    if vw is not None:
        vw.release()


def footprint_figure(path, fp, geom):
    """Raw vs stabilized donuts for the clip and each tool interval (a chart:
    labelled)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = [("clip", fp["clip"])] + [(f"interval {k}", v) for k, v in fp["intervals"].items()]
    fig, ax = plt.subplots(len(parts), 2, figsize=(8, 4 * len(parts)), dpi=100, squeeze=False,
                           layout="constrained")
    for i, (name, v) in enumerate(parts):
        mtf.draw_donut(ax[i, 0], v["raw"], f"{name}: raw (camera view)", geom.center_ratio,
                       geom.sector_offset_deg, v["frames"])
        mtf.draw_donut(ax[i, 1], v["stab"], f"{name}: stabilized (reference frame {fp['reference']})",
                       geom.center_ratio, geom.sector_offset_deg, v["frames"], cmap="Greens")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def anchor_rows(events):
    out = []
    for ev in events:
        if not ev["scores"]:
            out.append({"frame": ev["frame"], "reason": ev["reason"], "used": ev["used"]})
        for k, s in ev["scores"].items():
            out.append({"frame": ev["frame"], "reason": ev["reason"], "used": ev["used"],
                        "tissue": k, "chosen": k in ev["chosen"],
                        **{c: s[c] for c in ("area_px", "corners", "richness", "stability",
                                             "fit_rate", "inlier_ratio", "residual_px",
                                             "deformation", "visibility", "quality", "passes")},
                        "centroid_x": round(s["centroid"][0], 1),
                        "centroid_y": round(s["centroid"][1], 1)})
    return out


def _fmt(v, f="{:.2f}"):
    return f.format(v) if isinstance(v, (int, float, np.floating)) and v == v else "-"


def report(stem, rows, pairs, events, fp, geom, cfg, spans=()):
    n = len(rows)
    status = [r["status"] for r in rows.values()]
    stab = sum(1 for s in status if s in ("reference", "stabilized"))
    ok = [p for p in pairs if p.get("status") == "ok"]
    segments = {r["segment"] for r in rows.values() if r["segment"] >= 0}
    restarts = [f"frame {p['to']} ({p['status'].split(':')[0]})" for p in pairs
                if p.get("status", "").endswith("new reference")]
    choices = [f"frame {e['frame']} {e['reason']}" for e in events if e["used"]]
    relinked = [f"frame {p['to']} ({p['heldout_err_anchors_px']:.1f} px)" for p in pairs
                if p.get("status") == "re-linked after tool switch"]
    refound = [f"frame {e['frame']}" for e in events if e["reason"] == "re-found, new reference"]
    moves = [f"{e['move'][0]}-{e['move'][1]} {e['move'][2]}" for e in events if "move" in e]
    back = [f"frame {e['frame']} ({e['reason'].split(' after')[0].replace('returned to ', 'to ')})"
            for e in events if e["reason"].startswith("returned to frame")]
    L = [f"# Step 4: anchor camera motion and tool-tip footprint, {stem}", "",
         "T is an image-plane affine approximation of camera motion, not a 3D pose. The footprint "
         "is where the step-1 tip is, time-weighted, wherever step 2 trusts it; it is not "
         "verified tissue contact.", "",
         "## Camera motion", "",
         f"- {stab}/{n} frames have a transform to their reference; "
         f"{sum(1 for s in status if s.startswith('unstabilized'))} unstabilized (bridged gaps), "
         f"{sum(1 for s in status if s == 'no reference')} before any reference.",
         f"- Reference segments: {len(segments)}; new references at "
         f"{', '.join(restarts) or 'none'}.",
         f"- Anchor choices: {len(choices)} ({', '.join(choices)}).",
         f"- Tool switches: {max(0, len(spans) - 1)}; anchors re-found by SAM2 and the camera "
         f"re-linked at {', '.join(relinked) or 'none'}; re-found but a new reference at "
         f"{', '.join(refound) or 'none'}.",
         f"- Camera moves (pushed in / pulled out): {', '.join(moves) or 'none'}; went back to "
         f"earlier anchors and their reference at {', '.join(back) or 'none'}.",
         f"- Transforms replaced by a direct fit to the reference: "
         f"{sum(1 for r in rows.values() if r['source'] == 'direct')}; drift measured on "
         f"{sum(1 for r in rows.values() if r['measured'] and r['status'] == 'stabilized')} frames.", ""]
    if ok:
        med = {m: np.nanmedian([p[f"heldout_err_{m}_px"] for p in ok]) for m in ("anchors", "global", "none")}
        drift = [r["acc_err"] for r in rows.values() if r["status"] == "stabilized" and r["measured"]]
        L += ["| held-out correspondence error per pair (median px) | anchors | global (all tissue) | none |",
              "|---|---|---|---|",
              f"| | {_fmt(med['anchors'])} | {_fmt(med['global'])} | {_fmt(med['none'])} |", "",
              f"Measured drift to the reference: median {_fmt(np.median(drift) if drift else NAN)} px, "
              f"max {_fmt(max(drift) if drift else NAN)} px (limit {cfg.max_drift_frac * geom.radius:.1f} px).",
              ""]
        pts = np.array([[geom.cx, geom.cy]] + [list(pg.region_anchor(r, geom, 0.9)) for r in range(2, 10)])
        disp = [float(np.linalg.norm(mtf.apply(r["T"], pts) - pts, axis=1).max())
                for r in rows.values() if r["T"] is not None]
        if disp:
            L += [f"Camera motion: the grid moved up to {max(disp):.1f} px ({max(disp) / geom.radius:.0%} "
                  "of R) from its reference.", ""]
    c = fp["clip"]
    L += ["## Footprint (tool tip, seconds per region)", "",
          f"Main reference segment {fp['main_segment']} (reference frame {fp['reference']}): "
          f"{c['frames']} frames, {c['seconds']:.2f} s, the same for raw and stabilized. Left out: "
          f"{fp['unstabilized_frames']} trusted-tip frames without a transform "
          f"({fp['unstabilized_s']:.2f} s) and {fp['other_segment_frames']} in other segments "
          f"({fp['other_segment_s']:.2f} s), of {fp['valid_frames']} ({fp['valid_s']:.2f} s).", "",
          "| | " + " | ".join(f"R{k}" for k in range(1, 10)) + " | outside | max share | norm. entropy |",
          "|---|" + "---|" * 12]
    for lab, key, out, conc in (("raw (s)", "raw_s", c["raw_outside_s"], c["conc_raw"]),
                                ("stabilized (s)", "stab_s", c["stab_outside_s"], c["conc_stab"])):
        L.append(f"| {lab} | " + " | ".join(f"{v:.2f}" if v else "·" for v in c[key])
                 + f" | {out:.2f} | {_fmt(conc[0], '{:.0%}')} | {_fmt(conc[1])} |")
    L += ["", f"JSD raw vs stabilized {_fmt(c['jsd_raw_vs_stab'])}; first vs second half: raw "
          f"{_fmt(c.get('jsd_halves_raw', NAN))}, stabilized {_fmt(c.get('jsd_halves_stab', NAN))}. "
          f"Region changed by compensation on {c['region_changed']}/{c['frames']} frames; the tip's "
          f"median distance to a region boundary {_fmt(c['boundary_px_median'], '{:.0f}')} px.", "",
          "### Per tool interval (share of its time)", "",
          "| interval | frames | " + " | ".join(f"R{k} raw/stab" for k in range(1, 10)) + " | JSD |",
          "|---|---|" + "---|" * 10]
    for k, v in fp["intervals"].items():
        L.append(f"| {k} | {v['frames']} | "
                 + " | ".join(f"{a:.0%}/{b:.0%}" if a or b else "·" for a, b in zip(v["raw"], v["stab"]))
                 + f" | {_fmt(v['jsd_raw_vs_stab'])} |")
    return "\n".join(L) + "\n"


def write_outputs(out_dir, stem, frames, tool, fov, geom, fps, rows, pairs, events, samples, fp, cfg,
                  spans=()):
    os.makedirs(out_dir, exist_ok=True)
    mtf.write_csv(os.path.join(out_dir, "samples.csv"), samples)
    mtf.write_csv(os.path.join(out_dir, "registration.csv"), pairs)
    mtf.write_csv(os.path.join(out_dir, "anchors.csv"), anchor_rows(events))
    with open(os.path.join(out_dir, "footprint.json"), "w") as f:
        json.dump(_jsonable(fp), f, indent=1)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({"anchors": asdict(cfg), "features": asdict(mtf._CFG)}, f, indent=1)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(report(stem, rows, pairs, events, fp, geom, cfg, spans))
    if fp["clip"]["frames"]:
        footprint_figure(os.path.join(out_dir, "footprint.png"), fp, geom)
    colour_of = {}
    for ev in events:
        for k in ev["chosen"]:
            if ev["used"] and k not in colour_of:
                colour_of[k] = ANCHOR_BGR[len(colour_of) % len(ANCHOR_BGR)]
    for ev in events:
        if ev["used"]:
            cv2.imwrite(os.path.join(out_dir, f"anchors_frame_{ev['frame']:03d}.png"),
                        anchors_picture(frames[ev["frame"]], fov, tool.get(ev["frame"]), ev, colour_of))
    write_video(os.path.join(out_dir, "stabilized.mp4"), frames, fov, geom, tool, rows, samples,
                colour_of, fps)


def clip_timestamps(video, n, fps):
    """Container timestamps, or frame index / fps when they are unusable."""
    cap = cv2.VideoCapture(video)
    ts = []
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    if len(ts) != n or not np.all(np.diff(ts) > 0):
        return [i / fps for i in range(n)]
    return ts


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Step 4: anchor-based camera motion and the nine-region tool-tip footprint.")
    p.add_argument("video")
    p.add_argument("--output", default=FOOTPRINT_DIR, help="outputs go to <output>/<clip>/")
    p.add_argument("--cache-dir", default=tool_mask.TOOL_MASK_DIR,
                   help="folder of step 1's mask cache and tool intervals")
    p.add_argument("--anchors", type=int, default=AnchorConfig.n_anchors)
    p.add_argument("--lookahead-s", type=float, default=AnchorConfig.lookahead_s,
                   help="anchors are scored over this long")
    p.add_argument("--lost-s", type=float, default=AnchorConfig.lost_s,
                   help="an anchor unusable this long is replaced")
    p.add_argument("--sam2-ckpt", default=ats.DEFAULT_SAM2_CKPT)
    p.add_argument("--sam2-cfg", default=ats.DEFAULT_SAM2_CFG)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    import torch

    cfg = AnchorConfig(n_anchors=args.anchors, lookahead_s=args.lookahead_s, lost_s=args.lost_s)
    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = os.path.join(args.output, stem)
    frames, fps, tool, tips, fov = tool_mask.analyze_clip(
        args.video, mask_cache=tool_mask.cache_path(args.video, args.cache_dir))
    n = len(frames)
    # Only masks step 1 takes for an instrument: a rejected one (most of the
    # view, red tissue, tiny) would hide the anatomy from the anchors.
    status = tool_mask.frame_status(tool, fov, n, frames=frames)
    present = {t: m for t, m in tool.items() if status[t] in ("tool", "no_rim")}
    intervals = tool_mask.load_intervals(args.video, args.cache_dir)
    pcfg, tcfg = pg.PromptConfig(), tracking.TrackConfig()
    geom = pg.fit_fov_circle(fov, pcfg.center_ratio, pcfg.sector_offset_deg)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    tipq, _, _, _ = tracking.tip_and_contour(frames, dict(enumerate(gray)), tool, tips, fov, geom,
                                             0, n - 1, pcfg, tcfg, intervals)
    timestamps = clip_timestamps(args.video, n, fps)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA not available; pass --device cpu (slow)")
    dino = tissue_regions.load_dinov2(device=args.device)
    depther = tissue_regions.load_depther(device=args.device)
    ipred = ats.load_sam2(args.sam2_cfg, args.sam2_ckpt, args.device)
    vpred = tracking.load_video_predictor(args.sam2_cfg, args.sam2_ckpt, args.device)
    rcfg = tissue_regions.RegionConfig()
    min_area = cfg.min_area_frac * fov.sum()

    def inference():
        stack = contextlib.ExitStack()
        stack.enter_context(torch.inference_mode())
        if args.device.startswith("cuda"):
            stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
        return stack

    def segment(t):
        with inference():
            seg = tissue_regions.segment_regions(frames[t], fov, present.get(t), dino, depther, ipred,
                                                 rcfg, args.device)
        tissues = {f"f{t}_tissue{k}": seg["final"] == k for k in range(len(seg["tissues"]))}
        print(f"  frame {t}: {len(seg['tissues'])} tissues segmented")
        return {k: m for k, m in tissues.items() if m.sum() >= min_area}, seg

    spans = sorted((iv["start_frame"], iv["end_frame"]) for iv in intervals)
    with tempfile.TemporaryDirectory() as workdir:
        def sam2(what):
            def run(cond, last):
                print(f"  SAM2 {what} anchors from frame {max(cond)} to {last}")
                with inference():
                    return sam2_reacquire(vpred, frames, cond, last, workdir)
            return run

        rows, pairs, events = register_clip(gray, frames, present, fov, geom.radius, fps, segment,
                                            cfg, spans, sam2("re-finding"), sam2("following"))
    samples = tip_samples(n, timestamps, tips, tipq, rows, geom, fov, intervals)
    fp = footprints(samples, intervals)
    write_outputs(out_dir, stem, frames, present, fov, geom, fps, rows, pairs, events, samples, fp,
                  cfg, spans)
    for ev in events:
        if ev["used"]:
            print(f"  frame {ev['frame']} ({ev['reason']}): anchors "
                  + ", ".join(f"{k} q {ev['scores'][k]['quality']:.2f}" if k in ev["scores"]
                              else k for k in ev["chosen"])
                  + (f"; kept {', '.join(ev['kept_masks'])}" if ev["kept_masks"] else ""))
    c = fp["clip"]
    print(f"{sum(1 for r in rows.values() if r['T'] is not None)}/{n} frames stabilized; footprint "
          f"of {c['frames']} tip frames ({c['seconds']:.2f} s), reference frame {fp['reference']}")
    print("  raw  " + " ".join(f"R{k + 1} {v:.0%}" for k, v in enumerate(c["raw"])))
    print("  stab " + " ".join(f"R{k + 1} {v:.0%}" for k, v in enumerate(c["stab"])))
    print(f"Wrote {out_dir}/")


if __name__ == "__main__":
    main()
