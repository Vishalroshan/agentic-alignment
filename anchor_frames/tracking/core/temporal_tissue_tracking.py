#!/usr/bin/env python
"""Multi-hypothesis tissue tracking and temporal target selection.

For each sequence (first:last frame):

  1. Hypotheses. On the first frame, generate tissue candidates with the
     automatic prompts of auto_tissue_segmentation (configuration B, at most
     two sector negatives), drop failures, group candidates by mask IoU and
     keep up to three spatially distinct regions near the instrument tip.
  2. Propagation. Track every hypothesis forward with the SAM2.1 video
     predictor, each under its own object id, from the first-frame mask only.
  3. Independent baseline. Segment every frame on its own with the same
     prompting, for comparison.
  4. Signals per hypothesis and frame, kept separate: tip distance, raw and
     motion-compensated IoU, residual tissue motion near the tip, association
     duration and tracking confidence.
  5. Selection. A configurable weighted heuristic over normalized signals,
     smoothed in time, returns "selected", "ambiguous" or "none" per frame and
     may switch target when the evidence moves.
  6. Tip quality. Skeleton-based checks flag tips that may be wrong; an
     unreliable tip never contributes evidence and never re-prompts SAM2.

Usage (in the tis_seg env):
    python temporal_tissue_tracking.py --video media/test_clip_1_15fps.mp4 \\
        --output results/temporal_tracking
    python temporal_tissue_tracking.py --video media/test_clip_2.mp4 \\
        --sequences 11:16 41:43 --output results/temporal_tracking

Without --sequences, each usable tool interval from step 1
(results/tool_masks/<clip>_tool_intervals.csv) becomes one sequence, from its
first frame tracking can start on (interval_start_frames) to its end.

Reuses 01_tool_mask.analyze_clip (SAM3 cache), prompt_geometry,
auto_tissue_segmentation and the frame registration of optical_flow_test.
None of those files is modified. Frames are never interpolated.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _project import ROOT  # noqa: E402  project root; puts every code folder on sys.path

import argparse
import contextlib
import csv
import importlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field, replace

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

import auto_tissue_segmentation as ats
import prompt_geometry as pg
from motion import Config as FlowConfig
from motion import circle_region as _circle_region
from motion import estimate_affine as _estimate_affine
from motion import safe_background_mask as _safe_masks

HYP_RGB = [(40, 110, 255), (255, 140, 0), (170, 60, 220)]   # blue, orange, purple
TOOL_RGB = (0, 220, 0)


@dataclass
class TrackConfig:
    # Hypothesis generation
    max_sector_negs: int = 2
    group_iou: float = 0.5           # candidates this similar describe one region
    max_hypotheses: int = 3
    # Proximity: "contour" measures from the distal contact contour and scales
    # with local tool width; "tip" is the earlier skeleton-tip-point metric
    # scaled with the FOV radius, kept for comparison.
    proximity: str = "contour"
    contact_gate_mult: float = 0.5   # contour gate: within this many tool widths
    contact_lateral_mult: float = 0.75  # working end: this far either side of the axis
    contact_depth_mult: float = 1.0  # contour: this far behind the distal extreme
    contact_ahead_mult: float = 2.0  # distal extreme searched up to this far ahead
    front_angle_deg: float = 60.0    # boundary normal within this of the shaft = front
    min_contour_px: int = 5
    # Shaft direction/width for the contour: robust mean over +/- this many
    # trusted frames of the same tool interval (0 = per frame). The per-frame
    # direction swings on broad tools; on clips 1-5, +/-2 cut contour jumps
    # (distal point > 0.1 R) from 18.6 to 14.0 per 100 frames on fused masks.
    shaft_smooth: int = 2
    shaft_outlier_deg: float = 45.0  # directions further off the mean are left out
    # Contour direction: "motion" turns the smoothed shaft direction towards
    # the tip's motion relative to the tissue (camera motion removed, averaged
    # over +/-motion_smooth frames): not at all below motion_lo_px per frame,
    # fully from motion_hi_px, gradually in between; never for a retraction
    # (more than retract_deg off the distal shaft direction). The result is
    # smoothed again over +/-direction_smooth frames. "shaft" keeps the shaft
    # direction. On clips 1-5 a hard switch at 1.5 px doubled contour jumps
    # (15.3 -> 30.6 per 100 frames); this blend gives 20.5, facing the motion
    # on 59% of contours.
    contour_direction: str = "motion"
    motion_lo_px: float = 1.0
    motion_hi_px: float = 3.0
    motion_smooth: int = 3
    direction_smooth: int = 3
    retract_deg: float = 120.0
    prox_width_mult: float = 0.25    # s_proximity = exp(-d / (this * width))
    assoc_width_mult: float = 0.3    # "near" for association duration
    near_tip_frac: float = 0.15      # tip mode: hypothesis this close to the tip point
    exclude_flags: tuple = ("low_score", "unstable", "neg_conflicts_target",
                            "possible_truncation", "fragmented")
    # Tracking confidence
    present_frac: float = 0.0005     # smaller than this share of the FOV = lost
    drift_iou: float = 0.5           # motion-compensated IoU below this = drift
    area_jump: float = 2.0           # area ratio beyond this (either way) = jump
    merge_iou: float = 0.5           # two hypotheses this similar = merged
    # Association signals
    assoc_frac: float = 0.06         # tip mode: tip within this of a mask = "near"
    prox_scale_frac: float = 0.05    # tip mode
    motion_scale_px: float = 2.0
    dur_full: int = 3
    weights: dict = field(default_factory=lambda: {
        "proximity": 0.30, "motion": 0.25, "tracking": 0.20,
        "duration": 0.15, "segmentation": 0.10})
    # Decision
    ema_alpha: float = 0.5
    min_score: float = 0.35
    margin: float = 0.10
    switch_persist: int = 2
    # Tip quality
    side_branch_mult: float = 1.5
    farther_endpoint_mult: float = 1.0
    extends_offsets: tuple = (0.5, 1.0, 1.5)
    area_drop: float = 0.6
    metal_ring_frac: float = 0.35
    jump_frac: float = 0.30          # camera-compensated tip move per frame
    fragment_frac: float = 0.05
    rim_frac: float = 0.05           # entry endpoints: this close to the rim,
    rim_width_mult: float = 0.75     # or this many tool widths if larger
    video_fps: float = 1.0


# --------------------------------------------------------------------------
# registration and residual motion (reusing optical_flow_test)


def register_pair(gray, tool, tips, tip_ok, fov, t, fcfg):
    """Affine camera motion t-1 -> t, estimated on tissue away from the tool.

    Mirrors the background selection of optical_flow_test.score_tti_frames:
    tool masks of both frames excluded (dilated), and a disk around the
    previous tip excluded when that tip is trustworthy. Returns (M, quality,
    failure); M is None when registration is not confident.
    """
    h, w = gray[t].shape
    m0 = tool.get(t - 1, np.zeros((h, w), bool))
    m1 = tool.get(t, np.zeros((h, w), bool))
    background = _safe_masks(m0, m1, fov)
    if tip_ok.get(t - 1) and (t - 1) in tips:
        yy, xx = np.ogrid[:h, :w]
        x, y = tips[t - 1]
        scale = h / fcfg.analysis_height
        background &= ~_circle_region(xx, yy, x, y, 0, round(fcfg.background_inner * scale))
    if background.sum() < fcfg.min_background_valid:
        return None, {}, "insufficient_background"
    return _estimate_affine(gray[t - 1], gray[t], background, fcfg)


def residual_field(gray0, gray1, M):
    """Dense flow minus the affine camera prediction (as in optical_flow_test)."""
    h, w = gray0.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    flow = cv2.calcOpticalFlowFarneback(gray0, gray1, None, 0.5, 4, 25, 4, 7, 1.5, 0)
    a, b, tx = M[0]
    c, d, ty = M[1]
    return np.hypot(flow[..., 0] - ((a - 1) * xx + b * yy + tx),
                    flow[..., 1] - (c * xx + (d - 1) * yy + ty))


def warp_mask(mask, M):
    h, w = mask.shape
    return cv2.warpAffine(mask.astype(np.uint8), M.astype(np.float32), (w, h),
                          flags=cv2.INTER_NEAREST).astype(bool)


def compose(M2, M1):
    """Affine M2 after M1 (both 2x3)."""
    A = np.vstack([M1, [0, 0, 1]])
    B = np.vstack([M2, [0, 0, 1]])
    return (B @ A)[:2]


# --------------------------------------------------------------------------
# tip quality (heuristic; tool_tip.py is not modified)


def _skeleton_graph(skel):
    ys, xs = np.nonzero(skel)
    idx = {(y, x): i for i, (y, x) in enumerate(zip(ys, xs))}
    nbrs = [[] for _ in range(len(ys))]
    for i, (y, x) in enumerate(zip(ys, xs)):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                j = idx.get((y + dy, x + dx))
                if j is not None and j != i:
                    nbrs[i].append((j, math.hypot(dx, dy)))
    return ys, xs, nbrs


def _geodesic(nbrs, sources):
    """Dijkstra-light: BFS with float weights on a sparse skeleton graph."""
    import heapq
    dist = np.full(len(nbrs), np.inf)
    heap = [(0.0, s) for s in sources]
    for s in sources:
        dist[s] = 0.0
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        for j, wgt in nbrs[i]:
            if d + wgt < dist[j]:
                dist[j] = d + wgt
                heapq.heappush(heap, (d + wgt, j))
    return dist


def tip_quality(t, tool, tips, fov, geom, quality, areas, prev, pcfg, tcfg):
    """Flag tool-tip estimates that may not be the physical distal tip.

    Checks (all heuristic):
      farther_endpoint     another skeleton endpoint lies farther from the
                           instrument entry (along the skeleton) than the tip,
                           so the instrument continues beyond it
      side_branch          additionally, the tip sits on a spur that joins
                           the skeleton within side_branch_mult tool widths.
                           A short branch alone is not flagged: blunt tool
                           ends skeletonize into short forks.
      extends_beyond_tip   tool mask continues straight ahead of the tip
      tip_jump             camera-compensated tip displacement from the
                           previous frame exceeds jump_frac * R; only checked
                           against a previous tip that was itself trusted
      mask_incomplete      tool area well below its neighbours' median
      unmasked_metal       metal-looking pixels hug the tool mask boundary
      occluded             tool mask split into several sizeable pieces, or
                           it never reaches the FOV rim
    Status: unreliable if any of the first four fire, uncertain if only the
    last three do, otherwise reliable.
    """
    out = {"frame": t, "status": "missing", "flags": [], "alt_tip": None}
    if t not in tool or t not in tips:
        out["flags"].append("no_tool_or_tip")
        return out
    mask = tool[t]
    tip = tips[t]
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        out["flags"].append("empty_tool_mask")
        return out
    sizes = st[1:, cv2.CC_STAT_AREA]
    comp = lab == 1 + int(np.argmax(sizes))
    flags = []
    if (sizes >= tcfg.fragment_frac * sizes.max()).sum() > 1:
        flags.append("occluded")

    dt = distance_transform_edt(comp)
    skel = skeletonize(comp)
    ys, xs, nbrs = _skeleton_graph(skel)
    if len(ys) < 3:
        out["flags"].append("no_skeleton")
        return out
    width = 2.0 * float(np.median(dt[ys, xs]))
    deg = np.array([len(v) for v in nbrs])
    ends = np.nonzero(deg == 1)[0]
    junctions = set(np.nonzero(deg >= 3)[0])
    tip_node = int(np.argmin(np.hypot(xs - tip[0], ys - tip[1])))

    # Entry = endpoints at the FOV rim. The skeleton stops about half a
    # tool width inside the mask, so the rim tolerance scales with width.
    fov_dist = distance_transform_edt(fov)
    rim = max(tcfg.rim_frac * geom.radius, tcfg.rim_width_mult * width)
    entry = [int(e) for e in ends if fov_dist[ys[e], xs[e]] <= rim]
    if entry:
        g_entry = _geodesic(nbrs, entry)
        cand = [e for e in ends if e not in entry and np.isfinite(g_entry[e])]
        if cand:
            far = max(cand, key=lambda e: g_entry[e])
            if g_entry[far] - g_entry[tip_node] > tcfg.farther_endpoint_mult * width:
                flags.append("farther_endpoint")
                out["alt_tip"] = (int(xs[far]), int(ys[far]))
                g_tip = _geodesic(nbrs, [tip_node])
                if junctions:
                    branch = min(g_tip[j] for j in junctions)
                    out["branch_len_px"] = float(branch)
                    if branch < tcfg.side_branch_mult * width:
                        flags.append("side_branch")
    else:
        flags.append("occluded")

    shaft = pg.estimate_shaft(comp, tip, geom, pcfg)
    if shaft is not None:
        h, w = mask.shape
        hits = 0
        for f in tcfg.extends_offsets:
            x = int(round(tip[0] + shaft.direction[0] * f * width))
            y = int(round(tip[1] + shaft.direction[1] * f * width))
            hits += 0 <= x < w and 0 <= y < h and bool(mask[y, x])
        if hits >= 2:
            flags.append("extends_beyond_tip")

    neighbours = [areas[k] for k in range(t - 3, t + 4) if k != t and k in areas]
    if neighbours and areas[t] < tcfg.area_drop * float(np.median(neighbours)):
        flags.append("mask_incomplete")
    ring = pg.dilate(mask, max(3.0, 0.5 * width)) & ~mask & fov
    if ring.any() and (quality[ring]).mean() > tcfg.metal_ring_frac:
        flags.append("unmasked_metal")

    if prev is not None:
        tip_prev, M = prev
        A = M if M is not None else np.array([[1, 0, 0], [0, 1, 0]], float)
        move = float(np.linalg.norm(np.array(tip) - A @ np.array([*tip_prev, 1.0])))
        out["tip_move_px"] = move
        if move > tcfg.jump_frac * geom.radius:
            flags.append("tip_jump")

    hard = {"side_branch", "farther_endpoint", "extends_beyond_tip", "tip_jump"}
    out["flags"] = sorted(set(flags))
    out["status"] = ("unreliable" if hard & set(flags)
                     else "uncertain" if flags else "reliable")
    out["width_px"] = width
    return out


# --------------------------------------------------------------------------
# independent segmentation and hypotheses (reusing auto_tissue_segmentation)


def segment_frame(predictor, frames, tool, tips, fov, t, pcfg, ecfg, tcfg):
    """Configuration B with <= max_sector_negs sector negatives on one frame.

    Returns dict with ctx, runs (A1 for truncation reference, B1..Bk) and the
    best B candidate, or None with a reason.
    """
    ctx, reason = ats.build_frame_context(frames, tool, tips, fov, t, pcfg)
    if ctx is None:
        return None, reason
    prompts = ats.generate_prompts(ctx, pcfg)
    if not prompts["positives"]:
        return None, "no valid positive prompt"
    predictor.set_image(ctx.rgb)
    runs = []
    for h in prompts["positives"]:
        pos = h.point
        a1 = ats.finish_run(ats.execute_run(predictor, ctx, ats.Run(
            h.id, "A1", 0, [pos] + prompts["tool_negs"]), ecfg), ctx, ecfg)
        runs.append(a1)
        prev = a1.masks[a1.selected]
        sneg = prompts["sector"][h.id][0]
        for k in range(1, min(tcfg.max_sector_negs, len(sneg)) + 1):
            r = ats.finish_run(ats.execute_run(predictor, ctx, ats.Run(
                h.id, "B", k, [pos] + prompts["tool_negs"] + sneg[:k]), ecfg), ctx, ecfg, prev)
            runs.append(r)
            prev = r.masks[r.selected]
    pool = [(r, i) for r in runs if r.config == "B" for i in range(len(r.candidates))]
    if not pool:
        return None, "no configuration-B runs (no sector negatives available)"
    best = min(pool, key=lambda ri: ats.rank_key(ri[0].candidates[ri[1]]))
    return {"ctx": ctx, "prompts": prompts, "runs": runs, "best": best}, None


def interval_start_frames(frames, tool, tips, fov, intervals, pcfg, tcfg, verbose=True):
    """First frame of each usable step-1 tool interval that can start tracking.

    Walks every interval from its first frame and takes the first one that
    run_sequence can initialize from: a tool mask and tip, a tip that
    tip_quality does not call unreliable (no jump check, as on a sequence's
    first frame), at least one positive prompt beyond the tip and sector
    negatives for configuration B. It must leave at least one frame to track.
    No SAM2 inference. Returns (starts, skipped): starts are dicts with
    interval, start_frame, end_frame; skipped are (interval, reason).
    """
    areas = {t: int(m.sum()) for t, m in tool.items()}
    starts, skipped = [], []
    for iv in intervals:
        k, a, b = iv["interval"], iv["start_frame"], iv["end_frame"]
        start, passed = None, {}
        if iv["usable"]:
            for t in range(a, b):
                ctx, reason = ats.build_frame_context(frames, tool, tips, fov, t, pcfg)
                if ctx is None:
                    passed[reason] = passed.get(reason, 0) + 1
                    continue
                q = tip_quality(t, tool, tips, fov, ctx.geom, ctx.quality["metal_like"],
                                areas, None, pcfg, tcfg)
                if q["status"] not in ("reliable", "uncertain"):
                    passed["unreliable tip"] = passed.get("unreliable tip", 0) + 1
                    continue
                prompts = ats.generate_prompts(ctx, pcfg)
                if not any(prompts["sector"][h.id][0] for h in prompts["positives"]):
                    passed["no usable prompt"] = passed.get("no usable prompt", 0) + 1
                    continue
                start = t
                break
        why = ", ".join(f"{r}: {n}" for r, n in passed.items())
        if start is not None:
            starts.append({"interval": k, "start_frame": start, "end_frame": b})
            msg = f"start frame {start}" + (f", earlier frames passed over ({why})" if why else "")
        else:
            reason = ("shorter than step 1's --min-interval-s" if not iv["usable"]
                      else "no frame to start from" + (f" ({why})" if why else ""))
            skipped.append((k, reason))
            msg = f"skipped, {reason}"
        if verbose:
            print(f"tool interval {k} (frames {a}-{b}): {msg}")
    return starts, skipped


def distal_contour(tool_mask, tip, fov, geom, pcfg, tcfg, shaft=None):
    """Boundary pixels of the instrument's distal working end.

    shaft: a pg.ShaftEstimate to use (e.g. smoothed over time, see
    smooth_shafts); by default it is estimated from this frame's mask.

    The skeleton tip of a wide, blunt instrument sits about half a tool width
    inside the mask, so distances measured from it overstate how far tissue
    is from the instrument. Instead:
      1. distal shaft direction d and local width w from the tool mask near
         the tip (prompt_geometry.estimate_shaft, oriented towards the tip);
      2. the working end: tool pixels within contact_lateral_mult * w of the
         shaft axis through the tip, from w behind the tip to
         contact_ahead_mult * w ahead of it. Its farthest pixel along d is the
         distal extreme. Distant shaft edges and other branches fall outside
         this band;
      3. the contour: tool boundary pixels (not on the FOV rim) in the band
         and within contact_depth_mult * w of the distal extreme, keeping the
         front-facing ones (outward normal within front_angle_deg of d).
    Flags make the status "uncertain":
      ambiguous_shaft       curved or blob-like near the tip
      tool_continues_ahead  the band is still tool at its far end: the
                            distal end may lie beyond the skeleton tip
      no_front_facing       fell back to all boundary pixels in the window
      split_contour         the contour is in separate pieces (two jaws,
                            branches)
    Returns a dict; "xs"/"ys" are None when no contour could be built.
    """
    out = {"xs": None, "ys": None, "width": float("nan"), "direction": None,
           "distal_point": None, "flags": [], "status": "missing"}
    tool = tool_mask.astype(bool)
    comp = pg._tool_component(tool, tip)
    if comp is None:
        out["flags"].append("no_tool")
        return out
    shaft = shaft or pg.estimate_shaft(comp, tip, geom, pcfg)
    if shaft is None:
        out["flags"].append("no_shaft")
        return out
    d = np.array(shaft.direction)
    nrm = np.array([-d[1], d[0]])
    w = shaft.width
    lat_max = tcfg.contact_lateral_mult * w
    ahead = tcfg.contact_ahead_mult * w
    tx, ty = float(tip[0]), float(tip[1])

    ys, xs = np.nonzero(comp)
    along = (xs - tx) * d[0] + (ys - ty) * d[1]
    lat = np.abs((xs - tx) * nrm[0] + (ys - ty) * nrm[1])
    band = (lat <= lat_max) & (along >= -w) & (along <= ahead)
    out.update(width=w, direction=(float(d[0]), float(d[1])))
    if not band.any():
        out["flags"].append("no_working_end")
        return out
    k = int(np.argmax(np.where(band, along, -np.inf)))
    s_max = float(along[k])
    flags = []
    if shaft.ambiguous:
        flags.append("ambiguous_shaft")
    if s_max >= ahead - 2:
        flags.append("tool_continues_ahead")

    boundary = comp & ~pg.erode(comp, 1) & pg.erode(fov, 3)
    by, bx = np.nonzero(boundary)
    b_al = (bx - tx) * d[0] + (by - ty) * d[1]
    b_lat = np.abs((bx - tx) * nrm[0] + (by - ty) * nrm[1])
    win = (b_lat <= lat_max) & (b_al >= s_max - tcfg.contact_depth_mult * w) & (b_al <= s_max + 1)
    if not win.any():
        out["flags"] = flags + ["no_contour"]
        return out
    smooth = cv2.GaussianBlur(comp.astype(np.float32), (0, 0), 2.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)[by, bx]
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)[by, bx]
    facing = (-(gx * d[0] + gy * d[1]) / (np.hypot(gx, gy) + 1e-6)
              >= math.cos(math.radians(tcfg.front_angle_deg)))
    sel = win & facing
    if sel.sum() < tcfg.min_contour_px:
        sel = win
        flags.append("no_front_facing")
    cm = np.zeros_like(comp)
    cm[by[sel], bx[sel]] = True
    if cv2.connectedComponents(pg.dilate(cm, 3).astype(np.uint8))[0] - 1 > 1:
        flags.append("split_contour")
    out.update(xs=bx[sel], ys=by[sel], distal_point=(int(xs[k]), int(ys[k])),
               flags=flags, status="uncertain" if flags else "ok")
    return out


def smooth_shafts(shafts, intervals, k, outlier_deg=45.0):
    """Shaft estimates averaged over +/-k frames of the same interval.

    Direction: mean unit vector, twice re-averaged without the directions
    more than outlier_deg off it (a frame whose axis flips does not drag the
    others). Width: median. The frame's own ambiguity flag is kept.
    """
    interval_of = {t: i for i, iv in enumerate(intervals)
                   for t in range(iv["start_frame"], iv["end_frame"] + 1)}
    cos_max = math.cos(math.radians(outlier_deg))
    out = {}
    for t, s in shafts.items():
        near = [shafts[n] for n in range(t - k, t + k + 1)
                if n in shafts and interval_of.get(n) == interval_of.get(t)]
        dirs = np.array([n.direction for n in near])
        mean = dirs.mean(axis=0)
        for _ in range(2):
            mean = mean / (np.linalg.norm(mean) + 1e-9)
            keep = dirs @ mean >= cos_max
            if keep.any():
                mean = dirs[keep].mean(axis=0)
        mean = mean / (np.linalg.norm(mean) + 1e-9)
        out[t] = replace(s, direction=(float(mean[0]), float(mean[1])),
                         width=float(np.median([n.width for n in near])))
    return out


def motion_shafts(shafts, tips, tip_ok, reg, intervals, tcfg):
    """Shaft estimates turned towards the tip's motion relative to the tissue.

    The tip's motion into frame t is v_t = tip_t - M_t tip_{t-1}, with M_t the
    camera affine t-1 -> t, when both tips are trusted, registration worked
    and both frames are in the same interval. v is averaged over
    +/-tcfg.motion_smooth frames of the interval. The direction is the shaft's
    turned towards the motion's with weight k = 0 at tcfg.motion_lo_px per
    frame or slower, 1 at tcfg.motion_hi_px or faster (k = 0 for a
    retraction, more than tcfg.retract_deg off the shaft's distal direction),
    then smoothed over +/-tcfg.direction_smooth frames (smooth_shafts). Width
    stays the shaft's. Returns (shafts, source): source[t] is "motion" where
    k >= 0.5, else "shaft".
    """
    interval_of = {t: i for i, iv in enumerate(intervals)
                   for t in range(iv["start_frame"], iv["end_frame"] + 1)}
    v = {}
    for t in shafts:
        M = reg.get(t, (None,))[0]
        if (M is None or not tip_ok.get(t - 1) or t - 1 not in tips
                or interval_of.get(t - 1) != interval_of.get(t)):
            continue
        prev = M @ np.array([tips[t - 1][0], tips[t - 1][1], 1.0])
        v[t] = np.array(tips[t], float) - prev
    cos_retract = math.cos(math.radians(tcfg.retract_deg))
    out, source = dict(shafts), {t: "shaft" for t in shafts}
    for t, s in shafts.items():
        near = [v[n] for n in range(t - tcfg.motion_smooth, t + tcfg.motion_smooth + 1)
                if n in v and interval_of.get(n) == interval_of.get(t)]
        if not near:
            continue
        mean = np.mean(near, axis=0)
        speed = float(np.linalg.norm(mean))
        if speed < 1e-6:
            continue
        shaft_dir = np.array(s.direction)
        if float(mean @ shaft_dir) / speed < cos_retract:
            continue
        k = min(max((speed - tcfg.motion_lo_px) / (tcfg.motion_hi_px - tcfg.motion_lo_px), 0.0), 1.0)
        if k == 0:
            continue
        d = (1 - k) * shaft_dir + k * mean / speed
        d = d / (np.linalg.norm(d) + 1e-9)
        if k >= 0.5:
            out[t] = replace(s, direction=(float(d[0]), float(d[1])), ambiguous=False,
                             reason="tip motion")
            source[t] = "motion"
        else:
            out[t] = replace(s, direction=(float(d[0]), float(d[1])))
    if tcfg.direction_smooth:
        out = smooth_shafts(out, intervals, tcfg.direction_smooth, tcfg.shaft_outlier_deg)
    return out, source


def tip_and_contour(frames, gray, tool, tips, fov, geom, first, last, pcfg, tcfg,
                    intervals=None):
    """Tip quality and distal contact contour for frames first..last.

    Registration and tip quality run frame by frame. Registration t-1 -> t
    uses only tips already judged trustworthy; the jump check for frame t
    compares its tip with frame t-1 under that same registration. The
    contour is built wherever the tip is trusted (reliable or uncertain),
    from the shaft direction/width smoothed over tcfg.shaft_smooth frames
    within each of `intervals` (default: first..last as one interval), and
    faces the tip's motion where it moves (motion_shafts; contour
    "direction_source" says which). `gray` holds the grayscale frames
    first-1..last. Returns (tipq, reg, tip_ok, contours), each keyed by
    frame (reg from first+1).
    """
    areas = {t: int(m.sum()) for t, m in tool.items()}
    tipq, reg, tip_ok = {}, {}, {}
    for t in range(first, last + 1):
        prev = None
        if t > first:
            reg[t] = register_pair(gray, tool, tips, tip_ok, fov, t, FlowConfig())
            if tip_ok[t - 1]:
                prev = (tips[t - 1], reg[t][0])
        metal = pg.pixel_quality_masks(frames[t], fov, pcfg)["metal_like"]
        tipq[t] = tip_quality(t, tool, tips, fov, geom, metal, areas, prev, pcfg, tcfg)
        tip_ok[t] = tipq[t]["status"] in ("reliable", "uncertain")
    trusted = [t for t in range(first, last + 1) if tip_ok[t]]
    intervals = intervals or [{"start_frame": first, "end_frame": last}]
    shafts = {t: s for t in trusted
              for s in [pg.estimate_shaft(tool[t], tips[t], geom, pcfg)] if s is not None}
    if tcfg.shaft_smooth:
        shafts = smooth_shafts(shafts, intervals, tcfg.shaft_smooth, tcfg.shaft_outlier_deg)
    source = {}
    if tcfg.contour_direction == "motion":
        shafts, source = motion_shafts(shafts, tips, tip_ok, reg, intervals, tcfg)
    contours = {}
    for t in trusted:
        contours[t] = distal_contour(tool[t], tips[t], fov, geom, pcfg, tcfg, shafts.get(t))
        contours[t]["direction_source"] = source.get(t, "shaft")
    return tipq, reg, tip_ok, contours


def mask_distances(mask, tip, contour):
    """Distances from the instrument to a tissue mask, in pixels.

    Returns (tip_to_mask, tip_inside, tip_to_boundary, contour_to_mask).
    tip_to_mask is 0 when the skeleton tip lies inside the mask;
    contour_to_mask is the minimum over the distal contact contour, NaN when
    there is no contour. All NaN for an empty mask.
    """
    nan = float("nan")
    if not mask.any():
        return nan, False, nan, nan
    out_dt = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    x, y = int(tip[0]), int(tip[1])
    inside = bool(mask[y, x])
    if inside:
        boundary = float(cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)[y, x])
    else:
        boundary = float(out_dt[y, x])
    d_contour = (float(out_dt[contour["ys"], contour["xs"]].min())
                 if contour and contour["xs"] is not None and len(contour["xs"]) else nan)
    return (0.0 if inside else float(out_dt[y, x])), inside, boundary, d_contour


def proximity_gate(d_tip, d_contour, width, radius, tcfg, mode=None):
    """(passes, threshold px) for the configured proximity metric."""
    mode = mode or tcfg.proximity
    if mode == "tip":
        g = tcfg.near_tip_frac * radius
        return bool(d_tip <= g), g
    g = tcfg.contact_gate_mult * width
    return bool(d_contour <= g), g


def select_hypotheses(seg, contour, tcfg):
    """Up to max_hypotheses spatially distinct, non-failing candidates near the tool.

    Every segmentation-quality check still applies; the proximity gate only
    removes candidates that never come near the distal contact contour (or
    the tip point in "tip" mode). Passing the gate does not make a candidate
    the target -- it only keeps it in the running.

    Candidates are taken in rank order (flags, then score x stability, never
    area). Each joins the first existing group whose representative it
    overlaps by >= group_iou; otherwise it founds a new group. One
    representative per group is kept, so near-duplicates never take two
    slots.

    Returns (hypotheses, groups, stats, quality_passing) where stats counts
    rejections by reason and, for comparison, how many quality-passing
    candidates each gate (tip and contour) would keep.
    """
    ctx = seg["ctx"]
    R = ctx.geom.radius
    width = contour["width"]
    pool, passing = [], []
    stats = {"candidates": 0, "quality_fail_by_flag": {}, "quality_fail": 0,
             "quality_pass": 0, "gate_mode": tcfg.proximity,
             "gate_px": proximity_gate(0, 0, width, R, tcfg)[1],
             "tip_gate_px": tcfg.near_tip_frac * R,
             "contour_gate_px": tcfg.contact_gate_mult * width,
             "pass_tip_gate": 0, "pass_contour_gate": 0, "gate_rejected": 0}
    for r in seg["runs"]:
        if r.config != "B":
            continue
        for i, c in enumerate(r.candidates):
            stats["candidates"] += 1
            bad = [f for f in c["flags"] if f in ats.HARD_FLAGS or f in tcfg.exclude_flags]
            m = r.masks[i] & ctx.fov
            if bad:
                stats["quality_fail"] += 1
                for f in bad:
                    stats["quality_fail_by_flag"][f] = stats["quality_fail_by_flag"].get(f, 0) + 1
                continue
            stats["quality_pass"] += 1
            d_tip, _, _, d_con = mask_distances(m, ctx.tip, contour)
            ok_tip = proximity_gate(d_tip, d_con, width, R, tcfg, "tip")[0]
            ok_con = proximity_gate(d_tip, d_con, width, R, tcfg, "contour")[0]
            stats["pass_tip_gate"] += ok_tip
            stats["pass_contour_gate"] += ok_con
            entry = {"run": r, "idx": i, "mask": m, "d_tip": d_tip, "d_contour": d_con,
                     "pass_tip": ok_tip, "pass_contour": ok_con,
                     "id": ats.candidate_id(ctx, r, i)}
            passing.append(entry)
            if (ok_tip if tcfg.proximity == "tip" else ok_con):
                pool.append(entry)
            else:
                stats["gate_rejected"] += 1
    pool.sort(key=lambda e: ats.rank_key(e["run"].candidates[e["idx"]]))
    groups = []
    for e in pool:
        ious = [ats._iou(e["mask"], g["mask"]) for g in groups]
        if ious and max(ious) >= tcfg.group_iou:
            g = groups[int(np.argmax(ious))]
            g["members"].append(e["id"])
        else:
            groups.append({**e, "members": [e["id"]]})
    hyps = []
    for n, g in enumerate(groups[:tcfg.max_hypotheses]):
        c = g["run"].candidates[g["idx"]]
        hyps.append({
            "hid": f"H{n + 1}", "candidate_id": g["id"], "mask": g["mask"],
            "points": [asdict(p) for p in g["run"].points],
            "sam_score": c["sam_score"], "stability": c["stability"],
            "area_frac": c["area_frac"], "flags": c["flags"],
            "group_size": len(g["members"]),
            "regions_spanned": c["regions_spanned"],
            "init_tip_to_mask_px": g["d_tip"], "init_contour_to_mask_px": g["d_contour"],
        })
    stats["distinct_groups"] = len(groups)
    return hyps, groups, stats, passing


def figure_geometry(path, seg, contour, tip_status, passing, stats, tcfg, max_cands=6):
    """Check that the instrument geometry is physically meaningful.

    Panel 1: SAM3 tool mask, skeleton, skeleton tip, local shaft direction
    and the distal contact contour. Then one panel per spatially distinct
    quality-passing candidate (proximity gate ignored), with both distances
    drawn: skeleton tip -> mask (yellow, old metric) and distal contour ->
    mask (magenta, new metric), and whether each gate keeps it. If no
    candidate passes the quality checks, the best-ranked ones are shown with
    their failing flags instead.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ctx = seg["ctx"]
    R = ctx.geom.radius
    shown = []
    for e in sorted(passing, key=lambda e: ats.rank_key(e["run"].candidates[e["idx"]])):
        if all(ats._iou(e["mask"], s["mask"]) < tcfg.group_iou for s in shown):
            shown.append(e)
        if len(shown) == max_cands:
            break
    fallback = not shown
    if fallback:
        allc = sorted(((r, i) for r in seg["runs"] if r.config == "B"
                       for i in range(len(r.candidates))),
                      key=lambda ri: ats.rank_key(ri[0].candidates[ri[1]]))
        for r, i in allc:
            m = r.masks[i] & ctx.fov
            if all(ats._iou(m, s["mask"]) < tcfg.group_iou for s in shown):
                d_tip, _, _, d_con = mask_distances(m, ctx.tip, contour)
                shown.append({"run": r, "idx": i, "mask": m, "d_tip": d_tip, "d_contour": d_con,
                              "pass_tip": proximity_gate(d_tip, d_con, contour["width"], R, tcfg, "tip")[0],
                              "pass_contour": proximity_gate(d_tip, d_con, contour["width"], R, tcfg, "contour")[0],
                              "id": ats.candidate_id(ctx, r, i)})
            if len(shown) == max_cands:
                break

    n = 1 + len(shown)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 4.9 * rows), dpi=105,
                             squeeze=False, layout="constrained")
    for a in axes.ravel():
        a.set_axis_off()
    tool = ctx.tool
    comp = pg._tool_component(tool, ctx.tip)
    skel = skeletonize(comp) if comp is not None else np.zeros_like(tool)

    def draw_tool(ax, img, title, full=True):
        ats._show(ax, ctx, img, title)
        if full:
            sy, sx = np.nonzero(skel)
            ax.scatter(sx, sy, s=0.4, c="white", lw=0, zorder=4)
        if contour["xs"] is not None:
            ax.scatter(contour["xs"], contour["ys"], s=3, c="magenta", lw=0, zorder=5)
        ax.scatter([ctx.tip[0]], [ctx.tip[1]], marker="*", s=160, c="yellow",
                   edgecolors="black", linewidths=0.8, zorder=6)

    w = contour["width"]
    img = ats._blend(ctx.rgb, tool, ats.TOOL_RGB, 0.4)
    draw_tool(axes[0, 0], img,
              f"frame {ctx.idx}: tool, skeleton, tip ({tip_status})\n"
              f"local width {w:.0f}px | contour {contour['status']}"
              f"{': ' + ', '.join(contour['flags']) if contour['flags'] else ''}")
    if contour["direction"] is not None:
        d = np.array(contour["direction"]) * 1.5 * w
        axes[0, 0].annotate("", xy=(ctx.tip[0] + d[0], ctx.tip[1] + d[1]), xytext=ctx.tip,
                            arrowprops=dict(arrowstyle="->", color="cyan", lw=2))
    if contour["distal_point"] is not None:
        axes[0, 0].scatter(*contour["distal_point"], marker="D", s=40, c="cyan",
                           edgecolors="black", zorder=7)

    for k, e in enumerate(shown, start=1):
        ax = axes[k // cols, k % cols]
        c = e["run"].candidates[e["idx"]]
        img = ats._blend(ats._blend(ctx.rgb, tool, ats.TOOL_RGB, 0.3, False),
                         e["mask"], ats.TISSUE_RGB)
        g_tip, g_con = stats["tip_gate_px"], stats["contour_gate_px"]
        draw_tool(ax, img,
                  f"{e['id']}  area {c['area_frac']:.0%} | score {c['sam_score']:.2f}\n"
                  f"OLD tip→mask {_fmt(e['d_tip'], '{:.0f}')}px (≤{g_tip:.0f}: "
                  f"{'pass' if e['pass_tip'] else 'FAIL'})\n"
                  f"NEW contour→mask {_fmt(e['d_contour'], '{:.0f}')}px (≤{g_con:.0f}: "
                  f"{'pass' if e['pass_contour'] else 'FAIL'})"
                  + (f"\nquality FAIL: {', '.join(c['flags'])}" if fallback else ""), full=False)
        _, (iy, ix) = distance_transform_edt(~e["mask"], return_indices=True)
        tx, ty = ctx.tip
        ax.plot([tx, ix[ty, tx]], [ty, iy[ty, tx]], "--", color="yellow", lw=1.6, zorder=6)
        if contour["xs"] is not None:
            dt = np.hypot(ix[contour["ys"], contour["xs"]] - contour["xs"],
                          iy[contour["ys"], contour["xs"]] - contour["ys"])
            j = int(np.argmin(dt))
            cx, cy = contour["xs"][j], contour["ys"][j]
            ax.plot([cx, ix[cy, cx]], [cy, iy[cy, cx]], "-", color="magenta", lw=2, zorder=6)
        ax.title.set_fontsize(7.5)
    fig.suptitle(f"Frame {ctx.idx} geometry: yellow * skeleton tip, cyan arrow shaft direction, "
                 "magenta distal contact contour; dashed yellow = old tip distance, "
                 "magenta line = new contour distance"
                 + (" — NO candidate passed the quality checks; best-ranked shown"
                    if fallback else ""), fontsize=9, x=0.01, ha="left")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# SAM2 video propagation


def load_video_predictor(cfg_file, ckpt, device):
    from sam2.build_sam import build_sam2_video_predictor
    return build_sam2_video_predictor(cfg_file, ckpt, device=device)


def propagate(vpred, frames, first, last, hyps, workdir):
    """Track every hypothesis from its first-frame mask only.

    Writes the sequence's real frames as <i>.jpg (SAM2's folder format), adds
    one object id per hypothesis on frame 0 and propagates forward. Objects
    keep separate memories in SAM2 (no non-overlap constraint), so masks
    cannot merge by construction. Returns {hid: {t: mask}}, {hid: {t: logit}}.
    """
    fdir = tempfile.mkdtemp(prefix="frames_", dir=workdir)
    try:
        for i, t in enumerate(range(first, last + 1)):
            cv2.imwrite(os.path.join(fdir, f"{i}.jpg"), frames[t],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        state = vpred.init_state(video_path=fdir, offload_video_to_cpu=True)
        for k, h in enumerate(hyps):
            vpred.add_new_mask(state, frame_idx=0, obj_id=k + 1, mask=h["mask"])
        masks = {h["hid"]: {} for h in hyps}
        logits = {h["hid"]: {} for h in hyps}
        for fi, obj_ids, res in vpred.propagate_in_video(state):
            for k, oid in enumerate(obj_ids):
                hid = hyps[oid - 1]["hid"]
                masks[hid][first + fi] = (res[k, 0] > 0).cpu().numpy()
                out = state["output_dict_per_obj"][k]
                o = (out["cond_frame_outputs"].get(fi) or out["non_cond_frame_outputs"].get(fi))
                logits[hid][first + fi] = (float(o["object_score_logits"].float().item())
                                           if o is not None else float("nan"))
        vpred.reset_state(state)
    finally:
        shutil.rmtree(fdir, ignore_errors=True)
    return masks, logits


# --------------------------------------------------------------------------
# signals, scores, decisions


def _sig(x):
    return 1.0 / (1.0 + math.exp(-x)) if x == x else float("nan")


def compute_signals(seq, hyps, prop, logits, indep, reg, tipq, contours, gray, tool,
                    tips, fov, geom, tcfg):
    """Per hypothesis and frame: measured quantities, then normalized scores.

    Both instrument distances are recorded: tip_to_mask_px (skeleton tip,
    diagnostic) and contour_to_mask_px (distal contact contour). The
    proximity score and association duration use the one selected by
    tcfg.proximity, scaled by FOV radius (tip) or local tool width (contour).
    """
    first, last = seq
    R = geom.radius
    fov_area = int(fov.sum())
    rows = []
    run_len = {h["hid"]: 0 for h in hyps}
    chain = {first: np.array([[1, 0, 0], [0, 1, 0]], float)}
    resid = {}
    for t in range(first + 1, last + 1):
        M = reg[t][0]
        chain[t] = compose(M, chain[t - 1]) if (M is not None and chain.get(t - 1) is not None) else None
        if M is not None:
            resid[t] = residual_field(gray[t - 1], gray[t], M)

    h_img, w_img = fov.shape
    yy, xx = np.ogrid[:h_img, :w_img]
    fcfg = FlowConfig()
    scale = h_img / fcfg.analysis_height
    n_in, n_out = fcfg.near_inner * scale, fcfg.near_outer * scale
    r_in, r_out = fcfg.ref_inner * scale, fcfg.ref_outer * scale

    for t in range(first, last + 1):
        tq = tipq[t]
        tip_ok = tq["status"] in ("reliable", "uncertain")
        for h in hyps:
            hid = h["hid"]
            m = prop[hid].get(t, np.zeros_like(fov)) & fov
            area = int(m.sum())
            row = {"sequence": f"{first}:{last}", "frame": t, "hypothesis": hid,
                   "candidate_id": h["candidate_id"], "tip_status": tq["status"],
                   "tip_flags": ";".join(tq["flags"]),
                   "area_frac": area / fov_area,
                   "present": area >= tcfg.present_frac * fov_area,
                   "object_score_logit": logits[hid].get(t, float("nan")),
                   "registration": "init" if t == first else (reg[t][2] or "ok")}
            # B. stability, raw and motion-compensated
            if t > first:
                mp = prop[hid].get(t - 1, np.zeros_like(fov)) & fov
                row["raw_iou_prev"] = ats._iou(mp, m)
                M = reg[t][0]
                row["mc_iou_prev"] = ats._iou(warp_mask(mp, M) & fov, m) if M is not None else float("nan")
                row["area_ratio_prev"] = area / max(int(mp.sum()), 1)
                m0 = prop[hid][first] & fov
                row["raw_iou_init"] = ats._iou(m0, m)
                row["mc_iou_init"] = (ats._iou(warp_mask(m0, chain[t]) & fov, m)
                                      if chain.get(t) is not None else float("nan"))
            else:
                for k in ("raw_iou_prev", "mc_iou_prev", "area_ratio_prev",
                          "raw_iou_init", "mc_iou_init"):
                    row[k] = 1.0 if "iou" in k else float("nan")
            # A. proximity (trusted tips only): skeleton tip and distal contour
            con = contours.get(t)
            row.update(tool_width_px=con["width"] if con else float("nan"),
                       contour_status=con["status"] if con else "none",
                       contour_flags=";".join(con["flags"]) if con else "")
            if tip_ok and row["present"]:
                d, inside, db, dc = mask_distances(m, tips[t], con)
                row.update(tip_to_mask_px=d, tip_inside=inside, tip_to_boundary_px=db,
                           contour_to_mask_px=dc)
            else:
                row.update(tip_to_mask_px=float("nan"), tip_inside="",
                           tip_to_boundary_px=float("nan"), contour_to_mask_px=float("nan"))
            if tcfg.proximity == "tip":
                prox_d, prox_scale = row["tip_to_mask_px"], tcfg.prox_scale_frac * R
                near_px = tcfg.assoc_frac * R
            else:
                prox_d, prox_scale = row["contour_to_mask_px"], tcfg.prox_width_mult * row["tool_width_px"]
                near_px = tcfg.assoc_width_mult * row["tool_width_px"]
            row["proximity_px"] = prox_d
            # C. residual tissue motion near the previous (trusted) tip
            row.update(local_residual=float("nan"), surround_residual=float("nan"),
                       excess_residual=float("nan"))
            if (t > first and t in resid and tipq[t - 1]["status"] in ("reliable", "uncertain")):
                mp = prop[hid].get(t - 1, np.zeros_like(fov)) & fov
                valid = _safe_masks(tool.get(t - 1, np.zeros_like(fov)),
                                    tool.get(t, np.zeros_like(fov)), fov)
                x0, y0 = tips[t - 1]
                near = valid & mp & _circle_region(xx, yy, x0, y0, n_in, n_out)
                ring = valid & _circle_region(xx, yy, x0, y0, r_in, r_out)
                if near.sum() >= fcfg.min_near and ring.sum() >= fcfg.min_reference:
                    lo = float(np.median(resid[t][near]))
                    su = float(np.median(resid[t][ring]))
                    row.update(local_residual=lo, surround_residual=su, excess_residual=lo - su)
            # D. association duration
            near_now = prox_d <= near_px
            if tip_ok:
                run_len[hid] = run_len[hid] + 1 if near_now else 0
            row["assoc_run_frames"] = run_len[hid]
            # E. tracking confidence flags
            tf = []
            if not row["present"]:
                tf.append("lost")
            if t > first and row["present"]:
                ar = row["area_ratio_prev"]
                if ar > tcfg.area_jump or ar < 1 / tcfg.area_jump:
                    tf.append("area_jump")
                if row["mc_iou_prev"] == row["mc_iou_prev"] and row["mc_iou_prev"] < tcfg.drift_iou:
                    tf.append("possible_drift")
            others = [prop[o["hid"]].get(t, np.zeros_like(fov)) & fov for o in hyps if o["hid"] != hid]
            row["max_iou_other_hyp"] = max([ats._iou(m, o) for o in others], default=0.0)
            if row["max_iou_other_hyp"] > tcfg.merge_iou:
                tf.append("merged_with_other_hypothesis")
            row["tracking_flags"] = ";".join(tf)
            # Independent mask at this frame, for comparison
            im = indep.get(t)
            row["iou_with_independent"] = ats._iou(im, m) if im is not None else float("nan")

            # Normalized heuristic scores (0..1, NaN = no evidence)
            iou_for_track = (row["mc_iou_prev"] if row["mc_iou_prev"] == row["mc_iou_prev"]
                             else row["raw_iou_prev"])
            row["s_proximity"] = (math.exp(-prox_d / prox_scale)
                                  if prox_d == prox_d and prox_scale > 0 else float("nan"))
            row["s_motion"] = (min(max(row["excess_residual"] / tcfg.motion_scale_px, 0.0), 1.0)
                               if row["excess_residual"] == row["excess_residual"] else float("nan"))
            row["s_tracking"] = (iou_for_track * _sig(row["object_score_logit"])
                                 if row["present"] else 0.0)
            row["s_duration"] = min(run_len[hid] / tcfg.dur_full, 1.0) if tip_ok else float("nan")
            row["s_segmentation"] = h["sam_score"] * (h["stability"] if h["stability"] == h["stability"] else 0)
            num = den = 0.0
            for k, wgt in tcfg.weights.items():
                v = row[f"s_{k}"]
                if v == v:
                    num += wgt * v
                    den += wgt
            row["association_score"] = num / den if den else float("nan")
            row["evidence_weight"] = den
            rows.append(row)
    return rows


def decide(rows, hyps, seq, tipq, tcfg):
    """Per-frame temporal decision with smoothing and switch hysteresis.

    Scores are smoothed with an EMA. The EMA is updated whenever the frame
    has any tip-derived evidence (proximity and duration need this frame's
    tip; residual motion needs the previous frame's tip). Without any, the
    previous decision is held ("hold") rather than re-decided from tracking
    and segmentation confidence alone. A target switch is accepted only after the
    new leader wins for switch_persist consecutive frames; until then the
    frame is reported as ambiguous ("pending switch"), not as a failure.
    """
    first, last = seq
    ema = {h["hid"]: None for h in hyps}
    current, pending, pending_n = None, None, 0
    out = []
    for t in range(first, last + 1):
        frame_rows = {r["hypothesis"]: r for r in rows if r["frame"] == t}
        tip_ok = any(r[k] == r[k] for r in frame_rows.values()
                     for k in ("s_proximity", "s_motion", "s_duration"))
        if tip_ok:
            for hid, r in frame_rows.items():
                s = r["association_score"]
                if s == s:
                    ema[hid] = s if ema[hid] is None else (
                        tcfg.ema_alpha * s + (1 - tcfg.ema_alpha) * ema[hid])
        for hid, r in frame_rows.items():
            r["temporal_score"] = ema[hid] if ema[hid] is not None else float("nan")
            if not r["present"]:
                ema[hid] = 0.0 if ema[hid] is not None else None
        ranked = sorted(((e, hid) for hid, e in ema.items() if e is not None), reverse=True)
        if not tip_ok:
            outcome, note = ("hold", "no tip-derived evidence this frame; previous decision held")
        elif not ranked or ranked[0][0] < tcfg.min_score:
            outcome, note, current = "none", "no hypothesis reaches min_score", None
        elif len(ranked) > 1 and ranked[0][0] - ranked[1][0] < tcfg.margin:
            outcome, note = "ambiguous", f"{ranked[0][1]} vs {ranked[1][1]} within margin"
        else:
            leader = ranked[0][1]
            if current is None or leader == current:
                current, pending, pending_n = leader, None, 0
                outcome = "selected"
                note = ("only hypothesis: passes min_score, but there is no competing "
                        "structure to compare against" if len(hyps) == 1 else "")
            else:
                pending_n = pending_n + 1 if pending == leader else 1
                pending = leader
                if pending_n >= tcfg.switch_persist:
                    note = f"switch {current}->{leader} (evidence persisted {pending_n} frames)"
                    current, pending, pending_n = leader, None, 0
                    outcome = "selected"
                else:
                    outcome, note = "ambiguous", f"pending switch {current}->{leader}"
        out.append({"frame": t, "outcome": outcome, "selected": current if outcome in
                    ("selected", "hold") else "", "note": note,
                    **{f"temporal_{hid}": (round(e, 4) if e is not None else "") for hid, e in ema.items()}})
    return out


# --------------------------------------------------------------------------
# visualization


def _crop_box(fov, pad=8):
    ys, xs = np.nonzero(fov)
    return (max(xs.min() - pad, 0), min(xs.max() + pad, fov.shape[1]),
            max(ys.min() - pad, 0), min(ys.max() + pad, fov.shape[0]))


def _overlay(img, mask, rgb, alpha=0.45, fill=True):
    out = img.copy()
    if mask is not None and mask.any():
        if fill:
            out[mask] = ((1 - alpha) * out[mask] + alpha * np.array(rgb)).astype(np.uint8)
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, tuple(int(c) for c in rgb), 2)
    return out


def _panel(img_rgb, box, lines, height=360, caption_h=104):
    x0, x1, y0, y1 = box
    crop = img_rgb[y0:y1, x0:x1]
    scale = height / crop.shape[0]
    crop = cv2.resize(crop, (int(crop.shape[1] * scale), height), interpolation=cv2.INTER_AREA)
    cap = np.full((caption_h, crop.shape[1], 3), 255, np.uint8)
    for i, (text, color) in enumerate(lines[:6]):
        cv2.putText(cap, text, (6, 16 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    color, 1, cv2.LINE_AA)
    return np.vstack([crop, cap])


def _fmt(v, f="{:.2f}"):
    return f.format(v) if isinstance(v, (int, float)) and v == v else "-"


def render_frame(t, frames, tool, tips, tipq, contours, hyps, prop, indep, rows, decision,
                 fov, box):
    rgb = cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB)
    by_h = {r["hypothesis"]: r for r in rows if r["frame"] == t}
    tq = tipq[t]
    p1 = _overlay(rgb, tool.get(t), TOOL_RGB, 0.4)
    tip_col = {"reliable": (255, 230, 0), "uncertain": (255, 150, 0)}.get(tq["status"], (230, 0, 0))
    if t in tips:
        cv2.drawMarker(p1, tuple(map(int, tips[t])), tip_col,
                       cv2.MARKER_STAR if tq["status"] != "unreliable" else cv2.MARKER_TILTED_CROSS,
                       28, 3, cv2.LINE_AA)
    if tq.get("alt_tip"):
        cv2.circle(p1, tq["alt_tip"], 14, (255, 0, 255), 2, cv2.LINE_AA)
    con = contours.get(t)
    if con and con["xs"] is not None:
        cm = np.zeros(fov.shape, bool)
        cm[con["ys"], con["xs"]] = True
        p1[pg.dilate(cm, 2)] = (255, 0, 255)
    panels = [_panel(p1, box, [
        (f"frame {t}  ORIGINAL + SAM3 tool", (0, 0, 0)),
        (f"tip: {tq['status'].upper()}", (0, 0, 0) if tq["status"] == "reliable" else (200, 0, 0)),
        (", ".join(tq["flags"])[:52], (120, 0, 0)),
        ("magenta circle = farther skeleton endpoint" if tq.get("alt_tip") else "", (120, 0, 120)),
    ])]
    for k, h in enumerate(hyps):
        r = by_h[h["hid"]]
        img = _overlay(rgb, prop[h["hid"]].get(t, np.zeros_like(fov)) & fov, HYP_RGB[k])
        panels.append(_panel(img, box, [
            (f"{h['hid']}  {h['candidate_id']}", (0, 0, 0)),
            (f"measured: area {r['area_frac']:.1%}  contour {_fmt(r['contour_to_mask_px'], '{:.0f}')}px"
             f"  tip {_fmt(r['tip_to_mask_px'], '{:.0f}')}px", (0, 0, 0)),
            (f"measured: IoU prev raw {_fmt(r['raw_iou_prev'])} mc {_fmt(r['mc_iou_prev'])}", (0, 0, 0)),
            (f"measured: excess residual {_fmt(r['excess_residual'])} px", (0, 0, 0)),
            (f"heuristic: track {_fmt(r['s_tracking'])}  assoc {_fmt(r['association_score'])}", (0, 70, 160)),
            (r["tracking_flags"][:52], (200, 0, 0)),
        ]))
    sel = decision["selected"]
    img = rgb.copy()
    if sel:
        k = [h["hid"] for h in hyps].index(sel)
        img = _overlay(img, prop[sel].get(t, np.zeros_like(fov)) & fov, HYP_RGB[k], 0.35)
    if indep.get(t) is not None:
        img = _overlay(img, indep[t], (255, 255, 255), fill=False)
    rs = by_h.get(sel) if sel else None
    panels.append(_panel(img, box, [
        ("TEMPORAL (fill) vs INDEPENDENT (white)", (0, 0, 0)),
        (f"decision: {decision['outcome']} {sel}", (0, 70, 160)),
        (decision["note"][:52], (90, 90, 90)),
        (f"contour {_fmt(rs['contour_to_mask_px'], '{:.0f}')}px  tip {_fmt(rs['tip_to_mask_px'], '{:.0f}')}px"
         f"  mcIoU {_fmt(rs['mc_iou_prev'])}"
         if rs else "", (0, 0, 0)),
        (f"excess residual {_fmt(rs['excess_residual'])}px" if rs else "", (0, 0, 0)),
        ("independent: none" if indep.get(t) is None else "", (200, 0, 0)),
    ]))
    return np.hstack(panels)


def write_video(path, frames_rgb, fps):
    h, w = frames_rgb[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames_rgb:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


def plot_scores(path, rows, decisions, hyps, seq):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first, last = seq
    ts = list(range(first, last + 1))
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), dpi=110, layout="constrained")
    series = [("contour_to_mask_px", "MEASURED: instrument-to-mask distance (px)\n"
               "solid = distal contour, dashed = skeleton tip", ax[0, 0]),
              ("excess_residual", "MEASURED: excess residual motion near tip (px/frame)", ax[0, 1]),
              ("association_score", "HEURISTIC: per-frame association score", ax[1, 0]),
              ("temporal_score", "HEURISTIC: temporally smoothed score (decision input)", ax[1, 1])]
    for key, title, a in series:
        for k, h in enumerate(hyps):
            v = [next((r[key] for r in rows if r["frame"] == t and r["hypothesis"] == h["hid"]),
                      np.nan) for t in ts]
            v = [x if isinstance(x, (int, float)) else np.nan for x in v]
            a.plot(ts, v, "-o", color=np.array(HYP_RGB[k]) / 255, label=h["hid"], lw=2, ms=5)
            if key == "contour_to_mask_px":
                vt = [next((r["tip_to_mask_px"] for r in rows
                            if r["frame"] == t and r["hypothesis"] == h["hid"]), np.nan) for t in ts]
                a.plot(ts, vt, "--", color=np.array(HYP_RGB[k]) / 255, lw=1.2, alpha=0.8)
        a.set_title(title, fontsize=9, loc="left")
        a.set_xticks(ts)
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    for a in ax[1]:
        a.set_ylim(-0.02, 1.02)
        for d in decisions:
            c = {"selected": None, "ambiguous": "#fde68a", "none": "#fecaca", "hold": "#e5e7eb"}[d["outcome"]]
            if c:
                a.axvspan(d["frame"] - 0.5, d["frame"] + 0.5, color=c, alpha=0.6, lw=0, zorder=0)
    ax[0, 0].legend(fontsize=8, frameon=False)
    ax[1, 1].text(0.0, -0.16, "shading: yellow = ambiguous, red = none, grey = hold (tip unreliable)",
                  transform=ax[1, 1].transAxes, fontsize=8, color="#555")
    fig.suptitle(f"Sequence {first}-{last}: measured signals (top) vs heuristic scores (bottom)",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_iou(path, rows, hyps, seq, indep_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first, last = seq
    ts = list(range(first + 1, last + 1))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), dpi=110, layout="constrained")
    for a, prefix, title in ((ax[0], "prev", "IoU with previous frame"),
                             (ax[1], "init", f"IoU with frame {first} (init)")):
        for k, h in enumerate(hyps):
            col = np.array(HYP_RGB[k]) / 255
            for kind, ls in (("raw", "--"), ("mc", "-")):
                v = [next((r[f"{kind}_iou_{prefix}"] for r in rows
                           if r["frame"] == t and r["hypothesis"] == h["hid"]), np.nan) for t in ts]
                a.plot(ts, v, ls, marker="o", color=col, ms=4,
                       label=f"{h['hid']} {'motion-comp.' if kind == 'mc' else 'raw'}")
        if prefix == "prev" and indep_rows:
            for kind, ls in (("raw", "--"), ("mc", "-")):
                v = [next((r[f"{kind}_iou_prev"] for r in indep_rows if r["frame"] == t), np.nan)
                     for t in ts]
                a.plot(ts, v, ls, marker="s", color="black", ms=4,
                       label=f"independent {'motion-comp.' if kind == 'mc' else 'raw'}")
        a.set_ylim(-0.02, 1.02)
        a.set_xticks(ts)
        a.set_title(title + " (dashed raw, solid motion-compensated)", fontsize=9, loc="left")
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=7, frameon=False, ncol=2)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# sequence experiment


def independent_rows(seq, indep, reg, fov, hyps, prop):
    """Consistency of the independently selected masks (method A)."""
    first, last = seq
    out = []
    for t in range(first, last + 1):
        m = indep.get(t)
        row = {"frame": t, "has_mask": m is not None,
               "area_frac": float(m.sum() / fov.sum()) if m is not None else float("nan")}
        prev = indep.get(t - 1) if t > first else None
        if m is not None and prev is not None:
            row["raw_iou_prev"] = ats._iou(prev, m)
            M = reg.get(t, (None,))[0]
            row["mc_iou_prev"] = ats._iou(warp_mask(prev, M) & fov, m) if M is not None else float("nan")
        else:
            row["raw_iou_prev"] = row["mc_iou_prev"] = float("nan")
        best, best_iou = "other", 0.0
        for h in hyps:
            iou = ats._iou(prop[h["hid"]].get(t, np.zeros_like(fov)) & fov, m) if m is not None else 0.0
            row[f"iou_{h['hid']}"] = iou
            if iou > best_iou:
                best, best_iou = h["hid"], iou
        row["matches"] = "none" if m is None else (best if best_iou >= 0.3 else "other")
        out.append(row)
    return out


def _mean(v):
    v = [x for x in v if isinstance(x, (int, float)) and x == x]
    return float(np.mean(v)) if v else float("nan")


def comparison_table(seq, indep_r, rows, decisions, hyps, tipq):
    first, last = seq
    h1 = [r for r in rows if r["hypothesis"] == "H1"] if hyps else []
    a_labels = [r["matches"] for r in indep_r]
    a_switch = sum(1 for a, b in zip(a_labels, a_labels[1:]) if a != b)
    sel = [d["selected"] for d in decisions]
    c_switch = sum(1 for a, b in zip(sel, sel[1:]) if a and b and a != b)
    areas_a = [r["area_frac"] for r in indep_r if r["has_mask"]]
    areas_b = [r["area_frac"] for r in h1 if r["present"]]
    bad_tips = [t for t in range(first, last + 1) if tipq[t]["status"] == "unreliable"]

    def cv(v):
        return float(np.std(v) / np.mean(v)) if len(v) > 1 and np.mean(v) > 0 else float("nan")

    return [
        ("Frames with a mask", f"{sum(r['has_mask'] for r in indep_r)}/{len(indep_r)}",
         f"{sum(r['present'] for r in h1)}/{len(h1)}", "-"),
        ("Mean IoU with previous frame (raw)", _fmt(_mean([r["raw_iou_prev"] for r in indep_r])),
         _fmt(_mean([r["raw_iou_prev"] for r in h1 if r["frame"] > first])), "-"),
        ("Mean IoU with previous frame (motion-compensated)",
         _fmt(_mean([r["mc_iou_prev"] for r in indep_r])),
         _fmt(_mean([r["mc_iou_prev"] for r in h1 if r["frame"] > first])), "-"),
        ("Area coefficient of variation", _fmt(cv(areas_a)), _fmt(cv(areas_b)), "-"),
        ("Structure changes between frames",
         f"{a_switch} ({' > '.join(a_labels)})", "0 by construction (identity kept)",
         f"{c_switch} target switch(es)"),
        ("Frames using an unreliable tip", f"{len([t for t in bad_tips])} {bad_tips or ''}",
         "0 (tip used only at init)", "0 (unreliable tips excluded)"),
        ("Tracking flags (H1)", "-", "; ".join(sorted({f for r in h1 for f in
                                                       r["tracking_flags"].split(";") if f})) or "none", "-"),
        ("Final target", indep_r[-1]["matches"] if indep_r else "-", "H1",
         f"{decisions[-1]['outcome']} {decisions[-1]['selected']}" if decisions else "-"),
    ]


def run_sequence(seq, data, ipred, vpred, out_dir, pcfg, ecfg, tcfg):
    frames, tool, tips, fov = data
    first, last = seq
    sdir = os.path.join(out_dir, f"seq_{first:03d}_{last:03d}")
    os.makedirs(sdir, exist_ok=True)
    geom = pg.fit_fov_circle(fov, pcfg.center_ratio, pcfg.sector_offset_deg)
    gray = {t: cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY)
            for t in range(max(first - 1, 0), last + 1)}
    pq = None

    tipq, reg, tip_ok, contours = tip_and_contour(frames, gray, tool, tips, fov, geom,
                                                  first, last, pcfg, tcfg)

    if first not in tool:
        msg = (f"ERROR: frame {first} has no SAM3 tool mask, so no tissue hypotheses "
               "can be initialized. Frame numbers index the video given with --video; "
               "check that this sequence matches that video's frame rate.")
        print(msg)
        return ({"sequence": f"{first}:{last}", "status": msg, "tip_quality": tipq},
                [], [], [], None)

    # Independent segmentation of every frame (method A).
    indep, indep_info = {}, {}
    for t in range(first, last + 1):
        seg, reason = segment_frame(ipred, frames, tool, tips, fov, t, pcfg, ecfg, tcfg)
        if seg is None:
            indep_info[t] = {"status": reason}
            continue
        r, i = seg["best"]
        indep[t] = r.masks[i] & fov
        c = r.candidates[i]
        indep_info[t] = {"status": "ok", "candidate_id": ats.candidate_id(seg["ctx"], r, i),
                         "flags": c["flags"], "sam_score": c["sam_score"],
                         "area_frac": c["area_frac"], "tip_status": tipq[t]["status"]}
        if t == first:
            pq = seg

    summary = {"sequence": f"{first}:{last}", "tip_quality": tipq,
               "independent": indep_info}
    if pq is None:
        summary["status"] = (f"ERROR: no tissue candidates on frame {first}: "
                             f"{indep_info[first]['status']}")
        print(summary["status"])
        return summary, [], [], [], None
    if tipq[first]["status"] == "unreliable":
        summary["status"] = (f"tip on frame {first} is unreliable ({tipq[first]['flags']}); "
                             "hypotheses not initialized from it")
        return summary, [], [], [], None

    contour0 = contours[first]
    summary["init_contour"] = {k: v for k, v in contour0.items() if k not in ("xs", "ys")}
    hyps, groups, stats, passing = select_hypotheses(pq, contour0, tcfg)
    summary["hypotheses"] = [{k: v for k, v in h.items() if k != "mask"} for h in hyps]
    summary["groups"] = [{"id": g["id"], "size": len(g["members"]),
                          "members": g["members"]} for g in groups]
    summary["selection_stats"] = stats
    # Saved before any early return so a failed initialization still explains itself.
    figure_geometry(os.path.join(sdir, f"geometry_frame_{first:03d}.png"), pq, contour0,
                    tipq[first]["status"], passing, stats, tcfg)
    with open(os.path.join(sdir, "selection_stats.json"), "w") as f:
        json.dump(stats, f, indent=1, default=float)
    if len(hyps) < 2:
        summary["warning"] = f"only {len(hyps)} valid tissue hypothesis on frame {first}"
    if not hyps:
        summary["status"] = ("no valid hypothesis (see geometry diagnostic and "
                             "selection_stats.json)")
        return summary, [], [], [], None

    prop, logits = propagate(vpred, frames, first, last, hyps, out_dir)
    rows = compute_signals(seq, hyps, prop, logits, indep, reg, tipq, contours, gray, tool,
                           tips, fov, geom, tcfg)
    decisions = decide(rows, hyps, seq, tipq, tcfg)
    indep_r = independent_rows(seq, indep, reg, fov, hyps, prop)
    summary["decisions"] = decisions
    summary["comparison"] = comparison_table(seq, indep_r, rows, decisions, hyps, tipq)
    summary["independent_rows"] = indep_r
    summary["status"] = "ok"

    # Masks
    for h in hyps:
        cdir = os.path.join(sdir, "candidates")
        os.makedirs(cdir, exist_ok=True)
        cv2.imwrite(os.path.join(cdir, f"{h['hid']}_{h['candidate_id']}.png"),
                    h["mask"].astype(np.uint8) * 255)
        pdir = os.path.join(sdir, "propagated", h["hid"])
        os.makedirs(pdir, exist_ok=True)
        for t, m in prop[h["hid"]].items():
            cv2.imwrite(os.path.join(pdir, f"frame_{t:03d}.png"), (m & fov).astype(np.uint8) * 255)
    idir = os.path.join(sdir, "independent")
    os.makedirs(idir, exist_ok=True)
    for t, m in indep.items():
        cv2.imwrite(os.path.join(idir, f"frame_{t:03d}.png"), m.astype(np.uint8) * 255)

    # Figures and video
    box = _crop_box(fov)
    comps = [render_frame(t, frames, tool, tips, tipq, contours, hyps, prop, indep, rows,
                          decisions[t - first], fov, box) for t in range(first, last + 1)]
    write_video(os.path.join(sdir, "comparison.mp4"), comps, tcfg.video_fps)
    keys = list(range(first, last + 1))
    if len(keys) > 8:
        keys = [keys[int(round(i))] for i in np.linspace(0, len(keys) - 1, 8)]
    sheet = np.vstack([comps[t - first] for t in keys])
    cv2.imwrite(os.path.join(sdir, "contact_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    plot_scores(os.path.join(sdir, "association_scores.png"), rows, decisions, hyps, seq)
    plot_iou(os.path.join(sdir, "iou_raw_vs_motion_comp.png"), rows, hyps, seq, indep_r)

    # Frames for optional manual annotation (never read back by the pipeline).
    adir = os.path.join(out_dir, "annotation_frames")
    os.makedirs(adir, exist_ok=True)
    for t in sorted({first, (first + last) // 2, last}):
        cv2.imwrite(os.path.join(adir, f"frame_{t:03d}.png"), frames[t])

    write_rows(os.path.join(sdir, "per_frame_metrics.csv"), rows)
    write_rows(os.path.join(sdir, "decisions.csv"), decisions)
    write_rows(os.path.join(sdir, "independent.csv"), indep_r)
    return summary, rows, decisions, indep_r, hyps


def write_rows(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def summary_markdown(results, tcfg, fps):
    L = ["# Temporal tissue tracking: experiment summary", "",
         "Measured quantities (distances, IoU, residual motion, SAM2 scores) are "
         "kept apart from heuristic scores (s_*, association/temporal score, decisions). "
         f"Heuristic weights: {tcfg.weights}. Decision: EMA alpha {tcfg.ema_alpha}, "
         f"min score {tcfg.min_score}, margin {tcfg.margin}, switch after "
         f"{tcfg.switch_persist} frames. Frames are the video's real {fps:g} fps frames; "
         "nothing is interpolated.", "",
         f"Proximity metric: **{tcfg.proximity}** "
         + ("(distal contact contour, gate "
            f"{tcfg.contact_gate_mult} x local tool width)" if tcfg.proximity == "contour"
            else f"(skeleton tip point, gate {tcfg.near_tip_frac} x FOV radius)"), ""]
    for s in results:
        L += [f"## Sequence {s['sequence']}", "", f"Status: {s.get('status')}", ""]
        if s.get("warning"):
            L += [f"**Warning:** {s['warning']}", ""]
        L += ["### Tip quality", "", "| Frame | Status | Flags |", "|---|---|---|"]
        for t, q in s["tip_quality"].items():
            L.append(f"| {t} | {q['status']} | {', '.join(q['flags']) or '-'} |")
        L.append("")
        if s.get("hypotheses"):
            L += ["### Hypotheses (initial frame)", "",
                  "| ID | Candidate | Area | SAM2 score | Stability | Group size | Regions "
                  "| Tip→mask | Contour→mask |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for h in s["hypotheses"]:
                L.append(f"| {h['hid']} | `{h['candidate_id']}` | {h['area_frac']:.1%} | "
                         f"{h['sam_score']:.2f} | {_fmt(h['stability'])} | {h['group_size']} | "
                         f"{' '.join(map(str, h['regions_spanned']))} | "
                         f"{_fmt(h['init_tip_to_mask_px'], '{:.0f}')}px | "
                         f"{_fmt(h['init_contour_to_mask_px'], '{:.0f}')}px |")
            L.append("")
        st = s.get("selection_stats")
        if st:
            c0 = s.get("init_contour", {})
            L += ["### Initialization candidate filtering", "",
                  f"Distal contour on frame {s['sequence'].split(':')[0]}: {c0.get('status')} "
                  f"{c0.get('flags') or ''}, local tool width {_fmt(c0.get('width'), '{:.0f}')}px.", "",
                  "| Step | Count |", "|---|---|",
                  f"| Candidates (config B, k ≤ max) | {st['candidates']} |",
                  f"| Failed segmentation-quality checks | {st['quality_fail']} "
                  f"({st['quality_fail_by_flag']}) |",
                  f"| Passed quality checks | {st['quality_pass']} |",
                  f"| ...would pass OLD tip gate (≤ {st['tip_gate_px']:.0f}px) | {st['pass_tip_gate']} |",
                  f"| ...would pass NEW contour gate (≤ {st['contour_gate_px']:.0f}px) | "
                  f"{st['pass_contour_gate']} |",
                  f"| Rejected by the active gate ({st['gate_mode']}) | {st['gate_rejected']} |",
                  f"| Distinct regions after IoU grouping | {st['distinct_groups']} |", ""]
        if s.get("comparison"):
            L += ["### Methods", "",
                  "| Metric | A: independent | B: propagation (H1) | C: multi-hypothesis |",
                  "|---|---|---|---|"]
            L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in s["comparison"]]
            L += ["", "### Per-frame decisions (method C)", "",
                  "| Frame | Outcome | Selected | Temporal scores | Note |", "|---|---|---|---|---|"]
            for d in s["decisions"]:
                ts = " ".join(f"{k[9:]}={v}" for k, v in d.items() if k.startswith("temporal_"))
                L.append(f"| {d['frame']} | {d['outcome']} | {d['selected'] or '-'} | {ts} | {d['note'] or '-'} |")
            L += ["", "### Independent masks vs propagated hypotheses (IoU)", "",
                  "| Frame | Matches | " + " | ".join(h["hid"] for h in s["hypotheses"]) + " |",
                  "|---|---|" + "---|" * len(s["hypotheses"])]
            for r in s["independent_rows"]:
                L.append(f"| {r['frame']} | {r['matches']} | " + " | ".join(
                    _fmt(r.get(f"iou_{h['hid']}")) for h in s["hypotheses"]) + " |")
            L.append("")
    return "\n".join(L)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default="media/test_clip_2.mp4")
    p.add_argument("--sequences", nargs="+", default=None,
                   help="first:last frame pairs; the first frame initializes (default: one "
                        "sequence per usable step-1 tool interval, from its first frame "
                        "tracking can start on to its end)")
    p.add_argument("--output", default="results/temporal_tracking")
    p.add_argument("--mask-cache", default=None)
    p.add_argument("--sam2-ckpt", default=ats.DEFAULT_SAM2_CKPT)
    p.add_argument("--sam2-cfg", default=ats.DEFAULT_SAM2_CFG)
    p.add_argument("--device", default="cuda")
    p.add_argument("--weights", default=None,
                   help='JSON, e.g. \'{"proximity":0.3,"motion":0.25,"tracking":0.2,'
                        '"duration":0.15,"segmentation":0.1}\'')
    p.add_argument("--max-sector-negs", type=int, default=2)
    p.add_argument("--proximity", choices=("contour", "tip"), default="contour",
                   help="instrument-to-tissue distance: distal contact contour (default) "
                        "or the skeleton tip point (earlier metric, for comparison)")
    p.add_argument("--video-fps", type=float, default=1.0,
                   help="playback rate of the comparison videos (not the analysis rate)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import torch
    analyze_clip = importlib.import_module("01_tool_mask").analyze_clip

    seqs = []
    for s in args.sequences or []:
        a, b = (int(v) for v in s.split(":"))
        if b <= a:
            raise SystemExit(f"sequence {s}: last frame must follow the first")
        seqs.append((a, b))
    pcfg = pg.PromptConfig()
    ecfg = ats.EvalConfig()
    tcfg = TrackConfig(max_sector_negs=args.max_sector_negs, video_fps=args.video_fps,
                       proximity=args.proximity)
    if args.weights:
        tcfg.weights = {**tcfg.weights, **json.loads(args.weights)}

    tool_mask = importlib.import_module("01_tool_mask")
    cache = args.mask_cache or tool_mask.cache_path(args.video)
    frames, fps, tool, tips, fov = analyze_clip(args.video, mask_cache=cache)
    if not seqs:
        intervals = tool_mask.load_intervals(args.video, os.path.dirname(cache))
        print(f"sequences from step 1's tool intervals ({len(intervals)} intervals):")
        starts, _ = interval_start_frames(frames, tool, tips, fov, intervals, pcfg, tcfg)
        seqs = [(s["start_frame"], s["end_frame"]) for s in starts]
        if not seqs:
            raise SystemExit("no tool interval has a frame to start tissue tracking from")
        print("sequences: " + " ".join(f"{a}:{b}" for a, b in seqs))
    for a, b in seqs:
        if not (0 <= a < b < len(frames)):
            raise SystemExit(f"sequence {a}:{b} outside 0..{len(frames) - 1}")
    os.makedirs(args.output, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    ipred = ats.load_sam2(args.sam2_cfg, args.sam2_ckpt, args.device)
    vpred = load_video_predictor(args.sam2_cfg, args.sam2_ckpt, args.device)

    results, all_rows = [], []
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        if args.device.startswith("cuda"):
            stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
        for seq in seqs:
            print(f"sequence {seq[0]}:{seq[1]}")
            summary, rows, decisions, indep_r, hyps = run_sequence(
                seq, (frames, tool, tips, fov), ipred, vpred, args.output, pcfg, ecfg, tcfg)
            results.append(summary)
            all_rows += rows

    write_rows(os.path.join(args.output, "per_frame_metrics.csv"), all_rows)
    md = summary_markdown(results, tcfg, fps)
    with open(os.path.join(args.output, "summary.md"), "w") as f:
        f.write(md)
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(results, f, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    print(md)


if __name__ == "__main__":
    main()
