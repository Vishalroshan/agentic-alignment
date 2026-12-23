#!/usr/bin/env python
"""Tool-guided automatic tissue segmentation with SAM2 on single frames.

For each requested frame, positive points are placed just beyond the SAM3
instrument tip, negative points are generated automatically, and the SAM2
image predictor is run under three prompting strategies:

    pos_only  positive point alone (baseline)
    A         conservative: positive + negatives on the instrument centerline
              (A1), optionally + negatives inside SAM2 proposals that are
              spatially separate from every positive and the tip (A2)
    B         nine-region-guided: A1's prompts + sector negatives added one at
              a time, farthest region first (B1, B2, ... BN). B0 == A1, so
              the progression isolates the effect of the sector negatives.

Every mask candidate (3 per run, multimask) is scored with automatic
diagnostics and flagged for obvious failures. Ranking never prefers a mask
for being small, and the top candidate is not assumed to be the complete
anatomical structure: several plausible masks are kept per strategy.

Usage (in the tis_seg env):
    python auto_tissue_segmentation.py --video media/test_clip_1_15fps.mp4 \\
        --output results/tissue_segmentation
    python auto_tissue_segmentation.py --video media/test_clip_2.mp4 \\
        --frames 11 15 16 41 42 43 --output results/tissue_segmentation

    --frames         default: the frame each usable step-1 tool interval
                     starts tissue tracking from (temporal_tissue_tracking)
    --prompts-only   prompt generation and figures without SAM2 inference
    --details        also write compare.png, gallery, masks, CSVs and summaries

Output: frame_<n>/1_frame.png ... 8_config_B.png (one image per step, its
description underneath) and final_candidates/frame_<n>.png (the frame with
the final, best configuration-B, tissue mask overlaid).

Reuses 01_tool_mask.analyze_clip and its SAM3 mask cache; SAM3 only runs if the
cache is missing. No video propagation: frames are processed independently.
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
import sys
import time
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

import prompt_geometry as pg

SAM2_REPO = os.environ.get("SAM2_REPO", os.path.expanduser("~/models/sam2_repo"))
DEFAULT_SAM2_CKPT = os.path.join(SAM2_REPO, "checkpoints", "sam2.1_hiera_large.pt")
DEFAULT_SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"

HARD_FLAGS = {"empty", "whole_fov", "pos_outside_mask", "tool_overlap"}
SOFT_FLAGS = {"unstable", "fragmented", "neg_inside_mask", "possible_truncation",
              "neg_conflicts_target", "metal_like", "low_score"}
STRATEGIES = ("pos_only", "A", "B")
STRATEGY_OF = {"pos_only": "pos_only", "A1": "A", "A2": "A", "B": "B"}


@dataclass
class EvalConfig:
    # Mask covering more of the FOV = failure. Every mask above ~70% on
    # test_clip_2 merged several structures, so 0.85 was too lenient.
    whole_fov_frac: float = 0.70
    low_score: float = 0.5
    # SAM2's own max_sprinkle_area / max_hole_area postprocessing needs its
    # CUDA extension; this does the same with OpenCV. Fraction of FOV area.
    cleanup_frac: float = 0.001
    empty_frac: float = 0.002
    max_tool_overlap: float = 0.10   # fraction of the mask on the SAM3 tool
    unstable_iou: float = 0.75
    stability_frac: float = 0.02     # prompt jitter, fraction of FOV radius
    fragment_min_frac: float = 0.02  # ignore components smaller than this
    metal_flag_frac: float = 0.15
    region_span_frac: float = 0.05   # a region counts if it holds this much
    trunc_lost_frac: float = 0.15
    collapse_lost_frac: float = 0.5
    trunc_edge_ratio: float = 0.75
    proposal_min_score: float = 0.85
    proposal_max_area_frac: float = 0.25
    proposal_tip_clear_frac: float = 0.10
    n_proposals: int = 2
    top_k: int = 3


@dataclass
class FrameContext:
    idx: int
    frame_bgr: np.ndarray
    rgb: np.ndarray
    tool: np.ndarray
    tip: tuple
    fov: np.ndarray
    geom: pg.FovGeometry
    quality: dict
    grad: np.ndarray
    grad_ref: float
    shaft: pg.ShaftEstimate
    point_ok: np.ndarray             # where a jittered positive may land
    fov_area: int


@dataclass
class Run:
    hyp: str
    config: str                      # pos_only | A1 | A2 | B
    k: int                           # number of sector negatives (B only)
    points: list
    masks: np.ndarray = None         # (3, H, W) bool
    scores: np.ndarray = None
    stability: np.ndarray = None
    candidates: list = field(default_factory=list)
    selected: int = None             # index into candidates


# --------------------------------------------------------------------------
# inputs


def build_frame_context(frames, masks_by_frame, tips_by_frame, fov_mask, idx,
                        pcfg):
    """Validate one frame's inputs and precompute what every step needs.

    Returns (FrameContext, None) or (None, reason) for frames that cannot be
    prompted (no tool, no tip, unusable mask).
    """
    if not 0 <= idx < len(frames):
        return None, f"frame {idx} out of range 0..{len(frames) - 1}"
    frame = frames[idx]
    if frame.ndim != 3 or frame.shape[2] != 3:
        return None, f"frame {idx} has shape {frame.shape}, expected HxWx3"
    h, w = frame.shape[:2]
    if fov_mask.shape != (h, w):
        return None, f"FOV mask {fov_mask.shape} != frame {(h, w)}"
    if idx not in masks_by_frame:
        return None, "no SAM3 tool mask"
    tool = masks_by_frame[idx].astype(bool)
    if tool.shape != (h, w):
        return None, f"tool mask {tool.shape} != frame {(h, w)}"
    if idx not in tips_by_frame:
        return None, "no tool-tip estimate (mask too small or no skeleton)"
    tip = tuple(int(v) for v in tips_by_frame[idx])
    if not (0 <= tip[0] < w and 0 <= tip[1] < h):
        return None, f"tip {tip} outside the {w}x{h} frame"

    geom = pg.fit_fov_circle(fov_mask, pcfg.center_ratio, pcfg.sector_offset_deg)
    shaft = pg.estimate_shaft(tool, tip, geom, pcfg)
    if shaft is None:
        return None, "too little tool mask near the tip to estimate the shaft"

    quality = pg.pixel_quality_masks(frame, fov_mask, pcfg)
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    inner = pg.erode(fov_mask, 0.03 * geom.radius)
    point_ok = (inner & ~pg.dilate(tool, max(pcfg.pos_tool_margin_frac * geom.radius,
                                             0.25 * shaft.width)))
    return FrameContext(
        idx=idx, frame_bgr=frame, rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        tool=tool, tip=tip, fov=fov_mask.astype(bool), geom=geom,
        quality=quality, grad=grad, grad_ref=float(np.percentile(grad[inner], 75)),
        shaft=shaft, point_ok=point_ok, fov_area=int(fov_mask.sum()),
    ), None


# --------------------------------------------------------------------------
# SAM2


def load_sam2(cfg_file, ckpt, device):
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"SAM2 checkpoint not found: {ckpt}")
    try:
        import sam2  # noqa: F401
    except ImportError:
        sys.path.insert(0, SAM2_REPO)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    model = build_sam2(cfg_file, ckpt, device=device)
    return SAM2ImagePredictor(model)


def clean_mask(mask, min_area):
    """Drop islands and fill holes smaller than min_area pixels.

    SAM2 leaves speckle where its logits hover near the threshold in
    low-contrast tissue; left in, it inflates fragmentation and boundary
    metrics without being a segmentation decision.
    """
    if min_area <= 0:
        return mask
    out = mask.copy()
    for target in (True, False):          # islands, then holes
        n, lab, st, _ = cv2.connectedComponentsWithStats(
            (out == target).astype(np.uint8), connectivity=8)
        small = np.nonzero(st[1:, cv2.CC_STAT_AREA] < min_area)[0] + 1
        if len(small):
            out[np.isin(lab, small)] = not target
    return out


def sam2_predict(predictor, points, min_area=0):
    """Run the image predictor on one prompt set; returns (3 masks, 3 scores)."""
    coords = np.array([[p.x, p.y] for p in points], dtype=np.float32)
    labels = np.array([p.label for p in points], dtype=np.int32)
    masks, scores, _ = predictor.predict(
        point_coords=coords, point_labels=labels, multimask_output=True)
    masks = np.stack([clean_mask(m, min_area) for m in masks.astype(bool)])
    return masks, scores.astype(float)


def _iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def jitter_points(ctx, positive, ecfg):
    """The positive point nudged in four directions, kept only where valid."""
    d = ecfg.stability_frac * ctx.geom.radius
    out = []
    for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d)):
        x, y = positive.x + dx, positive.y + dy
        xi, yi = int(round(x)), int(round(y))
        if (0 <= yi < ctx.point_ok.shape[0] and 0 <= xi < ctx.point_ok.shape[1]
                and ctx.point_ok[yi, xi]):
            out.append(pg.PromptPoint(x, y, 1, positive.kind, positive.region))
    return out


def execute_run(predictor, ctx, run, ecfg):
    """Predict, then re-predict with the positive jittered for stability.

    Stability of output i is the mean IoU between output i of the original
    prompt and output i of each jittered prompt (SAM2's multimask slots keep
    their granularity across nearby prompts).
    """
    min_area = ecfg.cleanup_frac * ctx.fov_area
    run.masks, run.scores = sam2_predict(predictor, run.points, min_area)
    ious = [[] for _ in range(len(run.scores))]
    for jp in jitter_points(ctx, run.points[0], ecfg):
        jm, _ = sam2_predict(predictor, [jp] + run.points[1:], min_area)
        for i in range(len(run.scores)):
            ious[i].append(_iou(run.masks[i], jm[i]))
    run.stability = np.array([np.mean(v) if v else np.nan for v in ious])
    return run


def proposal_negatives(predictor, ctx, positives, pcfg, ecfg):
    """Configuration A2 negatives from SAM2 proposals separate from the target.

    Each grid region away from the tip is probed with a single positive
    point. A proposal is kept only if it is confident, compact, off the tool,
    contains none of the positive hypotheses, and stays clear of the tip.
    The negative goes at its most interior pixel. Returns (points, log).
    """
    centroid = pg.PromptPoint(float(np.mean([h.point.x for h in positives])),
                              float(np.mean([h.point.y for h in positives])),
                              1, "centroid", positives[0].point.region)
    probes, _ = pg.sector_negative_points(
        centroid, ctx.tip, ctx.tool, ctx.fov, ctx.geom, ctx.quality, pcfg)
    yy, xx = np.ogrid[:ctx.fov.shape[0], :ctx.fov.shape[1]]
    tip_disk = ((xx - ctx.tip[0]) ** 2 + (yy - ctx.tip[1]) ** 2
                <= (ecfg.proposal_tip_clear_frac * ctx.geom.radius) ** 2)

    found, log = [], []
    for probe in probes:
        masks, scores = sam2_predict(predictor, [pg.PromptPoint(
            probe.x, probe.y, 1, "probe", probe.region)],
            ecfg.cleanup_frac * ctx.fov_area)
        best, why = None, []
        for m, s in zip(masks, scores):
            m = m & ctx.fov
            area = m.sum() / ctx.fov_area
            fails = []
            if s < ecfg.proposal_min_score:
                fails.append("low score")
            if not 0 < area <= ecfg.proposal_max_area_frac:
                fails.append("too large" if area else "empty")
            if (m & ctx.tool).sum() > 0.05 * max(m.sum(), 1):
                fails.append("on tool")
            if (m & tip_disk).any():
                fails.append("reaches tip")
            if any(m[int(round(h.point.y)), int(round(h.point.x))] for h in positives):
                fails.append("contains a positive")
            why.append(f"s={s:.2f} a={area:.0%}: " + (", ".join(fails) or "ok"))
            if not fails and (best is None or s > best[1]):
                best = (m, float(s), float(area))
        entry = {"region": probe.region, "probe": (round(probe.x), round(probe.y)),
                 "outputs": why}
        if best is None:
            log.append({**entry, "accepted": False})
            continue
        dt = cv2.distanceTransform(best[0].astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(np.argmax(dt), dt.shape)
        region = int(pg.region_of_offset(x - ctx.geom.cx, y - ctx.geom.cy, ctx.geom))
        found.append((best[1], pg.PromptPoint(float(x), float(y), 0, "proposal", region),
                      best[0]))
        log.append({**entry, "accepted": True, "score": best[1], "area_frac": best[2]})

    found.sort(key=lambda t: -t[0])
    chosen = []
    for score, pt, m in found:
        if all(_iou(m, cm) < 0.5 for _, _, cm in chosen):
            chosen.append((score, pt, m))
        if len(chosen) == ecfg.n_proposals:
            break
    return [pt for _, pt, _ in chosen], [m for _, _, m in chosen], log


# --------------------------------------------------------------------------
# evaluation


def evaluate_mask(mask, points, score, stability, ctx, ecfg):
    """Diagnostic metrics and failure flags for one mask candidate."""
    m = mask & ctx.fov
    area = int(m.sum())
    pos = points[0]
    negs = points[1:]
    px, py = int(round(pos.x)), int(round(pos.y))
    pos_in = bool(m[py, px])

    if area:
        inside = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        outside = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        boundary_dist = float(inside[py, px] if pos_in else -outside[py, px])
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        sizes = stats[1:, cv2.CC_STAT_AREA]
        n_frag = int((sizes >= ecfg.fragment_min_frac * area).sum())
        largest = float(sizes.max() / area)
        ys, xs = np.nonzero(m)
        regions = pg.region_of_offset(xs - ctx.geom.cx, ys - ctx.geom.cy, ctx.geom)
        counts = np.bincount(regions, minlength=10)
        spanned = [r for r in range(1, 10) if counts[r] >= ecfg.region_span_frac * area]
    else:
        boundary_dist, n_frag, largest, spanned = float("nan"), 0, 0.0, []

    tool_px = int((m & ctx.tool).sum())
    metrics = {
        "sam_score": float(score),
        "stability": float(stability),
        "area_px": area,
        "area_frac": area / ctx.fov_area,
        "tool_overlap": tool_px / area if area else 0.0,
        "tool_covered": tool_px / max(int(ctx.tool.sum()), 1),
        "pos_in_mask": pos_in,
        "pos_boundary_dist": boundary_dist,
        "n_neg": len(negs),
        "neg_regions": [p.region for p in negs],
        "negs_inside": sum(bool(m[int(round(p.y)), int(round(p.x))]) for p in negs),
        "n_fragments": n_frag,
        "largest_cc_frac": largest,
        "metal_frac": float((m & ctx.quality["metal_like"] & ~ctx.tool).sum() / area)
        if area else 0.0,
        "regions_spanned": spanned,
    }
    flags = []
    if metrics["area_frac"] < ecfg.empty_frac:
        flags.append("empty")
    if metrics["area_frac"] > ecfg.whole_fov_frac:
        flags.append("whole_fov")
    if metrics["tool_overlap"] > ecfg.max_tool_overlap:
        flags.append("tool_overlap")
    if not pos_in:
        flags.append("pos_outside_mask")
    if not (stability >= ecfg.unstable_iou):     # NaN (no valid jitter) counts
        flags.append("unstable")
    if n_frag > 1 and largest < 0.9:
        flags.append("fragmented")
    if metrics["negs_inside"]:
        flags.append("neg_inside_mask")
    if score < ecfg.low_score:
        flags.append("low_score")
    if metrics["metal_frac"] > ecfg.metal_flag_frac:
        flags.append("metal_like")
    metrics["flags"] = flags
    return metrics


def truncation_metrics(mask, prev_mask, new_neg, ctx, ecfg):
    """Did adding `new_neg` cut away part of a structure the previous step kept?

    lost_frac: fraction of the previous mask now gone.
    cut_edge_ratio: mean image gradient along the newly created boundary,
        relative to the FOV's 75th-percentile gradient. A cut that follows a
        real edge scores ~1 or more; a cut through homogeneous tissue scores
        low -- the signature of a negative slicing through one structure.
    Flags (only when the previous mask was not whole-FOV, so a cut there is
    a change of structure rather than the intended escape from the FOV):
      possible_truncation  most of the previous mask vanished (collapse), or
                           a sizeable part was lost along a weak-edge cut;
      neg_conflicts_target the new negative sits inside the previous mask,
                           i.e. on tissue SAM2 had joined to the target.
                           SAM2 often ignores such a negative (little is
                           lost) but its score drops -- still a conflict.
    """
    m, prev = mask & ctx.fov, prev_mask & ctx.fov
    prev_area = int(prev.sum())
    prev_frac = prev_area / ctx.fov_area
    lost = float((prev & ~m).sum() / prev_area) if prev_area else 0.0
    boundary = m & ~pg.erode(m, 1)
    cut = boundary & pg.erode(prev, 2)
    ratio = (float(ctx.grad[cut].mean() / max(ctx.grad_ref, 1e-6))
             if cut.sum() >= 20 else float("nan"))
    nx, ny = int(round(new_neg.x)), int(round(new_neg.y))
    out = {
        "prev_area_frac": prev_frac,
        "lost_frac_vs_prev": lost,
        "new_neg_in_prev": bool(prev[ny, nx]),
        "cut_edge_ratio": ratio,
    }
    meaningful = prev_area and prev_frac <= ecfg.whole_fov_frac
    weak_cut = lost > ecfg.trunc_lost_frac and ratio == ratio and ratio < ecfg.trunc_edge_ratio
    out["flags"] = []
    if meaningful and (lost > ecfg.collapse_lost_frac or weak_cut):
        out["flags"].append("possible_truncation")
    if meaningful and out["new_neg_in_prev"]:
        out["flags"].append("neg_conflicts_target")
    return out


def rank_key(c):
    """Lower is better: no hard failure, fewer warnings, then score*stability.

    Area is deliberately not part of the key: a small mask is not evidence
    of a correct one.
    """
    hard = any(f in HARD_FLAGS for f in c["flags"])
    soft = sum(f in SOFT_FLAGS for f in c["flags"])
    stab = c["stability"] if c["stability"] == c["stability"] else 0.0
    return (hard, soft, -(c["sam_score"] * stab))


def finish_run(run, ctx, ecfg, prev_selected_mask=None):
    """Evaluate a run's candidates, add truncation checks for B, select one."""
    run.candidates = []
    for i in range(len(run.scores)):
        c = evaluate_mask(run.masks[i], run.points, run.scores[i],
                          run.stability[i], ctx, ecfg)
        c.update(mask_idx=i, hyp=run.hyp, config=run.config, k=run.k)
        if run.config == "B" and prev_selected_mask is not None:
            t = truncation_metrics(run.masks[i], prev_selected_mask,
                                   run.points[-1], ctx, ecfg)
            c["flags"] += t.pop("flags")
            c.update(t)
        run.candidates.append(c)
    run.selected = min(range(len(run.candidates)),
                       key=lambda i: rank_key(run.candidates[i]))
    return run


def select_plausible(runs, strategy, ecfg):
    """Best candidate and up to top_k distinct non-failing ones for a strategy."""
    pool = [(r, i) for r in runs if STRATEGY_OF[r.config] == strategy
            for i in range(len(r.candidates))]
    if not pool:
        return None, []
    pool.sort(key=lambda ri: rank_key(ri[0].candidates[ri[1]]))
    best = pool[0]
    plausible = []
    for r, i in pool:
        c = r.candidates[i]
        if any(f in HARD_FLAGS for f in c["flags"]):
            continue
        if all(_iou(r.masks[i], pr.masks[pi]) < 0.85 for pr, pi in plausible):
            plausible.append((r, i))
        if len(plausible) == ecfg.top_k:
            break
    return best, plausible


# --------------------------------------------------------------------------
# per-frame experiment


def generate_prompts(ctx, pcfg):
    positives, rejected = pg.generate_positive_points(
        ctx.tool, ctx.tip, ctx.fov, ctx.geom, ctx.shaft, ctx.quality, pcfg)
    tool_negs = pg.tool_negative_points(ctx.tool, ctx.tip, ctx.shaft, ctx.geom, pcfg)
    sector = {}
    for h in positives:
        sector[h.id] = pg.sector_negative_points(
            h.point, ctx.tip, ctx.tool, ctx.fov, ctx.geom, ctx.quality, pcfg)
    return {"positives": positives, "rejected": rejected,
            "tool_negs": tool_negs, "sector": sector}


def run_frame(predictor, ctx, prompts, pcfg, ecfg):
    """All SAM2 runs for one frame. Returns (runs, proposal info)."""
    positives = prompts["positives"]
    tool_negs = prompts["tool_negs"]
    prop_pts, prop_masks, prop_log = proposal_negatives(
        predictor, ctx, positives, pcfg, ecfg)

    runs = []
    for h in positives:
        pos = h.point
        base = finish_run(execute_run(predictor, ctx, Run(h.id, "pos_only", 0, [pos]), ecfg),
                          ctx, ecfg)
        runs.append(base)
        a1 = finish_run(execute_run(predictor, ctx,
                                    Run(h.id, "A1", 0, [pos] + tool_negs), ecfg), ctx, ecfg)
        runs.append(a1)
        if prop_pts:
            runs.append(finish_run(execute_run(predictor, ctx, Run(
                h.id, "A2", 0, [pos] + tool_negs + prop_pts), ecfg), ctx, ecfg))
        prev = a1.masks[a1.selected]
        for k in range(1, len(prompts["sector"][h.id][0]) + 1):
            sneg = prompts["sector"][h.id][0][:k]
            r = finish_run(execute_run(predictor, ctx, Run(
                h.id, "B", k, [pos] + tool_negs + sneg), ecfg), ctx, ecfg, prev)
            runs.append(r)
            prev = r.masks[r.selected]
    return runs, {"points": prop_pts, "masks": prop_masks, "log": prop_log}


def candidate_id(ctx, run, i):
    tag = f"B{run.k}" if run.config == "B" else run.config
    return f"f{ctx.idx:03d}_{run.hyp}_{tag}_m{i}"


def _fmt_points(points):
    return json.dumps([[round(p.x, 1), round(p.y, 1), p.region, p.kind] for p in points])


def csv_rows(ctx, runs, prompts, selections):
    hyps = {h.id: h for h in prompts["positives"]}
    selected_ids = {s: candidate_id(ctx, b[0], b[1]) for s, (b, _) in selections.items() if b}
    plaus = {candidate_id(ctx, r, i): (s, n + 1)
             for s, (_, pl) in selections.items() for n, (r, i) in enumerate(pl)}
    rows = []
    for run in runs:
        h = hyps[run.hyp]
        for i, c in enumerate(run.candidates):
            cid = candidate_id(ctx, run, i)
            rows.append({
                "frame": ctx.idx, "candidate_id": cid, "hypothesis": run.hyp,
                "strategy": STRATEGY_OF[run.config], "config": run.config,
                "k_sector_negs": run.k, "mask_idx": i,
                "pos_x": round(h.point.x, 1), "pos_y": round(h.point.y, 1),
                "pos_region": h.point.region, "pos_angle_deg": h.angle_deg,
                "pos_offset_px": round(h.offset_px, 1),
                "pos_flags": ";".join(h.flags),
                "neg_points": _fmt_points(run.points[1:]),
                "n_neg": c["n_neg"], "neg_regions": " ".join(map(str, c["neg_regions"])),
                "sam_score": round(c["sam_score"], 4),
                "stability": round(c["stability"], 4),
                "area_frac": round(c["area_frac"], 4),
                "tool_overlap": round(c["tool_overlap"], 4),
                "tool_covered": round(c["tool_covered"], 4),
                "pos_in_mask": c["pos_in_mask"],
                "pos_boundary_dist": round(c["pos_boundary_dist"], 1),
                "negs_inside": c["negs_inside"],
                "n_fragments": c["n_fragments"],
                "largest_cc_frac": round(c["largest_cc_frac"], 3),
                "metal_frac": round(c["metal_frac"], 3),
                "regions_spanned": " ".join(map(str, c["regions_spanned"])),
                "prev_area_frac": round(c.get("prev_area_frac", float("nan")), 4),
                "lost_frac_vs_prev": round(c.get("lost_frac_vs_prev", float("nan")), 4),
                "new_neg_in_prev": c.get("new_neg_in_prev", ""),
                "cut_edge_ratio": round(c.get("cut_edge_ratio", float("nan")), 3),
                "flags": ";".join(c["flags"]),
                "hard_fail": any(f in HARD_FLAGS for f in c["flags"]),
                "run_selected": i == run.selected,
                "plausible_rank": plaus[cid][1] if cid in plaus else "",
                "strategy_selected": cid in selected_ids.values(),
            })
    return rows


def strategy_summary(ctx, runs, selections, strategy, ecfg):
    best, plausible = selections[strategy]
    srun = [r for r in runs if STRATEGY_OF[r.config] == strategy]
    if best is None:
        return {"strategy": strategy, "status": "no runs"}
    r, i = best
    c = r.candidates[i]
    top_score_whole = [r_.candidates[int(np.argmax(r_.scores))]["area_frac"]
                       > ecfg.whole_fov_frac for r_ in srun]
    any_whole = [any("whole_fov" in c_["flags"] for c_ in r_.candidates) for r_ in srun]
    return {
        "strategy": strategy,
        "status": "ok" if not any(f in HARD_FLAGS for f in c["flags"])
        else "no passing candidate",
        "selected": candidate_id(ctx, r, i),
        "area_frac": c["area_frac"], "tool_overlap": c["tool_overlap"],
        "sam_score": c["sam_score"], "stability": c["stability"],
        "whole_fov": "whole_fov" in c["flags"],
        "n_neg": c["n_neg"], "neg_regions": c["neg_regions"],
        "flags": c["flags"],
        "runs": len(srun),
        "top_score_whole_fov_rate": float(np.mean(top_score_whole)),
        "any_output_whole_fov_rate": float(np.mean(any_whole)),
        "n_plausible": len(plausible),
        "plausible": [candidate_id(ctx, pr, pi) for pr, pi in plausible],
    }


# --------------------------------------------------------------------------
# visualization

TOOL_RGB = np.array([0, 220, 0])
TISSUE_RGB = np.array([40, 110, 255])
PROPOSAL_RGB = (1.0, 0.35, 0.35)


def _blend(img, mask, color, alpha=0.45, outline=True):
    out = img.copy()
    if mask is not None and mask.any():
        out[mask] = ((1 - alpha) * out[mask] + alpha * color).astype(np.uint8)
        if outline:
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, tuple(int(v) for v in color), 2)
    return out


def _show(ax, ctx, img, title):
    ys, xs = np.nonzero(ctx.fov)
    x0, x1 = max(xs.min() - 8, 0), min(xs.max() + 8, img.shape[1])
    y0, y1 = max(ys.min() - 8, 0), min(ys.max() + 8, img.shape[0])
    ax.imshow(img[y0:y1, x0:x1], extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
    ax.set_xlim(x0 - 0.5, x1 - 0.5)
    ax.set_ylim(y1 - 0.5, y0 - 0.5)
    ax.set_axis_off()
    ax.set_title(title, fontsize=8, loc="left")


def _grid(ax, geom, labels=True):
    from matplotlib.patches import Circle
    kw = dict(fill=False, lw=0.8, ec="white", alpha=0.85)
    ax.add_patch(Circle((geom.cx, geom.cy), geom.radius, **kw))
    ax.add_patch(Circle((geom.cx, geom.cy), geom.center_radius, **kw))
    for i in range(pg.N_SECTORS):
        a = math.radians(geom.sector_offset_deg + pg.SECTOR_DEG * i)
        ax.plot([geom.cx + geom.center_radius * math.sin(a), geom.cx + geom.radius * math.sin(a)],
                [geom.cy - geom.center_radius * math.cos(a), geom.cy - geom.radius * math.cos(a)],
                color="white", lw=0.8, alpha=0.85)
    if labels:
        for region in range(1, 10):
            x, y = pg.region_anchor(region, geom, 0.0 if region == 1 else 0.8)
            ax.text(x, y, str(region), color="white", fontsize=9, ha="center",
                    va="center", fontweight="bold",
                    bbox=dict(boxstyle="circle,pad=0.2", fc="black", ec="none", alpha=0.45))


def _tip(ax, ctx):
    ax.scatter([ctx.tip[0]], [ctx.tip[1]], marker="*", s=170, c="yellow",
               edgecolors="black", linewidths=0.8, zorder=6)


def _pos(ax, points, labels=None):
    if not points:
        return
    ax.scatter([p.x for p in points], [p.y for p in points], s=55, c="lime",
               edgecolors="black", linewidths=1.4, zorder=7)
    for p, lab in zip(points, labels or []):
        ax.text(p.x + 7, p.y - 7, lab, color="lime", fontsize=6.5, zorder=8,
                bbox=dict(fc="black", ec="none", alpha=0.5, pad=0.6))


def _neg(ax, points, labels=None, faded=False):
    if not points:
        return
    ax.scatter([p.x for p in points], [p.y for p in points], marker="X", s=75,
               c="#9ca3af" if faded else "red", edgecolors="white", linewidths=0.8,
               zorder=7, alpha=0.7 if faded else 1.0)
    for p, lab in zip(points, labels or []):
        ax.text(p.x + 8, p.y + 10, lab, color="white", fontsize=6.5, zorder=8,
                bbox=dict(fc="#b91c1c" if not faded else "#4b5563", ec="none",
                          alpha=0.8, pad=0.6))


def _mask_title(name, run, c, ctx):
    if c is None:
        return f"{name}\n(no candidate)"
    flags = ", ".join(c["flags"]) or "no flags"
    return (f"{name}: {candidate_id(ctx, run, c['mask_idx'])}\n"
            f"area {c['area_frac']:.1%} FOV | score {c['sam_score']:.2f} | "
            f"stab {c['stability']:.2f}\n{flags}")


def _mask_panel(ax, ctx, best, name):
    if best is None:
        _show(ax, ctx, ctx.rgb, f"{name}\n(no runs)")
        return
    run, i = best
    c = run.candidates[i]
    img = _blend(_blend(ctx.rgb, ctx.tool, TOOL_RGB, 0.25, False), run.masks[i], TISSUE_RGB)
    _show(ax, ctx, img, _mask_title(name, run, c, ctx))
    _pos(ax, run.points[:1])
    _neg(ax, run.points[1:])
    _tip(ax, ctx)


def compare_panels(ctx, prompts, selections=None, proposals=None):
    """The panels of compare.png as (file stem, description, draw(ax)).

    draw(ax) renders the panel with its short title. Without SAM2 results
    (selections None: --prompts-only, or no positive prompt) only panels 1-5
    exist: panel 4 has no separate-proposal negatives and panel 5 shows every
    sector negative of the first hypothesis.
    """
    pos = prompts["positives"]
    hmap = {h.id: h for h in pos}
    a_best = selections["A"][0] if selections else None
    b_best = selections["B"][0] if selections else None
    hyp_a = a_best[0].hyp if a_best else (pos[0].id if pos else None)
    hyp_b = b_best[0].hyp if b_best else (pos[0].id if pos else None)
    proposals = proposals or {"points": [], "masks": []}
    faint = _blend(ctx.rgb, ctx.tool, TOOL_RGB, 0.3, False)
    panels = []

    def frame(ax):
        _show(ax, ctx, ctx.rgb, f"1. Frame {ctx.idx}")
    panels.append(("1_frame", f"Frame {ctx.idx} as recorded, cropped to the field of view.",
                   frame))

    def tool(ax):
        _show(ax, ctx, _blend(ctx.rgb, ctx.tool, TOOL_RGB),
              f"2. SAM3 tool mask + tip {ctx.tip}\nshaft width {ctx.shaft.width:.0f}px"
              f"{' | AMBIGUOUS: ' + ctx.shaft.reason if ctx.shaft.ambiguous else ''}")
        _tip(ax, ctx)
        d = np.array(ctx.shaft.direction) * 60
        ax.annotate("", xy=(ctx.tip[0] + d[0], ctx.tip[1] + d[1]), xytext=ctx.tip,
                    arrowprops=dict(arrowstyle="->", color="yellow", lw=1.5))
    panels.append(("2_tool_and_tip",
                   "Green: the instrument mask from step 1 (SAM3). Yellow star: the tool "
                   f"tip at {ctx.tip}. Arrow: the shaft direction, along which the tissue "
                   f"prompts are placed beyond the tip. Shaft width {ctx.shaft.width:.0f} px"
                   + (f"; the direction is ambiguous ({ctx.shaft.reason})."
                      if ctx.shaft.ambiguous else "."), tool))

    reasons = ", ".join(sorted({r["reason"] for r in prompts["rejected"]})) or "none"

    def grid(ax):
        _show(ax, ctx, faint, f"3. Nine-region grid + {len(pos)} positive hypotheses\n"
              f"({len(prompts['rejected'])} candidates rejected)")
        _grid(ax, ctx.geom)
        _tip(ax, ctx)
        _pos(ax, [h.point for h in pos], [h.id for h in pos])
    panels.append(("3_grid_and_positives",
                   f"Green dots: {len(pos)} candidate positive points just beyond the tip "
                   "(p0, p1, ...). Each is a separate hypothesis for the tissue the instrument "
                   "is working on and gets its own SAM2 runs. White lines: the nine regions of "
                   f"the view. {len(prompts['rejected'])} candidate points were rejected "
                   f"({reasons}).", grid))

    def neg_a(ax):
        img = faint.copy()
        for m in proposals["masks"]:
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (255, 90, 90), 2)
        _show(ax, ctx, img, "4. Config A negatives (hyp "
              f"{hyp_a}): tool centerline 'T'\n+ separate-proposal 'P' (red outlines)")
        _tip(ax, ctx)
        if hyp_a:
            _pos(ax, [hmap[hyp_a].point], [hyp_a])
        _neg(ax, prompts["tool_negs"], ["T"] * len(prompts["tool_negs"]))
        _neg(ax, proposals["points"], [f"P r{p.region}" for p in proposals["points"]])
    panels.append(("4_config_A_negatives",
                   f"Configuration A for hypothesis {hyp_a}. Red X 'T': negative points on "
                   "the tool centerline, so the tissue mask stays off the instrument. Red X "
                   "'P': negatives inside separate SAM2 proposals away from the tip (red "
                   "outlines)"
                   + (f"; {len(proposals['points'])} here." if selections else
                      "; these need SAM2 and are not computed with --prompts-only."), neg_a))

    sneg = prompts["sector"][hyp_b][0] if hyp_b else []
    used = (b_best[0].k if b_best else 0) if selections else len(sneg)

    def neg_b(ax):
        _show(ax, ctx, faint, f"5. Config B sector negatives (hyp {hyp_b})\n"
              "label = region (order added); grey = not used by selected B")
        _grid(ax, ctx.geom, labels=False)
        _tip(ax, ctx)
        if hyp_b:
            _pos(ax, [hmap[hyp_b].point], [hyp_b])
            _neg(ax, sneg[:used], [f"r{p.region} ({n + 1})" for n, p in enumerate(sneg[:used])])
            _neg(ax, sneg[used:], [f"r{p.region} ({n + 1 + used})"
                                   for n, p in enumerate(sneg[used:])], faded=True)
    panels.append(("5_config_B_negatives",
                   f"Configuration B for hypothesis {hyp_b}: A's prompts plus one negative "
                   "point in other regions of the view, added one at a time starting with the "
                   "farthest region. Label: region (order added). "
                   + (f"Red: used by the selected B mask ({used} of {len(sneg)}); grey: not "
                      "used." if selections else f"{len(sneg)} sector negatives."), neg_b))

    if selections:
        for stem, name, s, text in (
                ("6_positive_only", "6. Positive only", "pos_only",
                 "Baseline: the SAM2 mask from a positive point alone, no negatives."),
                ("7_config_A", "7. Best config A", "A",
                 "Best configuration-A mask: positive point + tool-centerline negatives "
                 "(+ separate-proposal negatives)."),
                ("8_config_B", "8. Best config B", "B",
                 "Best configuration-B mask: A's prompts + sector negatives. This is the "
                 "final candidate shown in final_candidates/.")):
            best = selections[s][0]
            if best:
                text += (" Chosen over all hypotheses by failure flags first, then SAM2 score "
                         "x stability (never by size). Flags: "
                         + (", ".join(best[0].candidates[best[1]]["flags"]) or "none") + ".")
            panels.append((stem, text, lambda ax, best=best, name=name:
                           _mask_panel(ax, ctx, best, name)))
    return panels


def figure_compare(path, ctx, prompts, runs, selections, proposals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(17, 10.4), dpi=110, layout="constrained")
    for ax, (_, _, draw) in zip(axes.ravel(), compare_panels(ctx, prompts, selections, proposals)):
        draw(ax)
    fig.suptitle(f"Frame {ctx.idx}: automatic tissue prompts and SAM2 results "
                 "(green = SAM3 tool, blue = tissue mask, red X = negative, "
                 "yellow * = tip)", fontsize=10, x=0.01, ha="left")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def figure_panels(frame_dir, ctx, prompts, selections=None, proposals=None):
    """compare.png split up: one image per panel, its description underneath."""
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for stem, text, draw in compare_panels(ctx, prompts, selections, proposals):
        fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
        draw(ax)
        ax.title.set_fontsize(11)
        ax.text(0.0, -0.02, textwrap.fill(text, 80), transform=ax.transAxes, fontsize=10,
                va="top", ha="left")
        fig.savefig(os.path.join(frame_dir, stem + ".png"), facecolor="white",
                    bbox_inches="tight", pad_inches=0.2)
        plt.close(fig)


def figure_final_candidate(path, ctx, best):
    """The frame with the final (best configuration-B) tissue mask overlaid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
    if best is None:
        _show(ax, ctx, ctx.rgb, f"Frame {ctx.idx}: no configuration-B candidate")
    else:
        run, i = best
        c = run.candidates[i]
        _show(ax, ctx, _blend(ctx.rgb, run.masks[i] & ctx.fov, TISSUE_RGB),
              f"Frame {ctx.idx}: {c['area_frac']:.1%} of the view | SAM2 score "
              f"{c['sam_score']:.2f} | flags: {', '.join(c['flags']) or 'none'}")
    ax.title.set_fontsize(11)
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def figure_prompts_only(path, ctx, prompts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), dpi=110)
    _show(ax[0], ctx, _blend(ctx.rgb, ctx.tool, TOOL_RGB), f"Frame {ctx.idx}: tool + tip")
    _tip(ax[0], ctx)
    pos = prompts["positives"]
    _show(ax[1], ctx, ctx.rgb, f"grid + {len(pos)} positives, tool negatives 'T'")
    _grid(ax[1], ctx.geom)
    _pos(ax[1], [h.point for h in pos], [h.id for h in pos])
    _neg(ax[1], prompts["tool_negs"], ["T"] * len(prompts["tool_negs"]))
    _tip(ax[1], ctx)
    _show(ax[2], ctx, ctx.rgb, "sector negatives for p0 (order added)")
    _grid(ax[2], ctx.geom, labels=False)
    if pos:
        sneg, _ = prompts["sector"][pos[0].id]
        _pos(ax[2], [pos[0].point], ["p0"])
        _neg(ax[2], sneg, [f"r{p.region} ({n + 1})" for n, p in enumerate(sneg)])
    _tip(ax[2], ctx)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def figure_b_progression(path, ctx, runs, hyp):
    """Per step k: the selected mask (top) and the top-SAM-score mask (bottom)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seq = [r for r in runs if r.hyp == hyp and r.config == "A1"] + sorted(
        [r for r in runs if r.hyp == hyp and r.config == "B"], key=lambda r: r.k)
    if not seq:
        return
    n = len(seq)
    fig, axes = plt.subplots(2, n, figsize=(2.7 * n, 7.4), dpi=100, squeeze=False,
                             layout="constrained")
    for col, r in enumerate(seq):
        for row, i in enumerate((r.selected, int(np.argmax(r.scores)))):
            c = r.candidates[i]
            img = _blend(_blend(ctx.rgb, ctx.tool, TOOL_RGB, 0.25, False), r.masks[i], TISSUE_RGB)
            head = (f"k={r.k}" + (" (=A1)" if r.config == "A1" else f" +r{r.points[-1].region}")
                    if row == 0 else "top SAM2 score")
            lost = c.get("lost_frac_vs_prev")
            extra = (f"\nlost {lost:.0%} | edge {c['cut_edge_ratio']:.2f}"
                     if lost is not None and row == 0 else "")
            flags = ", ".join(f for f in c["flags"] if f != "fragmented") or "ok"
            _show(axes[row, col], ctx, img,
                  f"{head} m{i}\n{c['area_frac']:.0%} FOV | s {c['sam_score']:.2f}{extra}\n{flags}")
            axes[row, col].title.set_fontsize(7)
            _pos(axes[row, col], r.points[:1])
            _neg(axes[row, col], r.points[1:])
    fig.suptitle(f"Frame {ctx.idx}, hypothesis {hyp}: config B adding sector "
                 "negatives farthest-first (top: selected, bottom: highest SAM2 score)",
                 fontsize=9, x=0.01, ha="left")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def figure_gallery(path, ctx, selections):
    """Top plausible masks per strategy, for manual judgment."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = max(1, max(len(selections[s][1]) for s in STRATEGIES))
    fig, axes = plt.subplots(3, k, figsize=(4 * k, 13), dpi=100, squeeze=False,
                             layout="constrained")
    for row, s in enumerate(STRATEGIES):
        pl = selections[s][1]
        for col in range(k):
            ax = axes[row, col]
            if col >= len(pl):
                ax.set_axis_off()
                if col == 0:
                    ax.set_title(f"{s}: no candidate passes the hard checks", fontsize=8)
                continue
            r, i = pl[col]
            c = r.candidates[i]
            img = _blend(_blend(ctx.rgb, ctx.tool, TOOL_RGB, 0.25, False), r.masks[i], TISSUE_RGB)
            _show(ax, ctx, img, _mask_title(f"{s} #{col + 1}", r, c, ctx))
            _pos(ax, r.points[:1])
            _neg(ax, r.points[1:])
            _tip(ax, ctx)
    fig.suptitle(f"Frame {ctx.idx}: plausible candidates per strategy "
                 "(ranked by flags, then SAM2 score x stability; not by size)",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def figure_grid_reference(path, ctx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
    regions = pg.region_map(ctx.fov, ctx.geom)
    tint = ctx.rgb.copy()
    palette = (np.array(plt.get_cmap("tab10").colors[:9]) * 255).astype(np.uint8)
    for r in range(1, 10):
        sel = regions == r
        tint[sel] = (0.6 * tint[sel] + 0.4 * palette[r - 1]).astype(np.uint8)
    g = ctx.geom
    _show(ax, ctx, tint, f"Nine-region grid: center ({g.cx:.0f}, {g.cy:.0f}), "
          f"R={g.radius:.0f}px, central r={g.center_radius:.0f}px\n"
          f"sectors clockwise from 12 o'clock + {g.sector_offset_deg:g} deg")
    _grid(ax, g)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def figure_overview(path, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in results if r.get("ctx") is not None and r.get("selections")]
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 4, figsize=(15, 4.3 * len(rows)), dpi=90,
                             squeeze=False, layout="constrained")
    for row, res in enumerate(rows):
        ctx = res["ctx"]
        _show(axes[row, 0], ctx, _blend(ctx.rgb, ctx.tool, TOOL_RGB, 0.35),
              f"frame {ctx.idx}")
        _tip(axes[row, 0], ctx)
        for col, s in enumerate(STRATEGIES, start=1):
            _mask_panel(axes[row, col], ctx, res["selections"][s][0], s)
            axes[row, col].title.set_fontsize(7)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# outputs


def save_masks(frame_dir, ctx, runs, selections):
    mdir = os.path.join(frame_dir, "masks")
    os.makedirs(mdir, exist_ok=True)
    for s in STRATEGIES:
        best = selections[s][0]
        if best:
            r, i = best
            m = (r.masks[i] & ctx.fov).astype(np.uint8)
            cv2.imwrite(os.path.join(mdir, f"{s}_selected.png"), m * 255)
            np.save(os.path.join(mdir, f"{s}_selected.npy"), m.astype(bool))
    # Every candidate, bit-packed; keys match candidate_id in candidates.csv.
    packed = {candidate_id(ctx, r, i): np.packbits(r.masks[i])
              for r in runs for i in range(len(r.candidates))}
    np.savez_compressed(os.path.join(mdir, "all_candidates.npz"),
                        _shape=np.array(ctx.fov.shape), **packed)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _pct(v):
    return f"{v:.1%}" if isinstance(v, float) and v == v else "-"


def summary_markdown(results, ecfg):
    lines = ["# Automatic tissue segmentation: strategy comparison", "",
             f"Whole-FOV threshold: mask > {ecfg.whole_fov_frac:.0%} of the FOV. "
             "Ranking: hard failures, then warnings, then SAM2 score x stability "
             "(never area). `top-score whole-FOV rate` = share of runs whose "
             "highest-scoring SAM2 output covers the whole FOV.", ""]
    metrics = [
        ("Mask/FOV area ratio", lambda s: _pct(s.get("area_frac"))),
        ("Instrument overlap", lambda s: _pct(s.get("tool_overlap"))),
        ("SAM2 quality score", lambda s: f"{s['sam_score']:.3f}" if "sam_score" in s else "-"),
        ("Stability (IoU)", lambda s: f"{s['stability']:.3f}" if "stability" in s else "-"),
        ("Whole-FOV failure (selected)", lambda s: str(s.get("whole_fov", "-"))),
        ("Top-score whole-FOV rate", lambda s: _pct(s.get("top_score_whole_fov_rate"))),
        ("Number of negative points", lambda s: str(s.get("n_neg", "-"))),
        ("Negative regions", lambda s: " ".join(map(str, s.get("neg_regions", []))) or "-"),
        ("Flags", lambda s: ", ".join(s.get("flags", [])) or "none"),
        ("Plausible alternatives", lambda s: str(s.get("n_plausible", "-"))),
        ("Selected candidate", lambda s: f"`{s.get('selected', '-')}`"),
        ("Status", lambda s: s.get("status", "-")),
    ]
    for res in results:
        lines += [f"## Frame {res['frame']}", ""]
        if res.get("skip"):
            lines += [f"Skipped: {res['skip']}", ""]
            continue
        notes = res["notes"]
        lines += [f"- {notes}", ""]
        if not res.get("summary"):
            continue
        sm = {s["strategy"]: s for s in res["summary"]}
        lines += ["| Metric | Positive only | Configuration A | Configuration B |",
                  "|---|---|---|---|"]
        for name, fn in metrics:
            lines.append(f"| {name} | " + " | ".join(fn(sm.get(s, {})) for s in STRATEGIES) + " |")
        lines.append("")
    return "\n".join(lines)


def process_frame(idx, data, predictor, out_dir, pcfg, ecfg, prompts_only, details=False):
    """Prompts and SAM2 runs for one frame.

    Writes frame_<idx>/ with the compare panels as separate images
    (figure_panels) and final_candidates/frame_<idx>.png. details=True also
    writes compare.png, prompts.png, b_progression.png, gallery.png, masks/,
    candidates.csv and prompts.json.
    """
    frames, masks_by_frame, tips_by_frame, fov = data
    ctx, reason = build_frame_context(frames, masks_by_frame, tips_by_frame, fov, idx, pcfg)
    if ctx is None:
        print(f"frame {idx}: skipped -- {reason}")
        return {"frame": idx, "skip": reason}

    frame_dir = os.path.join(out_dir, f"frame_{idx:03d}")
    os.makedirs(frame_dir, exist_ok=True)
    prompts = generate_prompts(ctx, pcfg)
    pos = prompts["positives"]
    notes = (f"tip {ctx.tip}, shaft width {ctx.shaft.width:.0f}px, "
             f"{'ambiguous (' + ctx.shaft.reason + ')' if ctx.shaft.ambiguous else 'unambiguous'} "
             f"direction; {len(pos)} positive hypotheses in regions "
             f"{sorted({h.point.region for h in pos})} "
             f"({len(prompts['rejected'])} rejected: "
             f"{', '.join(sorted({r['reason'] for r in prompts['rejected']})) or 'none'}); "
             f"{len(prompts['tool_negs'])} tool negatives")
    # tool_tip picks the skeleton endpoint deepest in the FOV, which can be a
    # side spur part-way along the shaft. Then the mask continues straight
    # ahead of the "tip" and the on-axis candidates land on the tool.
    if any(r.get("angle_deg") == 0 and "tool" in r["reason"] for r in prompts["rejected"]):
        notes += ("; WARNING: tool mask continues beyond the estimated tip along "
                  "the shaft -- the tip may not be the distal end")
    print(f"frame {idx}: {notes}")

    if not pos or prompts_only:
        figure_panels(frame_dir, ctx, prompts)
        if details:
            figure_prompts_only(os.path.join(frame_dir, "prompts.png"), ctx, prompts)
        if not pos:
            return {"frame": idx, "skip": "no valid positive prompt beyond the tip "
                    f"({len(prompts['rejected'])} candidates rejected)", "ctx": ctx}
        return {"frame": idx, "notes": notes, "ctx": ctx}

    t0 = time.time()
    predictor.set_image(ctx.rgb)
    runs, proposals = run_frame(predictor, ctx, prompts, pcfg, ecfg)
    notes += (f"; {len(proposals['points'])} separate-proposal negatives "
              f"(regions {[p.region for p in proposals['points']]}); "
              f"{len(runs)} SAM2 prompt sets")
    selections = {s: select_plausible(runs, s, ecfg) for s in STRATEGIES}
    summary = [strategy_summary(ctx, runs, selections, s, ecfg) for s in STRATEGIES]
    print(f"frame {idx}: {len(runs)} runs in {time.time() - t0:.1f}s")

    figure_panels(frame_dir, ctx, prompts, selections, proposals)
    final_dir = os.path.join(out_dir, "final_candidates")
    os.makedirs(final_dir, exist_ok=True)
    figure_final_candidate(os.path.join(final_dir, f"frame_{idx:03d}.png"), ctx,
                           selections["B"][0])
    result = {"frame": idx, "notes": notes, "ctx": ctx, "runs": runs,
              "selections": selections, "summary": summary}
    if not details:
        return result

    figure_compare(os.path.join(frame_dir, "compare.png"), ctx, prompts, runs,
                   selections, proposals)
    b_best = selections["B"][0]
    if b_best:
        figure_b_progression(os.path.join(frame_dir, "b_progression.png"), ctx, runs,
                             b_best[0].hyp)
    figure_gallery(os.path.join(frame_dir, "gallery.png"), ctx, selections)
    save_masks(frame_dir, ctx, runs, selections)
    rows = csv_rows(ctx, runs, prompts, selections)
    write_csv(os.path.join(frame_dir, "candidates.csv"), rows)
    with open(os.path.join(frame_dir, "prompts.json"), "w") as f:
        json.dump({
            "frame": idx, "tip": ctx.tip, "geometry": asdict(ctx.geom),
            "shaft": asdict(ctx.shaft),
            "positives": [{**asdict(h.point), "id": h.id, "angle_deg": h.angle_deg,
                           "offset_px": h.offset_px, "flags": h.flags} for h in pos],
            "rejected_positives": prompts["rejected"],
            "tool_negatives": [asdict(p) for p in prompts["tool_negs"]],
            "proposal_negatives": [asdict(p) for p in proposals["points"]],
            "proposal_log": proposals["log"],
            "sector_negatives": {hid: {"points": [asdict(p) for p in v[0]],
                                       "skipped": v[1]}
                                 for hid, v in prompts["sector"].items()},
        }, f, indent=1, default=float)
    return {"frame": idx, "notes": notes, "ctx": ctx, "runs": runs,
            "selections": selections, "summary": summary, "rows": rows}


def neighbor_consistency(results):
    """IoU of selected masks between tested frames that are adjacent in time."""
    out = []
    ok = [r for r in results if r.get("selections")]
    for a, b in zip(ok, ok[1:]):
        if b["frame"] - a["frame"] != 1:
            continue
        row = {"frames": f"{a['frame']}->{b['frame']}"}
        for s in STRATEGIES:
            ba, bb = a["selections"][s][0], b["selections"][s][0]
            row[s] = (_iou(ba[0].masks[ba[1]] & a["ctx"].fov, bb[0].masks[bb[1]] & b["ctx"].fov)
                      if ba and bb else float("nan"))
        out.append(row)
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default="media/test_clip_2.mp4")
    p.add_argument("--frames", type=int, nargs="+", default=None,
                   help="frames to segment (default: the frame each usable step-1 tool "
                        "interval starts tissue tracking from, as temporal_tissue_tracking "
                        "picks it)")
    p.add_argument("--output", default="results/tissue_segmentation")
    p.add_argument("--mask-cache", default=None,
                   help="SAM3 mask cache (default: results/tool_masks/<clip>_masks.npz)")
    p.add_argument("--sam2-ckpt", default=DEFAULT_SAM2_CKPT)
    p.add_argument("--sam2-cfg", default=DEFAULT_SAM2_CFG,
                   help="config name inside the sam2 package")
    p.add_argument("--device", default="cuda")
    p.add_argument("--center-ratio", type=float, default=1.0 / 3.0)
    p.add_argument("--sector-offset-deg", type=float, default=0.0,
                   help="rotate sector boundaries clockwise (22.5 centers them on "
                        "compass directions)")
    p.add_argument("--whole-fov-frac", type=float, default=0.70)
    p.add_argument("--prompts-only", action="store_true",
                   help="generate and plot prompts without running SAM2")
    p.add_argument("--details", action="store_true",
                   help="also write the full diagnostics: compare.png, gallery.png, "
                        "b_progression.png, masks/, candidate CSVs, prompts.json, "
                        "region_grid.png, overview.png and summary.md")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    analyze_clip = importlib.import_module("01_tool_mask").analyze_clip

    pcfg = pg.PromptConfig(center_ratio=args.center_ratio,
                           sector_offset_deg=args.sector_offset_deg)
    ecfg = EvalConfig(whole_fov_frac=args.whole_fov_frac)
    mask_cache = args.mask_cache or importlib.import_module("01_tool_mask").cache_path(args.video)
    if not os.path.exists(mask_cache):
        print(f"note: {mask_cache} missing, SAM3 will run to create it")
    frames, fps, masks_by_frame, tips_by_frame, fov = analyze_clip(
        args.video, mask_cache=mask_cache)
    if args.frames is None:
        # The frames step 3 will initialize tissue tracking on, so this run
        # previews them. Imported here: temporal_tissue_tracking imports this module.
        import temporal_tissue_tracking as tracking
        intervals = importlib.import_module("01_tool_mask").load_intervals(
            args.video, os.path.dirname(mask_cache))
        print(f"frames from step 1's tool intervals ({len(intervals)} intervals):")
        starts, _ = tracking.interval_start_frames(
            frames, masks_by_frame, tips_by_frame, fov, intervals, pcfg, tracking.TrackConfig())
        args.frames = [s["start_frame"] for s in starts]
        if not args.frames:
            raise SystemExit("no tool interval has a frame to start tissue tracking from")
    os.makedirs(args.output, exist_ok=True)

    predictor, stack = None, contextlib.ExitStack()
    if not args.prompts_only:
        import torch
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise SystemExit("CUDA not available; pass --device cpu (slow) or --prompts-only")
        predictor = load_sam2(args.sam2_cfg, args.sam2_ckpt, args.device)
        stack.enter_context(torch.inference_mode())
        if args.device.startswith("cuda"):
            stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))

    results = []
    with stack:
        for idx in args.frames:
            results.append(process_frame(idx, (frames, masks_by_frame, tips_by_frame, fov),
                                         predictor, args.output, pcfg, ecfg,
                                         args.prompts_only, args.details))

    first = next((r["ctx"] for r in results if r.get("ctx") is not None), None)
    if first is not None and args.details:
        figure_grid_reference(os.path.join(args.output, "region_grid.png"), first)
    if args.prompts_only:
        print(f"prompts written under {args.output}")
        return
    if not args.details:
        print(summary_markdown(results, ecfg))
        print(f"\nwrote frame_<n>/ (one image per step) and final_candidates/ to {args.output}")
        return

    write_csv(os.path.join(args.output, "candidates.csv"),
              [row for r in results for row in r.get("rows", [])])
    summ = [{"frame": r["frame"], **s} for r in results for s in r.get("summary", [])]
    write_csv(os.path.join(args.output, "summary.csv"),
              [{k: (";".join(map(str, v)) if isinstance(v, list) else v)
                for k, v in s.items()} for s in summ])
    md = summary_markdown(results, ecfg)
    cons = neighbor_consistency(results)
    if cons:
        md += "\n## Consistency between adjacent tested frames (IoU of selected masks)\n\n"
        md += "| Frames | Positive only | A | B |\n|---|---|---|---|\n"
        md += "\n".join(f"| {c['frames']} | " + " | ".join(
            f"{c[s]:.2f}" for s in STRATEGIES) + " |" for c in cons) + "\n"
    with open(os.path.join(args.output, "summary.md"), "w") as f:
        f.write(md)
    figure_overview(os.path.join(args.output, "overview.png"), results)
    print(md)
    print(f"\nwrote results to {args.output}")


if __name__ == "__main__":
    main()
