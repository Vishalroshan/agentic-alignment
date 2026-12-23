"""Segment the surgical instrument in a clip with SAM3, estimate its tip, and
write an overlay video.

Usage:
    python 01_tool_mask.py VIDEO [OVERLAY.mp4] [--prompt-frame N] [--min-area PX]
        [--edge-rule flag|drop|off] [--bridge-s S] [--min-interval-s S] [--overwrite]

Generated files never go into media/. SAM3 masks are cached as
results/tool_masks/<clip>_masks.npz so later runs need no GPU, and the seed
frame plus the SAM3 objects merged on every frame are recorded in
results/tool_masks/<clip>_masks.json (--cache-dir changes the folder). By default SAM3 is prompted on frame 0, 1, 2, ... in turn;
the first frame where it finds an instrument of at least --min-area pixels
seeds the track, which is propagated forward and backward through the whole
clip. --prompt-frame N seeds on frame N instead. SAM3 detects on every frame
while propagating, so an instrument entering after an exchange is picked up
too; all objects on a frame are merged (one instrument is in view at a time).

SAM3 is run once per --hotstart-delays value (default 15 then 5 frames: its
confirmation delay for new objects) and the runs are merged frame by frame,
first run first (merge_runs). Each frame then gets a status (frame_status):
    tool       mask >= --min-area that reaches the edge of the circular view
    no_rim     mask that does not reach the edge -- usually SAM3 masked only
               the jaw/tip. Counts as tool present but gets no tip.
    too_large  mask covering more than half the view (not an instrument)
    not_metal  mask whose median saturation is red tissue/clot, not metal
    small      mask below --min-area
    none       no mask
Gaps of up to --bridge-s between present frames are bridged (dropouts);
longer gaps are "no tool" spans (exchanges, tool out of view). SAM3 masks
flicker, so each present frame's mask is then a majority vote over +/-2
frames warped along optical flow (--fuse-window; cached as
<clip>_masks_fused.npz). Tips are the distal cap of the fused mask (farthest
from where it enters the view), outlier-rejected and lightly smoothed within
each interval (--tip-mode stable).
These defaults were chosen by scoring combinations against instrument-
presence labels of test clips 1-5 (experiments/tool_mask_config_eval.py,
experiments/tip_stabilization_eval.py). Tool-present intervals
are written to results/tool_masks/<clip>_tool_intervals.csv; per-frame status
and a timeline plot go next to the overlay.

The leading digit keeps this file first in the pipeline order, but Python's
import statement cannot load such a name. Other scripts load it with
    tool_mask = importlib.import_module("01_tool_mask")

`analyze_clip` is the importable entry point: it returns the frames, masks,
tips and field of view without drawing anything, so downstream analysis sees
unmodified pixels.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _project import ROOT  # noqa: E402  project root; puts every code folder on sys.path

import argparse
import csv
import json
import math
import os

import cv2
import numpy as np

from scipy.ndimage import distance_transform_edt

from tool_tip import compute_fov_mask, estimate_tool_tip

SAM3_CKPT = os.environ.get(
    "SAM3_CKPT", os.path.expanduser("~/models/sam3_weights/sam3.pt"))

# SAM3's text encoder responds to generic appearance nouns, not surgical jargon:
# "surgical tool" / "instrument" / "suction" all score 0 on this clip,
# while "shiny metal object" locks onto the instrument shaft at ~0.75.
TOOL_PROMPT = "shiny metal object"
# Fixed seed frame used for the original test_clip_2 caches (frame 0 had no
# instrument) and by the archived multi-instrument extract. New runs scan for
# the first frame with an instrument instead (prompt_frame=None).
PROMPT_FRAME = 35

MASK_COLOR = (0, 255, 0)  # BGR
MASK_ALPHA = 0.45
TIP_COLOR = (0, 0, 255)
TRAIL_COLOR = (0, 215, 255)
TRAIL_LEN = 12
# Tips are estimated independently per frame, so the trail is only meaningful
# between frames that are actually adjacent in time; tracking drops the tool
# for stretches of this clip and joining across those gaps draws a lie.
TRAIL_MAX_GAP = 3

# Tracking leaves small spurious blobs on frames where no instrument is in
# view (~1100-2200 px here, against >=3175 px for every genuine mask). The
# tip estimator has no notion of plausibility and will happily return a
# confident point on one of those, so gate it on mask area.
MIN_TOOL_AREA = 3000

# Edge rule: the edge band is this fraction of the FOV radius wide (at least
# 6 px), and a mask must cover at least RIM_MIN_PX of it to "reach the edge".
# Real instrument masks often stop 15-40 px short of the rim, where the image
# darkens, so the band is ~40 px wide at a 350 px radius (0.03 flagged them).
RIM_FRAC = 0.12
RIM_MIN_PX = 20
FLAG_COLOR = (0, 165, 255)  # BGR orange: mask flagged by the edge rule
REJECT_COLOR = (180, 105, 255)  # BGR pink: mask rejected (too large / not metal / small)
# Timeline: gaps up to BRIDGE_S between tool frames are dropouts, not
# exchanges; intervals shorter than MIN_INTERVAL_S are reported as too short
# for tissue tracking.
BRIDGE_S = 0.5
MIN_INTERVAL_S = 1.0
# A scan hit (and any mask) covering more than this share of the view is not
# an instrument (lens close-ups, out-of-body views).
MAX_HIT_FRAC = 0.5
# Masks whose median HSV saturation exceeds this are red tissue or clot, not
# grey metal. Tuned on test clips 1-5 (a glinting crust strip in clip 4 sits
# at 188-212; instrument masks reached 195 when blood-covered): re-check on
# new surgeries.
MAX_SATURATION = 185
# Statuses that count as "tool present" for intervals.
PRESENT = ("tool", "no_rim")
# SAM3 runs per clip, merged frame by frame: SAM3's own 15-frame confirmation
# delay, then a 5-frame delay that recovers instruments the default misses
# right after a seed or an exchange (scored on labelled frames of clips 1-5).
HOTSTART_DELAYS = (15, 5)
# Stable tips: distal cap = mask pixels within TIP_CAP_FRAC of the maximum
# distance from the entry point; outliers beyond TIP_FILTER_RADIUS_FRAC x FOV
# radius from the median of +/-TIP_FILTER_WIN frames are replaced, then a
# moving average over +/-TIP_SMOOTH frames.
TIP_CAP_FRAC = 0.15
TIP_FILTER_RADIUS_FRAC = 0.08
TIP_FILTER_WIN = 2
TIP_SMOOTH = 1
# A smoothed tip further than this off its frame's mask is snapped onto it.
TIP_SNAP_PX = 15
# Mask fusion: each present frame's mask is a majority vote of the masks of
# up to FUSE_WINDOW present frames either side (same interval), warped into
# it with optical flow. On clips 1-5, +/-2 frames halved tip jumps (> 0.1 R:
# 10.2 -> 5.6 per 100 frames) without shrinking the masks; 0 turns it off.
FUSE_WINDOW = 2
FUSE_MEDIAN_PX = 7   # median filter on the vote, smoothing its ragged outline

# Generated files (SAM3 caches, their JSON records, tool intervals) live here,
# named after the clip, so media/ only ever holds source videos.
TOOL_MASK_DIR = os.path.join(ROOT,
                             "results", "tool_masks")


def cache_path(video, cache_dir=None, kind="masks", ext=".npz"):
    """results/tool_masks/<clip>_<kind><ext> for a video (never next to the video)."""
    stem = os.path.splitext(os.path.basename(video))[0]
    return os.path.join(cache_dir or TOOL_MASK_DIR, f"{stem}_{kind}{ext}")


def read_frames(video_in):
    """Decode a clip to a list of BGR frames, plus its fps."""
    cap = cv2.VideoCapture(video_in)
    if not cap.isOpened():
        raise SystemExit(f"could not open {video_in}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise SystemExit(f"no frames decoded from {video_in}")

    return frames, fps


def _scan_hit(outputs, frame_shape, min_hit_area, fov_mask, max_hit_frac):
    """(is_hit, largest_area_px, reason) for one prompted frame.

    A hit needs one object that would get "tool" status: at least
    min_hit_area pixels, at most max_hit_frac of the view, and reaching the
    edge band. Without fov_mask only the minimum area is checked.
    """
    h, w = frame_shape
    band = rim_band(fov_mask) if fov_mask is not None else None
    fov_area = float(fov_mask.sum()) if fov_mask is not None else None
    best, reason = 0.0, "no detection"
    for mask in outputs["out_binary_masks"]:
        m = np.asarray(mask).squeeze().astype(bool)
        if m.ndim != 2 or not m.any():
            continue
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        area = float(m.sum())
        best = max(best, area)
        if area < min_hit_area:
            reason = "too small"
        elif fov_area is not None and area > max_hit_frac * fov_area:
            reason = "covers most of the view"
        elif band is not None and (m & band).sum() < RIM_MIN_PX:
            reason = "does not reach the edge"
        else:
            return True, area, "hit"
    return False, best, reason


def segment_tool(video_in, prompt=TOOL_PROMPT, prompt_frame=None, n_frames=None,
                 frame_shape=None, min_hit_area=MIN_TOOL_AREA, info=None,
                 fov_mask=None, max_hit_frac=MAX_HIT_FRAC, hotstart_delay=None):
    """Run SAM3 text-prompted tracking and return {frame_idx: binary mask}.

    prompt_frame=None (default): the text prompt is added on frame 0, 1, 2, ...
    in turn, clearing the session after each miss. The first frame where SAM3
    returns an object that passes the "tool" checks is the seed: at least
    min_hit_area pixels, at most max_hit_frac of the view and reaching the
    edge band (the last two need fov_mask; without it only area counts).
    Rejected detections are listed in info["scan_rejected"]. Propagation then runs both ways from it: earlier frames had
    no detection of their own, but backward tracking can still follow an
    instrument that was only partly in view there.

    prompt_frame=N: seed on frame N, also propagated both ways (the old fixed
    frame was 35).

    hotstart_delay: override SAM3's confirmation delay for new objects
    (frames; SAM3's default is 15). New objects are held back and dropped if
    unmatched or duplicated within it; 0 disables that filtering.

    info: optional dict, filled with mode, prompt_frame, frames_scanned,
    seed_area_px and hotstart_delay. prompt_frame is None when no frame produced a hit; the
    result is then empty. It also receives "objects": for every frame, the
    SAM3 objects merged into its mask (id, score, area in px), and
    "multi_object_frames": frames where more than one object was merged
    (usually a detached part of the instrument, sometimes a false detection).
    """
    from sam3.model_builder import build_sam3_video_predictor

    if n_frames is None or frame_shape is None:
        cap = cv2.VideoCapture(video_in)
        n_frames = n_frames or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_shape = frame_shape or (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                      int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        cap.release()
    info = {} if info is None else info

    predictor = build_sam3_video_predictor(checkpoint_path=SAM3_CKPT)
    model = getattr(predictor, "model", None)
    if hotstart_delay is not None:
        if model is None or not hasattr(model, "hotstart_delay"):
            raise RuntimeError("this SAM3 build has no hotstart_delay to override")
        model.hotstart_delay = int(hotstart_delay)
    info["hotstart_delay"] = getattr(model, "hotstart_delay", None)

    response = predictor.handle_request({
        "type": "start_session",
        "resource_path": video_in,
        "offload_video_to_cpu": True,
        "offload_state_to_cpu": True,
    })

    session_id = response["session_id"]

    # Propagating in "both" directions emits frames out of order, so collect
    # into a dict and let the caller walk it in frame order.
    masks_by_frame = {}
    objects = {}

    try:
        if prompt_frame is None:
            seed, area, scanned, rejected = None, 0.0, 0, []
            for k in range(n_frames):
                scanned = k + 1
                outputs = predictor.handle_request({
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": k,
                    "text": prompt,
                })["outputs"]
                hit, area, reason = _scan_hit(outputs, frame_shape, min_hit_area,
                                              fov_mask, max_hit_frac)
                if hit:
                    seed = k
                    break
                if reason != "no detection":
                    rejected.append({"frame": k, "area_px": int(area), "reason": reason})
                predictor.handle_request({"type": "reset_session",
                                          "session_id": session_id})
            info.update(mode="scan", prompt_frame=seed, frames_scanned=scanned,
                        seed_area_px=area if seed is not None else None,
                        min_hit_area=min_hit_area, max_hit_frac=max_hit_frac,
                        scan_rejected=rejected)
            if seed is None:
                return masks_by_frame
            start, direction = seed, "both"
        else:
            predictor.handle_request({
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": prompt_frame,
                "text": prompt,
            })
            info.update(mode="fixed", prompt_frame=prompt_frame)
            start, direction = prompt_frame, "both"

        for result in predictor.handle_stream_request({
            "type": "propagate_in_video",
            "session_id": session_id,
            "propagation_direction": direction,
            "start_frame_index": start,
        }):
            frame_idx = result["frame_index"]
            outputs = result["outputs"]
            probs = outputs.get("out_probs")

            for k, (obj_id, mask) in enumerate(zip(
                outputs["out_obj_ids"], outputs["out_binary_masks"]
            )):
                mask = np.asarray(mask).squeeze().astype(bool)
                scale = (frame_shape[0] * frame_shape[1]) / float(mask.size)
                prob = (float(probs[k]) if probs is not None and len(probs) > k
                        and np.isfinite(probs[k]) else None)
                objects.setdefault(frame_idx, {})[int(obj_id)] = {
                    "id": int(obj_id), "score": prob,
                    "area_px": int(round(float(mask.sum()) * scale))}

                # One instrument is in view at a time; detached parts (e.g. an
                # open jaw) come back as extra objects, so merge them.
                if frame_idx in masks_by_frame:
                    masks_by_frame[frame_idx] |= mask
                else:
                    masks_by_frame[frame_idx] = mask

    finally:
        predictor.handle_request({
            "type": "close_session",
            "session_id": session_id,
        })
        info["objects"] = {str(t): list(v.values()) for t, v in sorted(objects.items())}
        info["multi_object_frames"] = sorted(t for t, v in objects.items() if len(v) > 1)

    return masks_by_frame


def rim_band(fov_mask, rim_frac=RIM_FRAC):
    """The outer band of the circular view, RIM_FRAC of its radius wide (>= 6 px)."""
    fov = fov_mask.astype(bool)
    width = max(6, int(round(rim_frac * math.sqrt(fov.sum() / math.pi))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    return fov & ~cv2.erode(fov.astype(np.uint8), kernel).astype(bool)


def frame_status(masks_by_frame, fov_mask, n_frames, min_area=MIN_TOOL_AREA,
                 rim_min_px=RIM_MIN_PX, frames=None, max_frac=MAX_HIT_FRAC,
                 max_saturation=MAX_SATURATION):
    """Per-frame instrument status.

        tool       mask >= min_area that reaches the edge band of the view
        no_rim     same, but not reaching the edge (usually SAM3 masked only
                   the instrument's jaw/tip); counts as tool present, no tip
        too_large  mask covering more than max_frac of the view (not an instrument)
        not_metal  median HSV saturation of the masked pixels above
                   max_saturation: red tissue or clot, not grey metal (needs
                   frames; tuned on test clips 1-5, see the README)
        small      mask below min_area
        none       no mask
    """
    fov = fov_mask.astype(bool)
    band = rim_band(fov)
    fov_area = float(fov.sum())
    status = []
    for t in range(n_frames):
        m = masks_by_frame.get(t)
        if m is None or not m.any():
            status.append("none")
            continue
        area = m.sum()
        if area < min_area:
            status.append("small")
        elif max_frac is not None and (m & fov).sum() > max_frac * fov_area:
            status.append("too_large")
        elif (frames is not None and max_saturation is not None and
              np.median(cv2.cvtColor(frames[t], cv2.COLOR_BGR2HSV)[..., 1][m]) > max_saturation):
            status.append("not_metal")
        elif (m & band).sum() < rim_min_px:
            status.append("no_rim")
        else:
            status.append("tool")
    return status


STATUSES = ("tool", "no_rim", "too_large", "not_metal", "small", "none")


def tool_intervals(status, fps, bridge_s=BRIDGE_S, min_interval_s=MIN_INTERVAL_S,
                   present=PRESENT):
    """Tool-present intervals and the "no tool" gaps between them.

    A frame is present when its status is in `present` ("tool" and "no_rim"
    by default). Runs of other frames between two present frames that last at
    most bridge_s are dropouts: bridged into the interval. Anything longer
    splits intervals. Intervals shorter than min_interval_s are kept but
    marked usable=False (too short for tissue tracking).

    Returns (labels, intervals, gaps): labels[t] is "present", "bridged" or
    "no_tool"; intervals and gaps are lists of dicts with inclusive frame
    ranges, times in seconds and per-status frame counts.
    """
    n = len(status)
    bridge = int(round(bridge_s * fps))
    labels = ["present" if s in present else "no_tool" for s in status]
    idx = [t for t, s in enumerate(status) if s in present]
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= bridge + 1:
            for t in range(a + 1, b):
                labels[t] = "bridged"

    def runs(pred):
        out, start = [], None
        for t in range(n + 1):
            inside = t < n and pred(labels[t])
            if inside and start is None:
                start = t
            elif not inside and start is not None:
                out.append((start, t - 1))
                start = None
        return out

    def describe(a, b):
        span = status[a:b + 1]
        return {"start_frame": a, "end_frame": b, "start_s": round(a / fps, 3),
                "end_s": round((b + 1) / fps, 3), "duration_s": round((b - a + 1) / fps, 3),
                "frames": b - a + 1, **{f"frames_{k}": span.count(k) for k in STATUSES}}

    intervals = []
    for k, (a, b) in enumerate(runs(lambda lab: lab != "no_tool")):
        d = describe(a, b)
        d.update(interval=k + 1, frames_bridged=labels[a:b + 1].count("bridged"),
                 usable=d["duration_s"] >= min_interval_s)
        intervals.append(d)
    gaps = [describe(a, b) for a, b in runs(lambda lab: lab == "no_tool")]
    return labels, intervals, gaps


def load_intervals(video, cache_dir=None):
    """Tool-present intervals that step 1 wrote to <clip>_tool_intervals.csv.

    Returns the "tool" rows with int frame numbers and a bool `usable`, in
    time order. Raises FileNotFoundError if step 1 has not been run on the clip.
    """
    path = cache_path(video, cache_dir, "tool_intervals", ".csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run step 1 first "
                                f"(python 01_tool_mask.py {video})")
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["kind"] == "tool"]
    return [{**r, "interval": int(r["interval"]), "start_frame": int(r["start_frame"]),
             "end_frame": int(r["end_frame"]), "usable": r["usable"] == "True"} for r in rows]


def merge_runs(run_masks, fov_mask, n_frames, frames=None, min_area=MIN_TOOL_AREA):
    """Combine SAM3 runs frame by frame (first run first).

    Each frame takes the first run whose mask has "tool" status; failing that
    the first with "no_rim"; failing that the first run that has any mask (so
    rejected masks stay visible in the overlay). Returns (masks, source) where
    source[t] is the index of the run used, or None.
    """
    statuses = [frame_status(m, fov_mask, n_frames, min_area, frames=frames) for m in run_masks]
    masks, source = {}, [None] * n_frames
    for t in range(n_frames):
        order = ([i for i, st in enumerate(statuses) if st[t] == "tool"]
                 + [i for i, st in enumerate(statuses) if st[t] == "no_rim"]
                 + [i for i, m in enumerate(run_masks) if t in run_masks[i] and run_masks[i][t].any()])
        if order:
            source[t] = order[0]
            masks[t] = run_masks[order[0]][t]
    return masks, source


def fuse_masks(masks_by_frame, frames, status, intervals, window=FUSE_WINDOW,
               present=PRESENT, scale=2):
    """Temporal majority vote of instrument masks along optical flow.

    SAM3 masks flicker from frame to frame: for a frame or two they leak into
    tissue next to or grasped by the instrument, drop the jaw or part of the
    shaft, or their outline wobbles, and the tip and contour follow. For
    every frame whose status is in `present`, the masks of up to `window`
    present frames either side in the same tool interval are warped into it
    with dense optical flow (Farneback at 1/scale resolution), and a pixel is
    kept if most of those masks, its own included, cover it. The flow follows
    real motion; one-frame leaks and dropouts are voted out. Other frames
    keep their mask. Returns a new dict.
    """
    out = dict(masks_by_frame)
    if not window:
        return out
    h, w = frames[0].shape[:2]
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (w // scale, h // scale))
             for f in frames]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    interval_of = {t: k for k, iv in enumerate(intervals)
                   for t in range(iv["start_frame"], iv["end_frame"] + 1)}
    keep = {t for t, s in enumerate(status) if s in present and t in masks_by_frame}
    for t in sorted(keep):
        neighbours = [t + k for k in range(-window, window + 1)
                      if k and t + k in keep and interval_of.get(t + k) == interval_of.get(t)]
        if not neighbours:
            continue
        votes = masks_by_frame[t].astype(np.uint8)
        for n in neighbours:
            # Backward flow: frame t at x looks like frame n at x + flow(x).
            flow = cv2.calcOpticalFlowFarneback(small[t], small[n], None,
                                                0.5, 4, 21, 4, 7, 1.5, 0)
            flow = cv2.resize(flow, (w, h)) * scale
            votes += cv2.remap(masks_by_frame[n].astype(np.uint8), xx + flow[..., 0],
                               yy + flow[..., 1], cv2.INTER_NEAREST)
        # The vote boundary is ragged where warped outlines disagree by a
        # pixel or two; a median filter smooths it and drops specks.
        fused = (2 * votes > len(neighbours) + 1).astype(np.uint8)
        out[t] = cv2.medianBlur(fused * 255, FUSE_MEDIAN_PX) > 0
    return out


def _distal_cap_tip(mask, band, cap_frac=TIP_CAP_FRAC):
    """Tip = mean of the mask pixels farthest from where the mask enters the view.

    The entry point is the centroid of the largest patch where the mask meets
    the edge band (several patches happen when a mask touches the edge
    twice). Averaging over the far end of the instrument is much less
    sensitive to skeleton spurs and jaw corners than picking one endpoint.
    """
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return None
    comp = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    contact = (comp & band).astype(np.uint8)
    k, clab, cst, ccen = cv2.connectedComponentsWithStats(contact, 8)
    if k <= 1 or cst[1:, cv2.CC_STAT_AREA].max() < RIM_MIN_PX:
        return None
    entry = ccen[1 + int(np.argmax(cst[1:, cv2.CC_STAT_AREA]))]
    ys, xs = np.nonzero(comp)
    d = np.hypot(xs - entry[0], ys - entry[1])
    cap = d >= (1 - cap_frac) * d.max()
    return int(round(xs[cap].mean())), int(round(ys[cap].mean()))


def _filter_track(tips, intervals, radius, win=TIP_FILTER_WIN, smooth=TIP_SMOOTH):
    """Outlier rejection then smoothing of tip positions, never across intervals.

    A tip more than `radius` px from the median of the tips within +/-win
    frames (same interval) is an outlier and is replaced by interpolation
    from its kept neighbours; then a centred moving average over +/-smooth
    frames. Frames without a raw tip stay without one.
    """
    out = {}
    for iv in intervals:
        fr = [t for t in range(iv["start_frame"], iv["end_frame"] + 1) if t in tips]
        if not fr:
            continue
        pts = np.array([tips[t] for t in fr], float)
        keep = np.ones(len(fr), bool)
        for i in range(len(fr)):
            lo, hi = max(0, i - win), min(len(fr), i + win + 1)
            if np.hypot(*(pts[i] - np.median(pts[lo:hi], axis=0))) > radius:
                keep[i] = False
        if keep.sum() >= 2:
            idx = np.array(fr)
            for j in (0, 1):
                pts[~keep, j] = np.interp(idx[~keep], idx[keep], pts[keep, j])
        for i, t in enumerate(fr):
            lo, hi = max(0, i - smooth), min(len(fr), i + smooth + 1)
            p = pts[lo:hi].mean(axis=0)
            out[t] = (int(round(p[0])), int(round(p[1])))
    return out


def estimate_tips(masks_by_frame, status, intervals, fov_mask, tip_mode="stable", tip_status=("tool",)):
    """Tool tips for frames whose status is in tip_status.

    tip_mode "stable" (default): distal-cap tip per frame, then outlier
    rejection and light smoothing within each tool interval; a smoothed tip
    more than TIP_SNAP_PX off its frame's mask is snapped to the nearest
    mask pixel. "skeleton": the
    per-frame deepest skeleton endpoint (tool_tip.estimate_tool_tip), as before.
    """
    if tip_mode not in ("stable", "skeleton"):
        raise ValueError(f"tip_mode must be stable or skeleton, not {tip_mode!r}")
    raw = {}
    band = rim_band(fov_mask)
    for t, s in enumerate(status):
        if s not in tip_status or t not in masks_by_frame:
            continue
        tip = (_distal_cap_tip(masks_by_frame[t], band) if tip_mode == "stable" else None)
        if tip is None:
            tip = estimate_tool_tip(masks_by_frame[t], fov_mask)
        if tip is not None:
            raw[t] = tip
    if tip_mode == "skeleton":
        return raw
    radius = TIP_FILTER_RADIUS_FRAC * math.sqrt(fov_mask.sum() / math.pi)
    tips = _filter_track(raw, intervals, radius)
    # Smoothing can leave a tip between two positions of a fast-moving
    # instrument. A few pixels ahead of the instrument is harmless (that is
    # where it touches tissue); further off this frame's mask, snap it to the
    # nearest mask pixel.
    for t, (x, y) in list(tips.items()):
        m = masks_by_frame[t]
        h, w = m.shape
        x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        if not m[y, x]:
            dist, (iy, ix) = distance_transform_edt(~m, return_indices=True)
            if dist[y, x] > TIP_SNAP_PX:
                tips[t] = (int(ix[y, x]), int(iy[y, x]))
    return tips


def _sam3_run(video_in, prompt, prompt_frame, frames, fov_mask, min_area, delay, cache,
              reuse, verbose):
    """One SAM3 run (one confirmation delay), cached at `cache` with a JSON record."""
    if reuse and os.path.exists(cache):
        with np.load(cache) as data:
            masks = {int(k): data[k] for k in data.files}
        rec_path = os.path.splitext(cache)[0] + ".json"
        info = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
        if verbose:
            print(f"loaded {len(masks)} masks from {cache}")
        return masks, info
    h, w = frames[0].shape[:2]
    info = {}
    masks = segment_tool(video_in, prompt, prompt_frame, n_frames=len(frames),
                         frame_shape=(h, w), min_hit_area=min_area, info=info,
                         fov_mask=fov_mask, hotstart_delay=delay)
    if verbose:
        if info.get("prompt_frame") is None:
            print(f"SAM3 (delay {delay}) found no instrument of >= {min_area} px on any of "
                  f"{info.get('frames_scanned', 0)} frames")
        elif info["mode"] == "scan":
            print(f"SAM3 (delay {info.get('hotstart_delay')}) seed frame {info['prompt_frame']} "
                  f"(first hit after scanning {info['frames_scanned']} frames, "
                  f"{info['seed_area_px']:.0f} px); propagated forward and backward")
        else:
            print(f"SAM3 (delay {info.get('hotstart_delay')}) seed frame {info['prompt_frame']} "
                  "(fixed); propagated forward and backward")
        for r in info.get("scan_rejected", [])[:10]:
            print(f"  scan rejected frame {r['frame']}: {r['reason']} ({r['area_px']} px)")
        if len(info.get("scan_rejected", [])) > 10:
            print(f"  ... {len(info['scan_rejected']) - 10} more rejections in the JSON record")
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        np.savez_compressed(cache, **{str(k): v for k, v in masks.items()})
        with open(os.path.splitext(cache)[0] + ".json", "w") as f:
            json.dump({"video": video_in, "prompt": prompt, **info,
                       "frames_with_mask": len(masks)}, f, indent=1)
    return masks, info


def _fused_masks(masks, frames, status, intervals, window, present, mask_cache, reuse, verbose):
    """fuse_masks, cached at <mask cache stem>_fused.npz with its settings."""
    cache = f"{os.path.splitext(mask_cache)[0]}_fused.npz" if mask_cache else None
    key = f"window={window} median={FUSE_MEDIAN_PX} present={','.join(present)}"
    if (cache and reuse and os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(mask_cache)):
        with np.load(cache) as data:
            if str(data["_settings"]) == key:
                if verbose:
                    print(f"loaded fused masks from {cache}")
                return {**masks, **{int(k): data[k] for k in data.files if k != "_settings"}}
    if verbose:
        print(f"fusing masks over +/-{window} frames along optical flow ...")
    fused = fuse_masks(masks, frames, status, intervals, window, present)
    if cache:
        changed = {t: m for t, m in fused.items() if m is not masks.get(t)}
        np.savez_compressed(cache, _settings=np.array(key),
                            **{str(t): m for t, m in changed.items()})
    return fused


def analyze_clip(video_in, prompt=TOOL_PROMPT, prompt_frame=None,
                 min_area=MIN_TOOL_AREA, verbose=True, mask_cache=None,
                 reuse_cache=True, edge_rule="flag", hotstart_delays=HOTSTART_DELAYS,
                 tip_mode="stable", fuse_window=FUSE_WINDOW):
    """Segment the tool and locate its tip on every frame of a clip.

    Draws nothing: the returned frames are the decoded originals, which is
    what motion analysis downstream needs.

    prompt_frame: None scans for the first frame with an instrument (see
        segment_tool); an int seeds SAM3 on that frame.
    min_area: smallest instrument (px) that counts as a scan hit or a tool.
    hotstart_delays: one SAM3 run per confirmation delay (frames), merged
        frame by frame in this order (merge_runs). The default (15, 5) uses
        SAM3's own delay and falls back to a 5-frame delay, which picks up
        instruments the default misses right after a seed or an exchange.
    edge_rule: masks not reaching the edge of the view ("no_rim") count as
        tool present but get no tip with "flag" (default); are removed and
        count as absent with "drop"; get a tip like any other with "off".
    tip_mode: "stable" (distal cap + temporal filter, default) or "skeleton"
        (per-frame deepest skeleton endpoint, the previous behaviour).
    fuse_window: masks of tool-present frames are replaced by a flow-warped
        majority vote over +/-fuse_window frames (fuse_masks; 0 = raw SAM3
        masks). Statuses and intervals still come from the raw masks; tips
        and the returned masks use the fused ones. Cached as
        <cache stem>_fused.npz, redone when the mask cache is newer.
    mask_cache: optional .npz path of the merged masks. Loaded if it exists
        (unless reuse_cache=False). Otherwise each run is loaded from, or
        written to, <cache stem>_h<delay>.npz, and the merge is written to
        mask_cache with a JSON record of which run every frame came from.
        SAM3 needs most of a GPU, so caching lets downstream analysis re-run
        without one.

    Returns:
        frames, fps, masks_by_frame, tips_by_frame, fov_mask
    """
    if edge_rule not in ("flag", "drop", "off"):
        raise ValueError(f"edge_rule must be flag, drop or off, not {edge_rule!r}")
    frames, fps = read_frames(video_in)
    height, width = frames[0].shape[:2]

    # The field of view is fixed for the clip. Build it from a per-pixel max
    # over sampled frames so a momentarily dark frame cannot shrink it. It is
    # needed before SAM3 runs: scan hits must reach the edge of the view.
    fov_mask = compute_fov_mask(np.max(np.stack(frames[::5]), axis=0))

    def fit(masks):
        # Resize any mask that came back at a different resolution, once,
        # here, so every consumer sees masks that line up with the frames.
        for t, m in list(masks.items()):
            if m.shape != (height, width):
                masks[t] = cv2.resize(m.astype(np.uint8), (width, height),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
        return masks

    if mask_cache and reuse_cache and os.path.exists(mask_cache):
        with np.load(mask_cache) as data:
            masks_by_frame = fit({int(k): data[k] for k in data.files})
        if verbose:
            print(f"loaded {len(masks_by_frame)} masks from {mask_cache}")
    else:
        delays = list(hotstart_delays) or [None]
        run_masks, run_info = [], []
        for d in delays:
            cache = (f"{os.path.splitext(mask_cache)[0]}_h{'default' if d is None else d}.npz"
                     if mask_cache else None)
            m, info = _sam3_run(video_in, prompt, prompt_frame, frames, fov_mask, min_area,
                                d, cache, reuse_cache, verbose)
            run_masks.append(fit(m))
            run_info.append(info)
        masks_by_frame, source = merge_runs(run_masks, fov_mask, len(frames), frames, min_area)
        if verbose and len(delays) > 1:
            used = {d: sum(1 for s in source if s == i) for i, d in enumerate(delays)}
            print(f"merged SAM3 runs {delays}: frames taken from each run {used}")
        if mask_cache:
            os.makedirs(os.path.dirname(mask_cache) or ".", exist_ok=True)
            np.savez_compressed(mask_cache, **{str(k): v for k, v in masks_by_frame.items()})
            objects = {}
            for t, i in enumerate(source):
                if i is not None and str(t) in run_info[i].get("objects", {}):
                    objects[str(t)] = run_info[i]["objects"][str(t)]
            with open(os.path.splitext(mask_cache)[0] + ".json", "w") as f:
                json.dump({"video": video_in, "prompt": prompt, "hotstart_delays": delays,
                           "prompt_frame": run_info[0].get("prompt_frame"),
                           "runs": [{k: v for k, v in i.items() if k != "objects"} for i in run_info],
                           "source_run": source, "objects": objects,
                           "multi_object_frames": sorted(int(t) for t, v in objects.items() if len(v) > 1),
                           "frames_with_mask": len(masks_by_frame)}, f, indent=1)
            if verbose:
                print(f"cached {len(masks_by_frame)} merged masks to {mask_cache}")

    status = frame_status(masks_by_frame, fov_mask, len(frames), min_area, frames=frames)
    present = ("tool",) if edge_rule == "drop" else PRESENT
    if edge_rule == "drop":
        for t, s in enumerate(status):
            if s == "no_rim":
                masks_by_frame.pop(t, None)
    _, intervals, gaps = tool_intervals(status, fps, present=present)
    if mask_cache:
        # Later steps read the intervals from this CSV. Step 1's CLI writes it
        # with its own --bridge-s/--min-interval-s; a script that triggered
        # SAM3 itself writes it here with the defaults, never overwriting.
        intervals_csv = cache_path(video_in, os.path.dirname(mask_cache), "tool_intervals", ".csv")
        if not os.path.exists(intervals_csv):
            write_intervals(intervals_csv, intervals, gaps)
            if verbose:
                print(f"wrote {intervals_csv} (default bridging)")
    if fuse_window:
        masks_by_frame = _fused_masks(masks_by_frame, frames, status, intervals, fuse_window,
                                      present, mask_cache, reuse_cache, verbose)
    tip_status = ("tool", "no_rim") if edge_rule == "off" else ("tool",)
    tips_by_frame = estimate_tips(masks_by_frame, status, intervals, fov_mask, tip_mode, tip_status)

    if verbose:
        print(f"FOV: {int(fov_mask.sum())} px "
              f"({100 * fov_mask.mean():.1f}% of frame)")
        print(f"{len(frames)} frames, {len(masks_by_frame)} with a tool mask, "
              f"{len(tips_by_frame)} with a tip estimate ({tip_mode} tips).")
        counts = {k: status.count(k) for k in STATUSES if k not in ("tool", "none") and status.count(k)}
        if counts:
            print(f"other mask statuses: {counts} (no_rim counts as present without a tip"
                  + (", removed by --edge-rule drop" if edge_rule == "drop" else "") + ")")

    return frames, fps, masks_by_frame, tips_by_frame, fov_mask


def render_overlay(video_out, frames, fps, masks_by_frame, tips_by_frame,
                   status=None, labels=None, intervals=None, draw=None, text=True):
    """Burn masks, tips and a tip trail into the frames and write a video.

    With status/labels/intervals (from frame_status and tool_intervals), each
    frame also shows its interval or "no tool", and masks flagged by the edge
    rule are drawn in orange. draw(frame, frame_idx), if given, adds more on
    top of the mask, under the tip. text=False leaves out all writing.

    Mutates `frames` in place.
    """
    height, width = frames[0].shape[:2]

    writer = cv2.VideoWriter(
        video_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    interval_of = {}
    for iv in intervals or []:
        for t in range(iv["start_frame"], iv["end_frame"] + 1):
            interval_of[t] = iv

    trail = []

    for frame_idx, frame in enumerate(frames):
        st = status[frame_idx] if status is not None else "tool"
        flagged = st == "no_rim"
        rejected = st in ("too_large", "not_metal", "small")
        color = FLAG_COLOR if flagged else REJECT_COLOR if rejected else MASK_COLOR
        mask = masks_by_frame.get(frame_idx)
        if mask is not None and mask.any():
            frame[mask] = (
                (1 - MASK_ALPHA) * frame[mask] + MASK_ALPHA * np.array(color)
            ).astype(np.uint8)

            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(frame, contours, -1, color, 2)

        if text and labels is not None:
            iv = interval_of.get(frame_idx)
            if iv is not None:
                head = (f"tool interval {iv['interval']}"
                        + ("" if iv["usable"] else " (too short)")
                        + (" | bridged gap" if labels[frame_idx] == "bridged" else ""))
                head_color = (255, 255, 255)
            else:
                head, head_color = "no tool", (200, 200, 200)
            cv2.putText(frame, head, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        head_color, 2, cv2.LINE_AA)
        if text and flagged:
            cv2.putText(frame, "mask does not reach the edge of the view (present, no tip)",
                        (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, FLAG_COLOR, 2, cv2.LINE_AA)
        elif text and rejected:
            reason = {"too_large": "covers most of the view", "not_metal": "red, not metal",
                      "small": "too small"}[st]
            cv2.putText(frame, f"mask rejected: {reason}", (12, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, REJECT_COLOR, 2, cv2.LINE_AA)
        if draw is not None:
            draw(frame, frame_idx)

        tip = tips_by_frame.get(frame_idx)
        if tip is not None:
            trail.append((frame_idx, tip))

        # Only tips from the last TRAIL_LEN frames: older ones drew stale lines.
        recent = [(f, p) for f, p in trail if frame_idx - f < TRAIL_LEN]
        for (fa, a), (fb, b) in zip(recent, recent[1:]):
            if fb - fa <= TRAIL_MAX_GAP:
                cv2.line(frame, a, b, TRAIL_COLOR, 2, cv2.LINE_AA)

        if tip is not None:
            cv2.circle(frame, tip, 13, TIP_COLOR, 2, cv2.LINE_AA)
            cv2.drawMarker(frame, tip, TIP_COLOR, cv2.MARKER_CROSS, 18, 2,
                           cv2.LINE_AA)
            if text:
                cv2.putText(
                    frame, f"tip {tip[0]},{tip[1]}", (tip[0] + 18, tip[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, TIP_COLOR, 2, cv2.LINE_AA,
                )

        if text:
            cv2.putText(
                frame, f"frame {frame_idx}", (12, height - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
            )

        writer.write(frame)

    writer.release()


def write_csv(path, rows):
    if not rows:
        with open(path, "w") as f:
            f.write("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_intervals(path, intervals, gaps):
    """<clip>_tool_intervals.csv: tool-present intervals, then the no-tool gaps."""
    write_csv(path, [{"kind": "tool", **iv} for iv in intervals]
              + [{"kind": "no_tool", "interval": "", **g, "frames_bridged": "", "usable": ""}
                 for g in gaps])


def write_timeline(prefix, status, labels, intervals, fps, objects=None,
                   seed_frame=None, title=""):
    """Per-frame CSV and a strip plot of the tool timeline.

    Writes <prefix>_tool_frames.csv and <prefix>_tool_timeline.png. `objects`
    is the per-frame SAM3 object list from the _masks.json record, if any.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    objects = objects or {}
    rows = []
    for t, (s, lab) in enumerate(zip(status, labels)):
        objs = objects.get(str(t), [])
        iv = next((i["interval"] for i in intervals
                   if i["start_frame"] <= t <= i["end_frame"]), "")
        rows.append({"frame": t, "time_s": round(t / fps, 3), "status": s, "label": lab,
                     "interval": iv, "sam3_objects": len(objs) if objects else "",
                     "sam3_ids": " ".join(str(o["id"]) for o in objs),
                     "sam3_scores": " ".join("-" if o["score"] is None else f"{o['score']:.2f}"
                                             for o in objs)})
    write_csv(prefix + "_tool_frames.csv", rows)

    colors = {"tool": "#16a34a", "no_rim": "#f97316", "too_large": "#a855f7",
              "not_metal": "#be185d", "small": "#a3a3a3", "none": "#f3f4f6"}
    n = len(status)
    fig, ax = plt.subplots(3 if objects else 2, 1, figsize=(14, 3.6 if objects else 2.8),
                           sharex=True, layout="constrained",
                           gridspec_kw={"height_ratios": [1, 1, 1] if objects else [1, 1]})
    t = np.arange(n) / fps
    for k, s in enumerate(status):
        ax[0].axvspan(t[k], t[k] + 1 / fps, color=colors[s], lw=0)
    ax[0].set_yticks([])
    ax[0].set_title("Mask per frame: green = tool, orange = does not reach the edge (present, "
                    "no tip), purple = covers most of the view, crimson = red not metal, "
                    "grey = below min area, white = none"
                    + (f"; seed frame {seed_frame}" if seed_frame is not None else ""),
                    fontsize=8, loc="left")
    if seed_frame is not None:
        ax[0].axvline(seed_frame / fps, color="black", lw=1.5)
    for iv in intervals:
        ax[1].axvspan(iv["start_s"], iv["end_s"], color="#16a34a" if iv["usable"] else "#86efac",
                      lw=0)
        ax[1].text((iv["start_s"] + iv["end_s"]) / 2, 0.5, f"{iv['interval']}", ha="center",
                   va="center", fontsize=8, color="white" if iv["usable"] else "black")
    for k, lab in enumerate(labels):
        if lab == "bridged":
            ax[1].axvspan(t[k], t[k] + 1 / fps, ymin=0.0, ymax=0.25, color="#facc15", lw=0)
    ax[1].set_yticks([])
    ax[1].set_title("Tool-present intervals (pale = shorter than the minimum, yellow = "
                    "bridged dropout); gaps = no tool", fontsize=8, loc="left")
    if objects:
        ax[2].step(t, [r["sam3_objects"] if r["sam3_objects"] != "" else 0 for r in rows],
                   where="post", color="black", lw=1)
        ax[2].set_ylabel("SAM3\nobjects", fontsize=8)
        ax[2].set_yticks(range(0, max(2, max(len(v) for v in objects.values()) + 1)))
    ax[-1].set_xlabel("time (s)")
    ax[-1].set_xlim(0, n / fps)
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.savefig(prefix + "_tool_timeline.png", dpi=110, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="SAM3 instrument masks and tips for a clip; caches "
                    "results/tool_masks/<clip>_masks.npz and writes an overlay video.")
    p.add_argument("video")
    p.add_argument("overlay", nargs="?", default=None,
                   help="overlay video (default results/tool_overlays/<clip>_tool_overlay.mp4)")
    p.add_argument("--prompt-frame", type=int, default=None,
                   help="seed SAM3 on this frame instead of scanning for the first hit")
    p.add_argument("--min-area", type=int, default=MIN_TOOL_AREA,
                   help="smallest instrument (px) that counts as a scan hit, gets a tip "
                        "and counts as tool present")
    p.add_argument("--edge-rule", choices=("flag", "drop", "off"), default="flag",
                   help="masks not reaching the edge of the view: flag (present, no tip; "
                        "default), drop (remove; absent) or off (present with a tip)")
    p.add_argument("--tip-mode", choices=("stable", "skeleton"), default="stable",
                   help="stable: distal cap + temporal filter (default); skeleton: per-frame "
                        "deepest skeleton endpoint (previous behaviour)")
    p.add_argument("--bridge-s", type=float, default=BRIDGE_S,
                   help="tool gaps up to this long are dropouts, bridged into one interval")
    p.add_argument("--min-interval-s", type=float, default=MIN_INTERVAL_S,
                   help="intervals shorter than this are marked too short for tissue tracking")
    p.add_argument("--overwrite", action="store_true",
                   help="ignore an existing mask cache and run SAM3 again")
    p.add_argument("--cache-dir", default=TOOL_MASK_DIR,
                   help="folder for the mask cache, its JSON record and the intervals CSV")
    p.add_argument("--hotstart-delays", type=int, nargs="+", default=list(HOTSTART_DELAYS),
                   help="one SAM3 run per confirmation delay (frames), merged in this order "
                        "(default: 15 5)")
    p.add_argument("--fuse-window", type=int, default=FUSE_WINDOW,
                   help="steady the masks: majority vote over +/- this many frames along "
                        "optical flow (default 2; 0 = raw SAM3 masks)")
    args = p.parse_args(argv)

    stem = os.path.splitext(os.path.basename(args.video))[0]
    video_out = args.overlay or os.path.join("results", "tool_overlays",
                                             stem + "_tool_overlay.mp4")
    if os.path.dirname(video_out):
        os.makedirs(os.path.dirname(video_out), exist_ok=True)
    mask_cache = cache_path(args.video, args.cache_dir)
    record_path = os.path.splitext(mask_cache)[0] + ".json"
    if os.path.exists(mask_cache) and not args.overwrite:
        print(f"using existing {mask_cache}; pass --overwrite to run SAM3 again "
              "(--prompt-frame and --hotstart-delays only affect a new SAM3 run)")

    frames, fps, masks_by_frame, tips_by_frame, fov_mask = analyze_clip(
        args.video, prompt_frame=args.prompt_frame, min_area=args.min_area,
        mask_cache=mask_cache, reuse_cache=not args.overwrite, edge_rule=args.edge_rule,
        hotstart_delays=args.hotstart_delays, tip_mode=args.tip_mode,
        fuse_window=args.fuse_window,
    )

    # Timeline from the raw cached masks, so flagged frames are still reported
    # even when --edge-rule drop removed them from masks_by_frame.
    with np.load(mask_cache) as data:
        cached = {int(k): data[k] for k in data.files}
    h, w = frames[0].shape[:2]
    for t, m in list(cached.items()):
        if m.shape != (h, w):
            cached[t] = cv2.resize(m.astype(np.uint8), (w, h),
                                   interpolation=cv2.INTER_NEAREST).astype(bool)
    status = frame_status(cached, fov_mask, len(frames), args.min_area, frames=frames)
    present = ("tool",) if args.edge_rule == "drop" else PRESENT
    labels, intervals, gaps = tool_intervals(status, fps, args.bridge_s, args.min_interval_s,
                                             present=present)
    record = {}
    if os.path.exists(record_path):
        with open(record_path) as f:
            record = json.load(f)

    intervals_csv = cache_path(args.video, args.cache_dir, "tool_intervals", ".csv")
    write_intervals(intervals_csv, intervals, gaps)
    prefix = os.path.join(os.path.dirname(video_out), stem)
    write_timeline(prefix, status, labels, intervals, fps,
                   objects=record.get("objects"), seed_frame=record.get("prompt_frame"),
                   title=f"{args.video}: {len(frames)} frames at {fps:g} fps")
    render_overlay(video_out, frames, fps, masks_by_frame, tips_by_frame,
                   status=status, labels=labels, intervals=intervals)

    print(f"\nTool-present intervals (gaps <= {args.bridge_s:g} s bridged):")
    for iv in intervals:
        print(f"  {iv['interval']}: frames {iv['start_frame']}-{iv['end_frame']} "
              f"({iv['start_s']:.2f}-{iv['end_s']:.2f} s, {iv['duration_s']:.2f} s), "
              f"{iv['frames_bridged']} bridged, {iv['frames_no_rim']} not reaching the edge"
              + ("" if iv["usable"] else "  [shorter than --min-interval-s]"))
    if not intervals:
        print("  none")
    print(f"No-tool gaps: {len(gaps)}; mask statuses: "
          + ", ".join(f"{k} {status.count(k)}" for k in STATUSES if status.count(k)))
    if record.get("multi_object_frames"):
        print(f"Frames where SAM3 merged several objects: {record['multi_object_frames']}")
    print(f"\nWrote {video_out}\n      {intervals_csv}\n      {prefix}_tool_frames.csv"
          f"\n      {prefix}_tool_timeline.png")


if __name__ == "__main__":
    main()
