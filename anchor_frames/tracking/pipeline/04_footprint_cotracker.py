#!/usr/bin/env python
"""Step 4 v2.4: camera motion from three tissue anchors tracked by CoTracker3,
and the nine-region tool-tip footprint, raw and camera-compensated.

    python 04_footprint_cotracker.py media/test_clip_2_15fps.mp4
    ./run_v2_4.sh                   # clips 1-5 -> results/footprints_v2.4/

The anchors, footprint and outputs are step 4's (04_footprint.py, imported
unchanged); what differs is how the anchors are followed and the camera
estimated:

  anchors     three tissues chosen on a reference frame as in step 4
              (tissue_regions segmentation, anchor_scores, choose_anchors);
              up to --points Shi-Tomasi corners inside each (off the tool),
              topped up with a grid where it has little texture.
  tracking    CoTracker3 (online model: a sliding 16-frame window, so memory
              does not grow with the clip) follows those points from the
              reference frame to the end of the clip and, on the reversed
              frames, back to its start, with a visibility per point and
              frame (CoTracker).
  camera      every frame is fitted straight to a reference, never chained
              from frame to frame, so error does not build up: each anchor's
              visible points give its own RANSAC affine, and one shared
              affine comes from equal, spatially balanced samples of the
              anchors, dropping one that disagrees; its error is measured on
              held-out spatial blocks (multi_tissue_footprint). Accepted at
              up to 5% of R. The anchor outlines move with their own affine
              (fit_frame).
  references  when the frames of a tool interval have had no accepted fit for
              --lost-s, a new reference starts: it keeps the anchors whose own
              affine still fits and tops them up to three. Its points,
              tracked backwards, link it to the base view on a recent frame
              where both fit (T_base->new = T_new->u^-1 . T_base->u, accepted
              at half the limit); else it starts its own segment. Each frame
              uses the reference in the oldest segment that fits it, lowest
              error first, so the camera goes back to earlier anchors
              whenever their points are visible and fit again -- after a
              push-in, a pull-out or a tool switch (track_clip). Frames
              outside the tool intervals never start a reference, but are
              fitted, so the anchors stay drawn while the tool is out.
  footprint   as step 4: the step-1 tip wherever step 2 trusts it, raw and
              mapped into the reference view, time-weighted, on the same
              frames (04_footprint.tip_samples, footprints).
  bridge      --motion bridge (v2.4.3.1): all of the above unchanged, then
              optical flow fills only the short gaps (up to --bridge-max-s)
              CoTracker left in the tool intervals, chained from the tracked
              frames either side, and only where it agrees with CoTracker's
              reliable points on that frame -- or, with too few of those,
              with the anchors SAM2 memory follows (bridge_gaps). Flow never
              starts, delays or chooses a reference.

Outputs in <output>/<clip>/ (default results/footprints_v2.4): samples.csv
(per frame), registration.csv (per frame: reference used, errors, visible
points and inliers per anchor), anchors.csv (every tissue scored at every
anchor choice), footprint.json, report.md, config.json, footprint.png,
anchors_frame_<t>.png (one per reference), stabilized.mp4, grid.png (the
nine-region grid on the view), view_circle.json (its fit) and
reference_links.csv (the transform between every two references of a
segment). The grid's
circle is fitted to the FOV mask's rim by RANSAC, so notches and leaks in the
mask do not pull it (view_circle), then to the view's visible edge in the
image (refine_to_edge), and checked against that edge (edge_offsets). Pictures and
video carry no text. T is an image-plane approximation of camera motion, not
a 3D pose. Needs a GPU; the first run downloads CoTracker3 (torch.hub,
about 100 MB).

Like 01-04, load it with importlib.import_module("04_footprint_cotracker").
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _project import ROOT  # noqa: E402  project root; puts every code folder on sys.path
import argparse
import collections
import contextlib
import importlib
import json
import math
import os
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
step4 = importlib.import_module("04_footprint")

OUTPUT_DIR = os.path.join(ROOT, "results",
                          "footprints_v2.4")
NAN = float("nan")


@dataclass
class TrackerConfig:
    points_per_anchor: int = 64     # Shi-Tomasi corners queried in each anchor ...
    min_corners: int = 24           # ... topped up with a grid below this many
    lost_s: float = 0.5             # tool-interval frames without an accepted fit this long
    link_s: float = 5.0             # a new reference links to the base view this far back ...
    link_tries: int = 15            # ... trying at most this many frames
    link_frac: float = 0.5          # link error at most this share of the limit
    max_drift_frac: float = 0.05    # fit error a frame may have (x R)
    max_refs: int = 12              # references per clip
    prefer_px: float = 0.1          # fits within this of each other: the older reference
    # Reference frames (v2.4.1): "first" = the frame where one is needed (v2.4);
    # "scored" = the best of nearby candidate frames (frame_cues, score_candidates).
    ref_select: str = "first"
    first_window_s: float = 2.0     # first reference: candidates in this much of the interval
    ahead_s: float = 1.0            # new reference: candidates from the first missed frame to this past t
    cand_step: int = 2              # every this many frames
    ref_tries: int = 3              # best candidates tried for anchors before falling back
    persist_s: float = 0.5          # CoTracker window either side of a candidate
    quality_corners: int = 200      # Shi-Tomasi corners over the view per candidate
    quality_min_dist: int = 12
    stable_share: float = 0.8       # visible on this share of the window: a stable point
    grid_cells: int = 6             # spread over a grid_cells x grid_cells grid
    motion_px: float = 10.0         # stillness = 1 / (1 + motion / motion_px)
    weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)   # sharp/still, coverage, spread, unoccluded, persistence
    # Points (v2.4.2): "anchors" = query points in the three anchors (v2.4); "anatomy" =
    # spread over every reliable superpixel (reliable_superpixels, anatomy_points).
    sampling: str = "anchors"
    anatomy_points: int = 384       # points spread across the anatomy
    probe_points: int = 40          # per superpixel, to judge whether it is reliable
    min_valid_frac: float = 0.01    # its valid pixels, as a share of the view
    min_persistence: float = 0.5    # CoTracker keeps this share of its points over +-persist_s
    min_rigidity: float = 0.5       # inlier ratio of their own affine to each end of that window
    anatomy_min_cover: float = 0.0  # reliable superpixels covering less of the view than this:
                                    # topped up with the persistent ones that failed rigidity
                                    # (most rigid first) so points span the view (0 = off)
    inlier_px: float = 3.0          # a valid correspondence, a passed cycle check: within this
    cycle_every: int = 5            # cycle-check every this many frames a reference is used on,
    cycle_min_gap: int = 3          # those at least this many frames from it
    # Camera motion (v2.4.3): "cotracker" = every frame fitted straight to a reference
    # (v2.4); "flow" = dense optical flow chained frame to frame, CoTracker3 checking it
    # for drift, and CoTracker3 + SAM2 memory + depth reconnecting where flow fails.
    motion: str = "cotracker"
    flow_grid_px: int = 8           # flow vectors sampled every this many px ...
    tool_exclude_px: int = 30       # ... outside the tool dilated by this (manipulated tissue)
    flow_rim_px: int = 24           # ... this far inside the view's rim (static: biases DIS)
    flow_glare_px: int = 8          # ... and this far from glare
    flow_fb_px: float = 1.5         # forward-backward round trip closes within this
    weight_scale_px: float = 80.0   # weight = 1 - exp(-distance from the tool / this)
    flow_tol_px: float = 2.0        # RANSAC tolerance of the flow affine
    flow_min_share: float = 0.5     # a pair is reliable with this weighted inlier share,
    flow_min_inliers: int = 50      # this many inliers
    flow_max_err_px: float = 2.0    # and at most this held-out error
    drift_max_frac: float = 0.025   # chain vs CoTracker beyond this (x R): corrected (flow);
                                    # a bridge must agree within it (bridge)
    move_window_s: float = 0.5      # fast move: zoom rate (summed log-scale over this long)
    move_tau: float = 0.25          # above this (~28% in 0.5 s)
    sam2_window_s: float = 3.0      # SAM2 re-finds the anchors this far past a break
    sam2_margin_px: int = 5         # a reconnecting point within its anchor's SAM2 mask + this
    depth_sigma: float = 0.25       # depth-band weight width (relative depth 0-1)
    # Bridge (v2.4.3.1, motion "bridge"): v2.4.1 unchanged, then flow fills CoTracker's
    # short gaps where CoTracker's reliable points (else SAM2's anchors) agree with it.
    bridge_max_s: float = 1.0       # gaps up to this long are bridged
    bridge_min_points: int = 10     # reliable CoTracker points needed to check a frame
    bridge_min_anchors: int = 2     # else anchors SAM2 follows that must agree (a majority)
    holdout_lengths: tuple = (1, 2, 4, 8, 15)   # hidden windows (frames) to test the bridge on
    holdout_windows: int = 40       # per length, evenly spread
    # v2.4.3.2 (each off by default)
    tool_moved_check: bool = False  # anchors: leave out tissue the tool moves (tool_moved)
    moved_px: float = 3.0           # ... its flow off the background's by more than this per frame
    moved_persist: int = 3          # ... on this many consecutive look-ahead frames, while in contact
    moved_contact_frac: float = 0.01  # contact: this share of it within tool_exclude_px of the tool
    moved_min_vectors: int = 20     # flow vectors inside a tissue needed to measure it
    link_check: bool = False        # links: validated over shared frames (validate_link)
    link_min_frames: int = 3        # independent shared frames needed,
    link_gap_s: float = 0.5         # at least this far apart,
    link_min_cells: int = 3         # each fit's inliers in this many nine-region cells,
    link_agree_frac: float = 0.025  # estimates within this (x R, median) of their consensus,
    link_max_flip: float = 0.1      # and at most this share of nearby tool tips changing sector
    link_multi_only: bool = False   # (v2.4.3.3) only frames both fit with 2+ reliable anchors count
    select: str = "oldest"          # competing references: "oldest" segment first (v2.4), or
    select_bin_px: float = 1.0      # "quality": error (in bins of this), spatial support, continuity
    rebase: bool = False            # each segment's base: the reference with most tip time in its grid
    # v2.4.3.3: anchors that move on their own, weighted or excluded at fit time (anchor_confidence)
    moving_anchors: str = "none"    # "none" | "soft" (confidence weights) | "exclude" (strong evidence)
    conf_ring_px: int = 60          # local background: flow within this of the anchor ...
    conf_gap_px: int = 8            # ... beyond this from it,
    conf_min_ring: int = 30         # at least this many vectors,
    conf_depth_tol: float = 0.15    # preferably within this relative depth of the anchor
    conf_window: int = 2            # persistence: medians over t-2..t+2
    conf_noise_mult: float = 1.5    # excess residual = residual - this x the background's own
    conf_floor_px: float = 2.0      # ... or at least this (CoTracker's own frame-to-frame noise:
                                    # static anatomy's residual, 1.7-2.1 px on case_d)
    conf_tau_px: float = 3.0        # suspicion = excess / this, x (1 + beta corr+) (1 + gamma contact)
    conf_beta: float = 1.0          # camera-compensated tool-motion correlation (support only)
    conf_gamma: float = 0.5         # tool contact (a risk only)
    conf_reliable: float = 0.5      # an anchor with weight from this counts as reliable
    excl_excess_px: float = 6.0     # "exclude": excess at least this and tool correlation from
    excl_corr: float = 0.3          # this, or an excess of at least
    excl_strong_px: float = 12.0    # this
    # handover (link tests after v2.4.3.3): a new reference before the current one fails
    handover: bool = False          # start one while the current still fits, once it weakens:
    handover_visible: float = 0.35  # its visible points below this share,
    handover_cells: int = 3         # or its inliers in fewer region cells than this,
    handover_s: float = 0.2         # for this long,
    handover_gap_s: float = 2.0     # and at least this long since the last reference started
    link_pooled: bool = False       # links: pooled similarity over shared frames, judged as
                                    # link_ablation judges them (stable, held-out near the floor)
    link_soft_weights: bool = False # pooled links weigh anchors by anchor_confidence (as
                                    # link_ablation does), whatever moving_anchors says
    link_allow_frac: float = 0.0    # pooled links: held-out within floor + max(4 px, this x R)
    link_agree: str = "sector"      # pooled links: estimates agree by "sector" flips or "tip" distance
    anchor_conf_select: bool = False  # also screen candidate tissues at anchor choice
                                    # (tissue_confidence; untested by the ablation, off in v2.4.3.3)
    seed: int = 0


# --------------------------------------------------------------------------
# CoTracker3


def load_cotracker(device):
    import torch
    return torch.hub.load("facebookresearch/co-tracker", "cotracker3_online").to(device).eval()


class CoTracker:
    """CoTracker3 online over a whole clip. The view's crop is resized to the
    model's resolution once and kept on the CPU as uint8; 16-frame chunks go
    to the GPU as float. track(f, pts, lo, hi) -> (tracks (n, N, 2) in frame
    pixels, visibility (n, N) bool): forward from frame f to hi (default the
    end), and back to lo (default frame 0) on the reversed frames; frames
    outside lo..hi are not visible."""

    def __init__(self, model, frames, fov, device):
        import torch
        self.model, self.device = model, device
        ys, xs = np.nonzero(fov)
        self.x0, self.y0 = int(xs.min()), int(ys.min())
        cw, ch = int(xs.max()) + 1 - self.x0, int(ys.max()) + 1 - self.y0
        H, W = model.interp_shape
        self.scale = np.array([(W - 1) / (cw - 1), (H - 1) / (ch - 1)])
        crop = [cv2.resize(cv2.cvtColor(f[self.y0:self.y0 + ch, self.x0:self.x0 + cw],
                                        cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
                for f in frames]
        self.video = torch.from_numpy(np.stack(crop)).permute(0, 3, 1, 2)[None]

    def _online(self, video, q):
        """One direction, video (1, T, 3, H, W) from the query frame on. One
        shorter than a window is padded with its last frame and the output
        cut back."""
        import torch
        s, T = self.model.step, video.shape[1]
        if T < 2 * s:
            video = torch.cat([video, video[:, -1:].expand(-1, 2 * s - T, -1, -1, -1)], dim=1)

        def chunk(a, b):
            return video[:, a:b].to(self.device).float()

        self.model(video_chunk=chunk(0, 2 * s), is_first_step=True, queries=q)
        tracks = vis = None
        for ind in range(0, max(video.shape[1] - s, 1), s):
            tracks, vis = self.model(video_chunk=chunk(ind, ind + 2 * s))
        return tracks[0].float().cpu().numpy()[:T], vis[0].cpu().numpy().astype(bool)[:T]

    def track(self, f, pts, lo=None, hi=None):
        import torch
        n = self.video.shape[1]
        lo = 0 if lo is None else max(0, lo)
        hi = n - 1 if hi is None else min(n - 1, hi)
        model_xy = ((np.asarray(pts, float) - [self.x0, self.y0]) * self.scale).astype(np.float32)
        q = torch.from_numpy(np.column_stack([np.zeros(len(model_xy), np.float32), model_xy]))
        q = q[None].to(self.device)
        tracks = np.zeros((n, len(model_xy), 2), np.float32)
        vis = np.zeros((n, len(model_xy)), bool)
        with torch.inference_mode():
            for part, back in ((self.video[:, lo:f + 1].flip(1), True),
                               (self.video[:, f:hi + 1], False)):
                if part.shape[1] < 2:           # nothing to track that way
                    tr, vi = model_xy[None], np.ones((1, len(model_xy)), bool)
                else:
                    tr, vi = self._online(part, q)
                tr = tr / self.scale + [self.x0, self.y0]
                if back:
                    tracks[lo:f + 1], vis[lo:f + 1] = tr[::-1], vi[::-1]
                else:
                    tracks[f:hi + 1], vis[f:hi + 1] = tr, vi
        return tracks, vis


# --------------------------------------------------------------------------
# the view's circle (the nine-region grid)


def _circle_lsq(pts):
    a = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
    c, *_ = np.linalg.lstsq(a, (pts ** 2).sum(axis=1), rcond=None)
    cx, cy = c[0] / 2.0, c[1] / 2.0
    return cx, cy, math.sqrt(max(c[2] + cx * cx + cy * cy, 0.0))


def view_circle(fov, center_ratio=1.0 / 3.0, sector_offset_deg=0.0, tol=2.0, trials=500, seed=0):
    """The view's circle, for the nine-region grid. The FOV mask's rim has
    notches (dark tissue or blood at the edge of the view) and leaks (a black
    border not quite black), and a least-squares circle through all of it
    (prompt_geometry.fit_fov_circle) is pulled by both. Here: RANSAC over the
    rim points (those on the image border left out) for the circle most of
    them lie within tol px of, refined by least squares on those. Returns
    (FovGeometry, fit record: centre, radius, share of rim points within tol
    and their median distance, how far the least-squares circle was off)."""
    h, w = fov.shape
    cnts, _ = cv2.findContours(fov.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rim = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    inside = (rim[:, 0] > 1) & (rim[:, 0] < w - 2) & (rim[:, 1] > 1) & (rim[:, 1] < h - 2)
    pts = rim[inside] if inside.sum() >= 20 else rim
    g0 = pg.fit_fov_circle(fov, center_ratio, sector_offset_deg)

    def near(c):
        return np.abs(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) - c[2]) <= tol

    best = (g0.cx, g0.cy, g0.radius)
    best_n = int(near(best).sum())
    rng = np.random.default_rng(seed)
    p1, p2, p3 = (pts[rng.integers(0, len(pts), trials)] for _ in range(3))
    A = np.stack([2 * (p2 - p1), 2 * (p3 - p1)], axis=1)
    b = np.stack([(p2 ** 2).sum(1) - (p1 ** 2).sum(1), (p3 ** 2).sum(1) - (p1 ** 2).sum(1)], axis=1)
    ok = np.abs(np.linalg.det(A)) > 1e-6
    centres = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    radii = np.hypot(*(p1[ok] - centres).T)
    for (cx, cy), r in zip(centres, radii):
        if 0.5 * g0.radius <= r <= 1.5 * g0.radius:
            n = int(near((cx, cy, r)).sum())
            if n > best_n:
                best, best_n = (cx, cy, r), n
    for _ in range(3):
        inl = pts[near(best)]
        if len(inl) < 20:
            break
        best = _circle_lsq(inl)
    d = np.hypot(pts[:, 0] - best[0], pts[:, 1] - best[1]) - best[2]
    inl = np.abs(d) <= tol
    fit = {"cx": round(float(best[0]), 2), "cy": round(float(best[1]), 2),
           "radius": round(float(best[2]), 2), "rim_points": int(len(pts)),
           "rim_within_px": tol, "rim_share_within": round(float(inl.mean()), 4),
           "rim_median_px": round(float(np.median(np.abs(d[inl]))), 3) if inl.any() else NAN,
           "least_squares_off_px": round(float(max(math.hypot(best[0] - g0.cx, best[1] - g0.cy),
                                                   abs(best[2] - g0.radius))), 2)}
    return pg.FovGeometry(float(best[0]), float(best[1]), float(best[2]), center_ratio,
                          sector_offset_deg), fit


def _edge_radii(frames, geom, span=15.0, rays=360, min_step=3.0):
    """The view's visible edge around a circle: on each of `rays` rays from its
    centre, the radius where the clip's brightest pixels (blurred) fall most
    steeply within `span` px of the circle. Rays leaving the image, or with no
    clear edge (a fall of less than min_step grey levels per half pixel: blood
    or shadow at the rim), are not `clear`. Returns (angles, radii, clear)."""
    img = cv2.cvtColor(np.max(np.stack(frames[::5]), axis=0), cv2.COLOR_BGR2GRAY)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
    h, w = img.shape
    rs = np.arange(geom.radius - span, geom.radius + span + 0.25, 0.5)
    ang = np.linspace(0, 2 * np.pi, rays, endpoint=False)
    xs = (geom.cx + np.outer(np.cos(ang), rs)).astype(np.float32)
    ys = (geom.cy + np.outer(np.sin(ang), rs)).astype(np.float32)
    inside = (xs.min(1) >= 0) & (xs.max(1) <= w - 1) & (ys.min(1) >= 0) & (ys.max(1) <= h - 1)
    fall = -np.diff(cv2.remap(img, xs, ys, cv2.INTER_LINEAR), axis=1)
    return ang, rs[fall.argmax(axis=1)] + 0.25, inside & (fall.max(axis=1) >= min_step)


def refine_to_edge(frames, geom, near=4.0, min_rays=60):
    """The circle through the view's visible edge: least squares through the
    edge point of each clear ray within `near` px of geom (the FOV mask's
    threshold edge lies 1-2 px outside it). geom itself, and False, with
    fewer than min_rays such rays."""
    ang, er, clear = _edge_radii(frames, geom)
    keep = clear & (np.abs(er - geom.radius) <= near)
    if keep.sum() < min_rays:
        return geom, False
    pts = np.column_stack([geom.cx + np.cos(ang[keep]) * er[keep],
                           geom.cy + np.sin(ang[keep]) * er[keep]])
    cx, cy, r = _circle_lsq(pts)
    return pg.FovGeometry(float(cx), float(cy), float(r), geom.center_ratio,
                          geom.sector_offset_deg), True


def edge_offsets(frames, geom):
    """An image check of a circle, independent of the FOV mask: on every clear
    ray (_edge_radii), how far the visible edge lies from it. Returns the rays
    used and the median and 90th percentile of |offset| (px)."""
    _, er, clear = _edge_radii(frames, geom)
    off = np.abs(er - geom.radius)[clear]
    return {"edge_rays": int(clear.sum()),
            "edge_offset_median_px": round(float(np.median(off)), 2) if len(off) else NAN,
            "edge_offset_p90_px": round(float(np.percentile(off, 90)), 2) if len(off) else NAN}


def grid_picture(frames, fov, geom):
    """The nine-region grid on the brightest pixels of the clip (where the
    view's edge shows best), cropped to the view. No text."""
    img = np.max(np.stack(frames[::5]), axis=0).copy()
    mtf._cv_grid(img, geom, (255, 255, 255))
    x0, x1, y0, y1 = tracking._crop_box(fov)
    return img[y0:y1, x0:x1]


# --------------------------------------------------------------------------
# references and fits


def query_points(gray, mask, tool_t, fov, cfg):
    """Up to cfg.points_per_anchor Shi-Tomasi corners inside an anchor (eroded,
    off the tool, inside the view), topped up with a grid where it has little
    texture."""
    mc = mtf._CFG
    region = pg.erode(mask, mc.erode_px) & pg.erode(fov, 5)
    if tool_t is not None:
        region &= ~pg.dilate(tool_t, mc.tool_margin_px)
    if not region.any():
        return np.zeros((0, 2), np.float32)
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=cfg.points_per_anchor, qualityLevel=mc.quality,
                                  minDistance=mc.min_distance,
                                  mask=region.astype(np.uint8) * 255, blockSize=7)
    pts = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2), np.float32)
    if len(pts) < cfg.min_corners:
        ys, xs = np.nonzero(region)
        step = max(4, int(math.sqrt(len(xs) / cfg.points_per_anchor)))
        on = (xs % step == 0) & (ys % step == 0)
        grid = np.column_stack([xs[on], ys[on]]).astype(np.float32)
        need = cfg.points_per_anchor - len(pts)
        if len(grid) > need:
            grid = grid[np.linspace(0, len(grid) - 1, need).astype(int)]
        pts = np.vstack([pts, grid])
    return pts.astype(np.float32)


def fit_groups(fit_src, fit_dst, rng, per_group="min"):
    """The shared affine from groups of inlier correspondences ({group: points}).
    "min": multi_tissue_footprint.fit_multi (every group gives as many points
    as the smallest: three anchors weigh the same). "median": the same, but
    each group gives up to the median group size, so that among many
    superpixels one small one does not cut everyone's points; spatially
    balanced within groups, and a group far off the others is rejected, as
    fit_multi does. Returns (M or None, groups used, groups rejected)."""
    if per_group == "min":
        return mtf.fit_multi(fit_src, fit_dst, rng)
    cfg = mtf._CFG
    rel = [h for h in fit_src if len(fit_src[h]) >= cfg.min_inliers]
    rejected, M = [], None
    while rel:
        n_each = int(np.median([len(fit_src[h]) for h in rel]))
        pick = mtf.balanced_sample({h: fit_src[h] for h in rel}, n_each, rng)
        M, _, _ = mtf.fit_affine(np.vstack([fit_src[h][pick[h]] for h in rel]),
                                 np.vstack([fit_dst[h][pick[h]] for h in rel]))
        if M is None or len(rel) < 3:
            break
        res = {h: float(np.median(np.linalg.norm(mtf.apply(M, fit_src[h]) - fit_dst[h], axis=1)))
               for h in rel}
        worst = max(res, key=res.get)
        others = np.median([res[h] for h in rel if h != worst])
        if res[worst] > max(cfg.reject_min_px, cfg.reject_mult * others):
            rejected.append(worst)
            rel.remove(worst)
            continue
        break
    return (M if rel else None), rel, rejected


def fit_frame(ref, t, max_err, seed):
    """Frame t fitted straight to reference `ref`: each anchor's visible
    points (query position -> tracked position) give its own RANSAC affine,
    multi_tissue_footprint.fit_multi the shared one, its held-out blocks the
    error. Accepted (`ok`) at up to max_err."""
    fit_src, fit_dst, ho, own, visible, inliers = {}, {}, {}, {}, {}, {}
    for k in ref.names:
        sel = (ref.owner == k) & ref.vis[t]
        src, dst, hold = ref.pts[sel], ref.tracks[t, sel], ref.hold[sel]
        visible[k] = int(sel.sum())
        M, inl, info = mtf.fit_affine(src[~hold], dst[~hold])
        own[k], inliers[k] = M, info["inliers"]
        if M is not None:
            fit_src[k], fit_dst[k] = src[~hold][inl], dst[~hold][inl]
        ho[k] = (src[hold], dst[hold])
    M, used, rejected = fit_groups(fit_src, fit_dst, np.random.default_rng(seed),
                                   "median" if getattr(ref, "sampling", "anchors") == "anatomy"
                                   else "min")
    err = mtf.heldout_error(M, ho)[0]
    return types.SimpleNamespace(M=M, err=err, ok=M is not None and err == err and err <= max_err,
                                 own=own, used=used, rejected=rejected, visible=visible,
                                 inliers=inliers)


def outlines(ref, fit, fov):
    """ref's anchors on the fitted frame: each moved by its own affine."""
    return {k: step4._warp(ref.masks[k], fit.own[k], fov.shape) & fov
            for k in ref.names if fit.own[k] is not None}


def frame_cues(f, frames, gray, tool, fov, track, cfg, fps):
    """How good frame f is as a reference (v2.4.1). Image cues over the
    well-exposed, tool-free view: sharpness (Laplacian variance), coverage
    (that share of the view), tool share (the step-1 mask's). CoTracker cues
    from up to cfg.quality_corners Shi-Tomasi corners over the view off the
    tool, tracked cfg.persist_s either side: persistence (mean visible share
    over the window), spread (share of the view's grid cells holding a point
    visible on cfg.stable_share of the window) and motion (median px/frame of
    those points around f)."""
    n = len(frames)
    P = max(1, int(round(cfg.persist_s * fps)))
    lo, hi = max(0, f - P), min(n - 1, f + P)
    area = float(fov.sum())
    tl = tool.get(f)
    free = pg.erode(fov, 5)
    if tl is not None:
        free = free & ~pg.dilate(tl, mtf._CFG.tool_margin_px)
    pq = pg.pixel_quality_masks(frames[f], fov, pg.PromptConfig())
    good = free & ~pq["dark"] & ~pq["specular"]
    cues = {"frame": f, "window": f"{lo}-{hi}",
            "sharpness": float(cv2.Laplacian(gray[f], cv2.CV_64F)[good].var()) if good.sum() > 100
            else 0.0,
            "coverage": float(good.sum()) / area,
            "tool_share": float((tl & fov).sum()) / area if tl is not None else 0.0,
            "corners": 0, "persistence": 0.0, "spread": 0.0, "motion_px": NAN}
    pts = cv2.goodFeaturesToTrack(gray[f], maxCorners=cfg.quality_corners,
                                  qualityLevel=mtf._CFG.quality, minDistance=cfg.quality_min_dist,
                                  mask=free.astype(np.uint8) * 255, blockSize=7)
    if pts is None or len(pts) < 8:
        return cues
    pts = pts.reshape(-1, 2).astype(np.float32)
    tracks, vis = track(f, pts, lo, hi)
    win = vis[lo:hi + 1]
    stable = win.mean(axis=0) >= cfg.stable_share
    ys, xs = np.nonzero(fov)
    bx, by = xs.min(), ys.min()
    bw, bh = xs.max() - bx + 1, ys.max() - by + 1
    G = cfg.grid_cells
    cells = {(i, j) for i in range(G) for j in range(G)
             if fov[int(by + (j + 0.5) * bh / G), int(bx + (i + 0.5) * bw / G)]}
    held = {(min(G - 1, int((x - bx) * G / bw)), min(G - 1, int((y - by) * G / bh)))
            for x, y in pts[stable]}
    a, b = max(lo, f - 1), min(hi, f + 1)
    both = vis[a] & vis[b] & (stable if stable.any() else True)
    cues.update(corners=int(len(pts)), persistence=float(win.mean()),
                spread=len(held & cells) / max(len(cells), 1),
                motion_px=(float(np.median(np.linalg.norm(tracks[b, both] - tracks[a, both], axis=1)))
                           / max(b - a, 1) if both.any() and b > a else NAN))
    return cues


def score_candidates(cands, frames, gray, tool, fov, track, cfg, fps):
    """Candidate reference frames scored on the five criteria (each 0-1):
    sharp and still (sqrt of sharpness relative to the best candidate times
    1 / (1 + motion / cfg.motion_px)), coverage, spread, unoccluded (1 - tool
    share) and persistence; score = their weighted geometric mean, so a zero
    rules a frame out. Returns one dict per candidate, ranked (1 = best)."""
    rows = [frame_cues(f, frames, gray, tool, fov, track, cfg, fps) for f in cands]
    top = max((r["sharpness"] for r in rows), default=0.0)
    w = np.asarray(cfg.weights, float)
    for r in rows:
        still = 1.0 / (1.0 + r["motion_px"] / cfg.motion_px) if r["motion_px"] == r["motion_px"] \
            else 0.0
        crit = [math.sqrt((r["sharpness"] / top if top > 0 else 0.0) * still), r["coverage"],
                r["spread"], max(0.0, 1.0 - r["tool_share"]), r["persistence"]]
        r.update(sharp_still=crit[0], unoccluded=crit[3],
                 score=0.0 if min(crit) <= 0 else
                 float(np.exp((w * np.log(crit)).sum() / w.sum())))
    for k, r in enumerate(sorted(rows, key=lambda r: -r["score"]), 1):
        r["rank"] = k
    return rows


def reference_survival(ref, fps, seconds):
    """Mean visible share of a reference's points over the frames within
    `seconds` of it (its own frame left out)."""
    k = max(1, int(round(seconds * fps)))
    n = len(ref.vis)
    near = [t for t in range(max(0, ref.f - k), min(n, ref.f + k + 1)) if t != ref.f]
    return float(ref.vis[near].mean()) if near else NAN


def valid_mask(frame, tool_t, fov):
    """Pixels points may be sampled on (v2.4.2): the view eroded by 5 px, off
    the dilated tool, neither glare nor dark (prompt_geometry.pixel_quality_masks)."""
    pq = pg.pixel_quality_masks(frame, fov, pg.PromptConfig())
    v = pg.erode(fov, 5) & ~pq["specular"] & ~pq["dark"]
    if tool_t is not None:
        v &= ~pg.dilate(tool_t, mtf._CFG.tool_margin_px)
    return v


def _corners(gray, region, n, min_dist=7):
    """Up to n Shi-Tomasi corners in region, topped up with an even grid of
    its pixels where it has fewer."""
    if not region.any() or n <= 0:
        return np.zeros((0, 2), np.float32)
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=n, qualityLevel=mtf._CFG.quality,
                                  minDistance=min_dist, mask=region.astype(np.uint8) * 255,
                                  blockSize=7)
    pts = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2), np.float32)
    if len(pts) < n:
        ys, xs = np.nonzero(region)
        idx = np.linspace(0, len(xs) - 1, min(n - len(pts), len(xs))).astype(int)
        pts = np.vstack([pts, np.column_stack([xs[idx], ys[idx]]).astype(np.float32)])
    return pts.astype(np.float32)


def reliable_superpixels(f, tissues, frames, gray, tool, fov, track, cfg, fps):
    """Which superpixels (the tissues {name: mask} of frame f) are reliable to
    track: their valid pixels (valid_mask) at least cfg.min_valid_frac of the
    view, and of up to cfg.probe_points points sampled there CoTracker keeps
    at least cfg.min_persistence over +-persist_s, moving rigidly (the inlier
    ratio of their own affine from f to each end of the window at least
    cfg.min_rigidity: tissue the tool pushes fails). One windowed CoTracker run
    for all. Returns ({name: valid pixels} of the reliable ones, one row per
    superpixel)."""
    n = len(frames)
    P = max(1, int(round(cfg.persist_s * fps)))
    lo, hi = max(0, f - P), min(n - 1, f + P)
    valid = valid_mask(frames[f], tool.get(f), fov)
    area = float(fov.sum())
    parts = {k: m & valid for k, m in tissues.items()}
    probes, owner = [], []
    for k, part in parts.items():
        if part.sum() / area >= cfg.min_valid_frac:
            p = _corners(gray[f], part, cfg.probe_points)
            probes.append(p)
            owner += [k] * len(p)
    if owner:
        pts, owner = np.vstack(probes), np.array(owner)
        tracks, vis = track(f, pts, lo, hi)
    rows, reliable = [], {}
    for k, part in parts.items():
        sel = owner == k if len(owner) else np.zeros(0, bool)
        persistence = rigidity = 0.0
        if sel.any():
            persistence = float(vis[lo:hi + 1][:, sel].mean())
            ratios = []
            for e in sorted({lo, hi} - {f}):
                ok = vis[e] & sel
                _, _, info = mtf.fit_affine(pts[ok], tracks[e, ok])
                ratios.append(info["inlier_ratio"] if info["inlier_ratio"] == info["inlier_ratio"]
                              else 0.0)
            rigidity = min(ratios) if ratios else 1.0
        row = {"reference": f, "superpixel": k, "area_px": int(tissues[k].sum()),
               "valid_frac": float(part.sum()) / area, "probe_points": int(sel.sum()),
               "persistence": persistence, "rigidity": rigidity}
        row["reliable"] = bool(row["valid_frac"] >= cfg.min_valid_frac
                               and persistence >= cfg.min_persistence
                               and rigidity >= cfg.min_rigidity)
        row["added_for_spread"] = False
        if row["reliable"]:
            reliable[k] = part
        rows.append(row)
    if cfg.anatomy_min_cover > 0:                   # points spanning the view, not one strip
        cover = sum(float(reliable[k].sum()) for k in reliable) / area
        spare = sorted((r for r in rows if not r["reliable"] and r["valid_frac"] >= cfg.min_valid_frac
                        and r["persistence"] >= cfg.min_persistence),
                       key=lambda r: (-r["rigidity"], -r["persistence"], r["superpixel"]))
        for r in spare:
            if cover >= cfg.anatomy_min_cover:
                break
            reliable[r["superpixel"]] = parts[r["superpixel"]]
            r["added_for_spread"] = True
            cover += r["valid_frac"]
    return reliable, rows


def anatomy_points(gray, parts, budget):
    """Up to `budget` points spread evenly over the union of `parts` ({name:
    valid pixels}): the view is cut into square cells sized so that those
    holding valid pixels number about budget / 2, and points are taken round
    robin over the cells (in row order), strongest Shi-Tomasi corner first, a
    cell without one giving its valid pixel nearest the cell's centre; with
    more cells than budget, an even subset of cells. Returns (points (N, 2),
    the superpixel under each point)."""
    names = list(parts)
    if not names:
        return np.zeros((0, 2), np.float32), []
    label = np.full(parts[names[0]].shape, -1, int)
    for i, k in enumerate(names):
        label[parts[k] & (label < 0)] = i
    union = label >= 0
    if not union.any() or budget <= 0:
        return np.zeros((0, 2), np.float32), []
    cell = max(6, int(round(math.sqrt(2.0 * union.sum() / budget))))
    ys, xs = np.nonzero(union)
    cells = sorted(set(zip((ys // cell).tolist(), (xs // cell).tolist())))
    by_cell = {c: [] for c in cells}
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=4 * budget, qualityLevel=0.005,
                                      minDistance=4, mask=union.astype(np.uint8) * 255,
                                      blockSize=7)
    for x, y in (corners.reshape(-1, 2) if corners is not None else []):
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < union.shape[0] and 0 <= xi < union.shape[1] and union[yi, xi]:
            by_cell.setdefault((yi // cell, xi // cell), []).append((float(x), float(y)))
    for c, lst in by_cell.items():
        if not lst:                                 # no corner: the pixel nearest the centre
            sel = (ys // cell == c[0]) & (xs // cell == c[1])
            cy, cx = (c[0] + 0.5) * cell, (c[1] + 0.5) * cell
            j = np.argmin((ys[sel] - cy) ** 2 + (xs[sel] - cx) ** 2)
            lst.append((float(xs[sel][j]), float(ys[sel][j])))
    order = cells if len(cells) <= budget else \
        [cells[i] for i in np.linspace(0, len(cells) - 1, budget).astype(int)]
    picked, rank = [], 0
    while len(picked) < budget:
        more = [by_cell[c][rank] for c in order if len(by_cell[c]) > rank]
        if not more:
            break
        picked += more[:budget - len(picked)]
        rank += 1
    pts = np.array(picked, np.float32).reshape(-1, 2)
    owner = [names[label[int(round(y)), int(round(x))]] for x, y in pts]
    return pts, owner


def _affine_lsq(src, dst, w):
    """Weighted least-squares 2x3 affine src -> dst."""
    sw = np.sqrt(w)[:, None]
    X = np.column_stack([src, np.ones(len(src))]) * sw
    sol, *_ = np.linalg.lstsq(X, dst * sw, rcond=None)
    return sol.T


def weighted_affine(src, dst, w, tol, rng, iters=300, refine=10):
    """RANSAC affine with weights (v2.4.3): minimal samples of 3 drawn with
    probability by weight, each hypothesis scored MSAC-style (summed weight x
    min((residual / tol)^2, 1): a hypothesis that merely stretches to take in
    more points within tol loses to the exact one), the best refitted by
    weighted least squares on its inliers (residual <= tol) until they no
    longer change. Returns (M or None, inlier mask, weighted inlier share)."""
    n = len(src)
    if n < 6 or not np.isfinite(w).all() or w.sum() <= 0:
        return None, np.zeros(n, bool), 0.0
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    idx = rng.choice(n, size=(iters, 3), p=w / w.sum())
    A = np.concatenate([src[idx], np.ones((iters, 3, 1))], axis=2)          # (iters, 3, 3)
    ok = np.abs(np.linalg.det(A)) > 1e-6
    if not ok.any():
        return None, np.zeros(n, bool), 0.0
    sol = np.linalg.solve(A[ok], dst[idx][ok])                              # (k, 3, 2)
    pred = src[None] @ sol[:, :2, :] + sol[:, 2:3, :]
    res = np.linalg.norm(pred - dst[None], axis=2)
    best = int(np.argmin((np.minimum(res / tol, 1.0) ** 2 * w[None]).sum(axis=1)))
    keep = res[best] <= tol
    for _ in range(refine):
        if keep.sum() < 3:
            return None, keep, 0.0
        M = _affine_lsq(src[keep], dst[keep], w[keep])
        new = np.linalg.norm(src @ M[:, :2].T + M[:, 2] - dst, axis=1) <= tol
        if (new == keep).all():
            break
        keep = new
    else:
        if keep.sum() < 3:
            return None, keep, 0.0
        M = _affine_lsq(src[keep], dst[keep], w[keep])
    return M, keep, float(w[keep].sum() / w.sum())


def fit_weighted(src, dst, w, hold, tol, rng):
    """weighted_affine on the points not held out, its error = the median
    residual of the held-out ones. Returns (M or None, error, inliers,
    weighted inlier share)."""
    M, inl, share = weighted_affine(src[~hold], dst[~hold], w[~hold], tol, rng)
    if M is None or not hold.any():
        return M, NAN, int(inl.sum()), share
    res = np.linalg.norm(src[hold] @ M[:, :2].T + M[:, 2] - dst[hold], axis=1)
    return M, float(np.median(res)), int(inl.sum()), share


def _flow_valid(frame, fov, cfg):
    """Where flow vectors may start or end: cfg.flow_rim_px inside the view's
    rim and cfg.flow_glare_px from glare (both stay put while the tissue
    moves, and pull DIS's patches near them towards zero motion), not dark."""
    pq = pg.pixel_quality_masks(frame, fov, pg.PromptConfig())
    return pg.erode(fov, cfg.flow_rim_px) & ~pg.dilate(pq["specular"], cfg.flow_glare_px) \
        & ~pq["dark"]


def flow_vectors(g0, g1, tool0, tool1, fov, frame0, cfg, dis=None, frame1=None):
    """Dense optical flow t-1 -> t as weighted correspondences (v2.4.3): DIS
    flow forward and backward, sampled every cfg.flow_grid_px on valid tissue
    of frame t-1 (_flow_valid: off the rim and glare, not dark) outside both frames' tool
    dilated by cfg.tool_exclude_px (the instrument and the tissue it moves),
    kept where the forward-backward round trip closes within cfg.flow_fb_px
    and the end point lies on valid tissue of frame t (frame1; the eroded
    view without it), off that tool -- flow into a dark or blank frame finds
    no vectors rather than a still camera. Weights grow with the
    distance from the tool (1 - exp(-d / cfg.weight_scale_px); 1 without
    one), times a texture factor (minimum eigenvalue of the structure tensor
    relative to the median, 0.1-1: DIS interpolates flat areas). Returns
    (src, dst, weights)."""
    h, w = g0.shape
    tools = [m.astype(bool) for m in (tool0, tool1) if m is not None]
    valid0 = _flow_valid(frame0, fov, cfg)
    valid1 = _flow_valid(frame1, fov, cfg) if frame1 is not None else pg.erode(fov, cfg.flow_rim_px)
    dist = None
    if tools:
        any_tool = np.any(tools, axis=0)
        near = pg.dilate(any_tool, cfg.tool_exclude_px)
        valid0, valid1 = valid0 & ~near, valid1 & ~near
        dist = cv2.distanceTransform((~any_tool).astype(np.uint8), cv2.DIST_L2, 5)
    dis = dis or cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fwd, bwd = dis.calc(g0, g1, None), dis.calc(g1, g0, None)
    g = cfg.flow_grid_px
    ys, xs = np.mgrid[g // 2:h:g, g // 2:w:g]
    on = valid0[ys, xs]
    ys, xs = ys[on], xs[on]
    src = np.column_stack([xs, ys]).astype(np.float32)
    if not len(src):                                # nothing valid (a dark or blank frame)
        return src, src.copy(), np.zeros(0)
    dst = src + fwd[ys, xs]
    back = np.column_stack([cv2.remap(bwd[..., c], dst[:, 0].reshape(-1, 1),
                                      dst[:, 1].reshape(-1, 1), cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE).ravel() for c in (0, 1)])
    fb = np.linalg.norm(dst + back - src, axis=1)
    xi, yi = np.rint(dst[:, 0]).astype(int), np.rint(dst[:, 1]).astype(int)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    keep = inside & (fb <= cfg.flow_fb_px)
    keep[inside] &= valid1[yi[inside], xi[inside]]
    src, dst, ys, xs = src[keep], dst[keep], ys[keep], xs[keep]
    wt = np.ones(len(src))
    if dist is not None:
        wt = 1.0 - np.exp(-dist[ys, xs] / cfg.weight_scale_px)
    eig = cv2.cornerMinEigenVal(g0, 5)[ys, xs]
    if len(eig):
        wt = wt * np.clip(eig / (np.median(eig) + 1e-12), 0.1, 1.0)
    return src, dst, wt


class FlowMotion:
    """Camera motion t-1 -> t from optical flow (v2.4.3), computed once per
    pair: pair(t) -> namespace(M, ok, err, vectors, inliers, share, scale)."""

    def __init__(self, frames, gray, tool, fov, cfg):
        self.frames, self.gray, self.tool, self.fov, self.cfg = frames, gray, tool, fov, cfg
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.cache = {}
        self.vec = collections.OrderedDict()           # the latest pairs' vectors
        self.keep = 64

    def vectors(self, t):
        """flow_vectors t-1 -> t (the last `keep` pairs kept)."""
        if t not in self.vec:
            self.vec[t] = flow_vectors(self.gray[t - 1], self.gray[t], self.tool.get(t - 1),
                                       self.tool.get(t), self.fov, self.frames[t - 1], self.cfg,
                                       self.dis, self.frames[t])
            while len(self.vec) > self.keep:
                self.vec.popitem(last=False)
        return self.vec[t]

    def pair(self, t):
        if t not in self.cache:
            cfg = self.cfg
            src, dst, w = self.vectors(t)
            rng = np.random.default_rng(cfg.seed + t)
            M, err, n_in, share = fit_weighted(src, dst, w, mtf.split_holdout(src, rng),
                                               cfg.flow_tol_px, rng)
            self.cache[t] = types.SimpleNamespace(
                t=t, M=M, err=err, vectors=len(src), inliers=n_in, share=share,
                scale=mtf.decompose(M)[2] if M is not None else NAN,
                ok=bool(M is not None and share >= cfg.flow_min_share
                        and n_in >= cfg.flow_min_inliers and err == err
                        and err <= cfg.flow_max_err_px))
        return self.cache[t]

    def rows(self):
        return [{"pair": f"{t - 1}->{t}", "ok": p.ok, "vectors": p.vectors, "inliers": p.inliers,
                 "weighted_inlier_share": p.share, "heldout_err_px": p.err, "scale": p.scale,
                 **({} if p.M is None else dict(zip(("translation_px", "rotation_deg", "scale"),
                                                    mtf.decompose(p.M))))}
                for t, p in sorted(self.cache.items())]


def point_depth(depth_map, pts):
    """Relative depth (0-1) of points on a depth map normalised by view rank."""
    xy = np.rint(np.asarray(pts)).astype(int)
    h, w = depth_map.shape
    xy[:, 0] = np.clip(xy[:, 0], 0, w - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, h - 1)
    d = depth_map[xy[:, 1], xy[:, 0]]
    return np.where(np.isfinite(d), d, np.nanmedian(depth_map))


def depth_weights(rho, rho_work, cfg):
    """Depth-band weights: an affine holds for one depth layer, so points near
    the working depth (the tool's) count most."""
    return np.maximum(0.05, np.exp(-0.5 * ((rho - rho_work) / cfg.depth_sigma) ** 2))


def cycle_checks(refs, records, track, cfg):
    """False matches, independently of the affine: for each reference, every
    cfg.cycle_every-th frame that used it (at least cfg.cycle_min_gap frames
    away), the points visible there are tracked back to the reference frame;
    one not visible there, or landing more than cfg.inlier_px from where it
    started, is a false match. Adds cycle_points, cycle_false and
    cycle_false_share to those frames' records."""
    for ref in refs:
        used = sorted(t for t, rec in records.items() if rec.get("ref_index") == ref.i
                      and rec["status"] == "stabilized" and abs(t - ref.f) >= cfg.cycle_min_gap)
        for t in used[::max(1, cfg.cycle_every)]:
            sel = ref.vis[t]
            if not sel.any():
                continue
            back, bvis = track(t, ref.tracks[t, sel], min(ref.f, t), max(ref.f, t))
            ok = bvis[ref.f] & (np.linalg.norm(back[ref.f] - ref.pts[sel], axis=1) <= cfg.inlier_px)
            records[t].update(cycle_points=int(sel.sum()), cycle_false=int((~ok).sum()),
                              cycle_false_share=float((~ok).mean()))


def tool_moved(f, masks, flow, tool, fov, n_look, cfg):
    """Whether each tissue {name: mask on frame f} is moved by the tool over
    the next n_look frames (v2.4.3.2). Per frame u: optical flow's vectors
    u-1 -> u (FlowMotion.vectors) inside the tissue against the background's
    -- a weighted RANSAC affine of the vectors outside it -- give its own
    motion beyond the camera's (median residual, px); contact = at least
    moved_contact_frac of it within tool_exclude_px of the tool (on u-1 or u),
    a risk, not evidence; the mask moves on with its own affine. Moved = the
    residual above moved_px on moved_persist consecutive frames, and the tool
    in contact at least once: independent motion near the tool. Returns
    {name: {steps, contact_steps, moved_steps, longest_run, residual_median_px,
    moved}}."""
    n = len(flow.gray)
    h, w = fov.shape
    cur = {k: m.copy() for k, m in masks.items()}
    st = {k: {"steps": 0, "contact_steps": 0, "moved_steps": 0, "run": 0, "best": 0, "res": []}
          for k in masks}
    for u in range(f + 1, min(n - 1, f + n_look) + 1):
        src, dst, wt = flow.vectors(u)
        if len(src) < cfg.flow_min_inliers:
            for v in st.values():
                v["run"] = 0
            continue
        xi = np.clip(np.rint(src[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.rint(src[:, 1]).astype(int), 0, h - 1)
        tl = [m for m in (tool.get(u - 1), tool.get(u)) if m is not None]
        near = pg.dilate(np.any(tl, axis=0), cfg.tool_exclude_px) if tl else None
        rng = np.random.default_rng(cfg.seed + 31 * u)
        for k in masks:
            v = st[k]
            inside = cur[k][yi, xi]
            if inside.sum() < cfg.moved_min_vectors or (~inside).sum() < cfg.flow_min_inliers:
                v["run"] = 0
                continue
            M_bg, _, _ = weighted_affine(src[~inside], dst[~inside], wt[~inside], cfg.flow_tol_px, rng)
            if M_bg is None:
                v["run"] = 0
                continue
            res = float(np.median(np.linalg.norm(mtf.apply(M_bg, src[inside]) - dst[inside], axis=1)))
            area = int(cur[k].sum())
            contact = bool(near is not None and area
                           and (cur[k] & near).sum() >= cfg.moved_contact_frac * area)
            moved = res > cfg.moved_px
            v["steps"] += 1
            v["contact_steps"] += contact
            v["moved_steps"] += moved
            v["res"].append(res)
            v["run"] = v["run"] + 1 if moved else 0
            v["best"] = max(v["best"], v["run"])
            M_own, _, _ = weighted_affine(src[inside], dst[inside], wt[inside], cfg.flow_tol_px, rng)
            cur[k] = step4._warp(cur[k], M_own if M_own is not None else M_bg, fov.shape) & fov
    return {k: {"steps": v["steps"], "contact_steps": v["contact_steps"],
                "moved_steps": v["moved_steps"], "longest_run": v["best"],
                "residual_median_px": float(np.median(v["res"])) if v["res"] else NAN,
                "moved": bool(v["best"] >= cfg.moved_persist and v["contact_steps"] > 0)}
            for k, v in st.items()}


def anchor_confidence(ref, frames_, flow, tool, tips, fov, cfg, depth=None):
    """Whether each anchor of `ref` moves with the camera, per frame t in
    frames_ (v2.4.3.3). Its CoTracker points' motion t-1 -> t against the
    local background: a RANSAC similarity of optical flow's vectors
    (FlowMotion.vectors, already off the tool) in a ring cfg.conf_gap_px to
    cfg.conf_ring_px outside the anchor (its mask carried by its points'
    affine), preferably those within cfg.conf_depth_tol relative depth of it
    (depth(t) -> rank depth map 0-1, or None). Per frame: residual (median,
    px), the background's own noise (median inlier residual), tool contact
    (share of its points within tool_exclude_px of the tool: a risk), and
    the cosine between its residual motion and the tool tip's
    camera-compensated motion (support). Persistence: residual and noise as
    medians over +-conf_window frames, correlation as a mean. Excess =
    residual - conf_noise_mult x noise; suspicion = excess / conf_tau_px x
    (1 + conf_beta max(corr, 0)) x (1 + conf_gamma contact); weight =
    1 / (1 + suspicion^2): no excess, full weight, whatever the contact.
    "exclude" = excess >= excl_excess_px with correlation >= excl_corr, or
    excess >= excl_strong_px. Returns {anchor: {t: dict}}."""
    h, w = fov.shape
    dist = {k: cv2.distanceTransform((~ref.masks[k]).astype(np.uint8), cv2.DIST_L2, 5)
            for k in ref.names}
    raw = {k: {} for k in ref.names}
    for t in frames_:
        if t < 1:
            continue
        src, dst, _ = flow.vectors(t)
        if len(src) < cfg.conf_min_ring:
            continue
        M_cam = flow.pair(t).M
        tl = tool.get(t)
        near = pg.dilate(tl, cfg.tool_exclude_px) if tl is not None else None
        dmap = depth(t - 1) if depth is not None else None
        for k in ref.names:
            sel = (ref.owner == k) & ref.vis[t - 1] & ref.vis[t]
            if sel.sum() < 8:
                continue
            A, _ = cv2.estimateAffine2D(ref.pts[sel].astype(np.float32),
                                        ref.tracks[t - 1, sel].astype(np.float32))
            if A is None:
                continue
            q = mtf.apply(mtf.invert(A), src)
            qi = np.clip(np.rint(q).astype(int), [0, 0], [w - 1, h - 1])
            d = dist[k][qi[:, 1], qi[:, 0]] * math.sqrt(abs(np.linalg.det(A[:, :2])))
            ring = (d > cfg.conf_gap_px) & (d <= cfg.conf_ring_px)
            used_depth = False
            if dmap is not None:
                pa = np.clip(np.rint(ref.tracks[t - 1, sel]).astype(int), [0, 0], [w - 1, h - 1])
                da = np.nanmedian(dmap[pa[:, 1], pa[:, 0]])
                si = np.clip(np.rint(src).astype(int), [0, 0], [w - 1, h - 1])
                rd = ring & (np.abs(dmap[si[:, 1], si[:, 0]] - da) <= cfg.conf_depth_tol)
                if rd.sum() >= cfg.conf_min_ring:
                    ring, used_depth = rd, True
            if ring.sum() < cfg.conf_min_ring:
                continue
            S, inl = cv2.estimateAffinePartial2D(src[ring].astype(np.float32),
                                                 dst[ring].astype(np.float32), method=cv2.RANSAC,
                                                 ransacReprojThreshold=2.0)
            if S is None:
                continue
            inl = inl.ravel().astype(bool)
            noise = float(np.median(np.linalg.norm(mtf.apply(S, src[ring][inl]) - dst[ring][inl],
                                                   axis=1))) if inl.any() else NAN
            rv = ref.tracks[t, sel] - mtf.apply(S, ref.tracks[t - 1, sel])
            v = np.median(rv, axis=0)
            contact = 0.0
            if near is not None:
                pt = np.clip(np.rint(ref.tracks[t, sel]).astype(int), [0, 0], [w - 1, h - 1])
                contact = float(near[pt[:, 1], pt[:, 0]].mean())
            corr = 0.0
            a, b = tips.get(t - 1), tips.get(t)
            if a is not None and b is not None:
                vt = np.asarray(b, float) - mtf.apply(M_cam if M_cam is not None else S, [a])[0]
                if np.linalg.norm(v) > 1.0 and np.linalg.norm(vt) > 1.0:
                    corr = float(np.dot(v, vt) / (np.linalg.norm(v) * np.linalg.norm(vt)))
            raw[k][t] = {"res": float(np.median(np.linalg.norm(rv, axis=1))), "noise": noise,
                         "contact": contact, "corr": corr, "depth_used": used_depth,
                         "ring": int(ring.sum())}
    out = {}
    W = cfg.conf_window
    for k, per in raw.items():
        out[k] = {}
        ts = sorted(per)
        for t in ts:
            win = [per[u] for u in range(t - W, t + W + 1) if u in per]
            res = float(np.median([x["res"] for x in win]))
            noise = float(np.nanmedian([x["noise"] for x in win]))
            corr = float(np.mean([x["corr"] for x in win]))
            out[k][t] = {**per[t], "res_p": res, "noise_p": noise, "corr_p": corr,
                         **confidence_weight(res, noise, corr, per[t]["contact"], cfg)}
    return out


def tissue_confidence(f, masks, flow, tool, tips, fov, cfg, depth=None, n_look=15):
    """anchor_confidence for candidate tissues {name: mask on frame f}, before
    any CoTracker tracks exist (v2.4.3.3 anchor choice): over the next n_look
    frames, each tissue's optical-flow vectors (inside its mask, carried by
    its own flow) against the local, preferably depth-comparable background
    ring; persistent residual and noise as medians over the frames,
    correlation mean, contact share; confidence_weight. Returns {name: dict}."""
    n = len(flow.gray)
    h, w = fov.shape
    cur = {k: m.copy() for k, m in masks.items()}
    acc = {k: [] for k in masks}
    for u in range(f + 1, min(n - 1, f + n_look) + 1):
        src, dst, _ = flow.vectors(u)
        if len(src) < cfg.conf_min_ring:
            continue
        si = np.clip(np.rint(src).astype(int), [0, 0], [w - 1, h - 1])
        tl = tool.get(u)
        near = pg.dilate(tl, cfg.tool_exclude_px) if tl is not None else None
        dmap = depth(u - 1) if depth is not None else None
        M_cam = flow.pair(u).M
        for k in masks:
            m = cur[k]
            inside = m[si[:, 1], si[:, 0]]
            if inside.sum() < 8:
                continue
            d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)[si[:, 1], si[:, 0]]
            ring = (d > cfg.conf_gap_px) & (d <= cfg.conf_ring_px)
            if dmap is not None:
                da = np.nanmedian(dmap[si[inside, 1], si[inside, 0]])
                rd = ring & (np.abs(dmap[si[:, 1], si[:, 0]] - da) <= cfg.conf_depth_tol)
                if rd.sum() >= cfg.conf_min_ring:
                    ring = rd
            if ring.sum() < cfg.conf_min_ring:
                continue
            S, inl = cv2.estimateAffinePartial2D(src[ring].astype(np.float32),
                                                 dst[ring].astype(np.float32), method=cv2.RANSAC,
                                                 ransacReprojThreshold=2.0)
            if S is None:
                continue
            inl = inl.ravel().astype(bool)
            noise = float(np.median(np.linalg.norm(mtf.apply(S, src[ring][inl]) - dst[ring][inl],
                                                   axis=1))) if inl.any() else NAN
            rv = dst[inside] - mtf.apply(S, src[inside])
            v = np.median(rv, axis=0)
            corr = 0.0
            a, b = tips.get(u - 1), tips.get(u)
            if a is not None and b is not None:
                vt = np.asarray(b, float) - mtf.apply(M_cam if M_cam is not None else S, [a])[0]
                if np.linalg.norm(v) > 1.0 and np.linalg.norm(vt) > 1.0:
                    corr = float(np.dot(v, vt) / (np.linalg.norm(v) * np.linalg.norm(vt)))
            contact = float((m & near).sum() / max(m.sum(), 1)) if near is not None else 0.0
            acc[k].append((float(np.median(np.linalg.norm(rv, axis=1))), noise, corr, contact))
            M_own, _ = cv2.estimateAffinePartial2D(src[inside].astype(np.float32),
                                                   dst[inside].astype(np.float32),
                                                   method=cv2.RANSAC, ransacReprojThreshold=2.0)
            cur[k] = step4._warp(m, M_own if M_own is not None else S, fov.shape) & fov
    out = {}
    for k, a in acc.items():
        if not a:
            out[k] = {"frames": 0, "weight": 1.0, "res": NAN, "noise": NAN, "corr": 0.0,
                      "contact": 0.0, "excess": 0.0}
            continue
        res, noise = float(np.median([x[0] for x in a])), float(np.nanmedian([x[1] for x in a]))
        corr, contact = float(np.mean([x[2] for x in a])), float(np.mean([x[3] > 0 for x in a]))
        out[k] = {"frames": len(a), "res": res, "noise": noise, "corr": corr, "contact": contact,
                  **confidence_weight(res, noise, corr, contact, cfg)}
    return out


def confidence_weight(res, noise, corr, contact, cfg):
    """anchor_confidence's verdict from a persistent residual, the
    background's noise, tool-motion correlation and contact: excess =
    residual - max(conf_noise_mult x noise, conf_floor_px); suspicion =
    excess / conf_tau_px x (1 + conf_beta max(corr, 0)) x (1 + conf_gamma
    contact); weight = 1 / (1 + suspicion^2); exclude on strong evidence."""
    floor = max(cfg.conf_noise_mult * (noise if noise == noise else 0.0), cfg.conf_floor_px)
    excess = max(0.0, res - floor)
    susp = (excess / cfg.conf_tau_px) * (1 + cfg.conf_beta * max(corr, 0.0)) \
        * (1 + cfg.conf_gamma * contact)
    return {"excess": excess, "suspicion": susp, "weight": 1.0 / (1.0 + susp ** 2),
            "exclude": bool((excess >= cfg.excl_excess_px and corr >= cfg.excl_corr)
                            or excess >= cfg.excl_strong_px)}


def fit_quality(ref, t, M, weights, cfg, rmap, max_err):
    """Spatially distributed quality of a transform M (ref -> t): each
    reliable anchor's (weight >= conf_reliable, enough visible points)
    median held-out residual, their median (err_dist: one good anchor cannot
    carry it), the number of reliable anchors, and the region cells holding
    their inliers."""
    errs, cells_sel = [], np.zeros(len(ref.pts), bool)
    for k in ref.names:
        own = (ref.owner == k) & ref.vis[t]
        if weights.get(k, 1.0) < cfg.conf_reliable or own.sum() < mtf._CFG.min_inliers:
            continue
        ho = own & ref.hold
        if ho.sum() >= 3:
            errs.append(float(np.median(np.linalg.norm(mtf.apply(M, ref.pts[ho]) - ref.tracks[t, ho],
                                                       axis=1))))
        cells_sel |= own
    n_rel = len(errs)
    sub = types.SimpleNamespace(pts=ref.pts, tracks=ref.tracks, vis=ref.vis & cells_sel[None])
    cells = support_cells(sub, M, t, rmap, cfg.inlier_px) if rmap is not None else 0
    err = float(np.median(errs)) if errs else NAN
    return {"err_dist": err, "n_reliable": n_rel, "cells": cells,
            "ok": bool(err == err and err <= max_err)}


def fit_frame_weighted(ref, t, max_err, seed, weights):
    """Frame t fitted to `ref` with anchor weights {anchor: w} (v2.4.3.3,
    "soft"): each anchor's visible points weigh w / its count, so anchors
    count equally, scaled by their confidence; weighted MSAC affine
    (weighted_affine) on the non-held-out points; held-out error over all
    held-out points, weighted. Returns a fit_frame-like namespace."""
    sel = ref.vis[t].copy()
    wpt = np.zeros(len(ref.pts))
    for k in ref.names:
        own = (ref.owner == k) & sel
        if own.sum():
            wpt[own] = max(weights.get(k, 1.0), 1e-3) / own.sum()
    use = sel & ~ref.hold & (wpt > 0)
    M, inl, share = weighted_affine(ref.pts[use], ref.tracks[t, use], wpt[use],
                                    mtf._CFG.ransac_px, np.random.default_rng(seed))
    err = NAN
    ho = sel & ref.hold
    if M is not None and ho.any():
        r = np.linalg.norm(mtf.apply(M, ref.pts[ho]) - ref.tracks[t, ho], axis=1)
        order = np.argsort(r)
        cw = np.cumsum(wpt[ho][order])
        err = float(r[order][np.searchsorted(cw, cw[-1] / 2)])
    used = [k for k in ref.names if ((ref.owner == k) & use).sum() >= mtf._CFG.min_inliers
            and weights.get(k, 1.0) >= 0.5]
    own = {k: (M if M is not None else None) for k in ref.names}
    return types.SimpleNamespace(M=M, err=err, ok=bool(M is not None and err == err and err <= max_err),
                                 own=own, used=used, rejected=[], visible={
                                     k: int(((ref.owner == k) & sel).sum()) for k in ref.names},
                                 inliers={k: int(((ref.owner == k) & use).sum()) for k in ref.names})


def support_cells(ref, M, t, rmap, inlier_px):
    """Spatial support of a fit: the nine-region cells (region map rmap)
    holding its inliers on frame t (visible points within inlier_px of where
    M puts them)."""
    inl = ref.vis[t] & (np.linalg.norm(mtf.apply(M, ref.pts) - ref.tracks[t], axis=1) <= inlier_px)
    xy = np.rint(ref.tracks[t, inl]).astype(int)
    h, w = rmap.shape
    ok = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    cells = rmap[xy[ok, 1], xy[ok, 0]]
    return int(len(np.unique(cells[cells > 0])))


def selection_key(cfg, total, support, cont, seg, i, kind=0, single=False):
    """How competing transforms for a frame rank (lowest first). "oldest"
    (v2.4): the oldest segment, then error (cfg.prefer_px). "quality"
    (v2.4.3.2): error in bins of cfg.select_bin_px, then spatial support (more
    region cells first), then continuity (0: the current reference, 1: its
    segment, 2: another), then the kind (flow chain, direct fit, recovery)."""
    if cfg.select == "quality":                 # v2.4.3.3: multi-anchor evidence first
        return (int(bool(single)), round(total / cfg.select_bin_px), -support, cont, kind, i)
    return (seg, round(total / cfg.prefer_px), i)


def _multi(ft):
    """A fit resting on at least two reliable anchors (n_reliable, else the
    anchors fit_frame used)."""
    return getattr(ft, "n_reliable", len(getattr(ft, "used", None) or [])) >= 2


def validate_link(A, B, fit, cfg, R, fps, rmap, probe, geom, tips):
    """Whether reference B can be linked to reference A (v2.4.3.2). Every
    frame u where both direct fits are accepted gives T_A->B = M_B,u^-1 .
    M_A,u; those at least link_gap_s apart (lowest error first) are the
    independent ones; their medoid (probe points) is the consensus. Passes
    with at least link_min_frames independent frames, the consensus' held-out
    error (both fits) within link_frac x the limit, the independent estimates
    within link_agree_frac x R of it (median), each fit's inliers in at least
    link_min_cells region cells, and at most link_max_flip of the tool tips
    near B (step 1's, on frames within link_s of B that B fits) changing
    nine-region sector in A's base view across the estimates. The tips the
    consensus puts outside that view are counted, not held against it.
    Returns a dict (ok, fails, T = T_A->B, frame, errors, counts)."""
    need = 2 * mtf._CFG.min_inliers
    max_err = cfg.max_drift_frac * R
    est = []
    for u in np.nonzero((A.vis.sum(1) >= need) & (B.vis.sum(1) >= need))[0]:
        fa, fb = fit(A, int(u)), fit(B, int(u))
        if fa.ok and fb.ok and (not cfg.link_multi_only or (_multi(fa) and _multi(fb))):
            est.append((math.hypot(fa.err, fb.err), int(u), mtf.compose(mtf.invert(fb.M), fa.M),
                        fa, fb))
    est.sort(key=lambda e: e[0])
    gap = max(1, int(round(cfg.link_gap_s * fps)))
    indep = []
    for e in est:
        if all(abs(e[1] - v[1]) >= gap for v in indep):
            indep.append(e)
    out = {"a": A.i, "reference_a": A.f, "segment_a": A.seg, "b": B.i, "reference_b": B.f,
           "shared_frames": len(est), "independent_frames": len(indep), "frame": None,
           "err_px": NAN, "agree_px": NAN, "cells_a": 0, "cells_b": 0, "tips": 0,
           "tip_sector_flips": NAN, "tips_outside_view": NAN, "T": None}
    fails = []
    if len(indep) < cfg.link_min_frames:
        fails.append(f"{len(indep)} independent shared frames (< {cfg.link_min_frames})")
    if not indep:
        return {**out, "ok": False, "fails": "; ".join(fails)}
    P = np.stack([mtf.apply(e[2], probe) for e in indep])
    D = np.linalg.norm(P[:, None] - P[None], axis=3).mean(axis=2)
    j = int(np.argmin(D.sum(axis=1)))
    err, u, T, fa, fb = indep[j]
    agree = float(np.median(np.delete(D[j], j))) if len(indep) > 1 else NAN
    ca, cb = support_cells(A, fa.M, u, rmap, cfg.inlier_px), support_cells(B, fb.M, u, rmap, cfg.inlier_px)
    out.update(frame=u, err_px=err, agree_px=agree, cells_a=ca, cells_b=cb, T=T)
    if err > cfg.link_frac * max_err:
        fails.append(f"held-out error {err:.1f} px (> {cfg.link_frac * max_err:.1f})")
    if len(indep) > 1 and agree > cfg.link_agree_frac * R:
        fails.append(f"estimates {agree:.1f} px apart (> {cfg.link_agree_frac * R:.1f})")
    if min(ca, cb) < cfg.link_min_cells:
        fails.append(f"inliers in {min(ca, cb)} region cells (< {cfg.link_min_cells})")
    link_n = max(1, int(round(cfg.link_s * fps)))
    pts = []
    for v in range(max(0, B.f - link_n), min(len(B.vis) - 1, B.f + link_n) + 1):
        tp = tips.get(v)
        fv = fit(B, v) if tp is not None else None
        if fv is not None and fv.ok:
            pts.append(mtf.apply(mtf.invert(fv.M), [tp])[0])        # in B's view
    if pts:
        pts = np.array(pts)

        def regions(E):                                     # B -> A -> A's base view
            q = mtf.apply(mtf.compose(mtf.invert(A.base_T), mtf.invert(E)), pts)
            return np.array([mtf.region_of_point(x, y, geom) for x, y in q])
        r0 = regions(T)
        changed = np.zeros(len(pts), bool)
        for e in indep:
            changed |= regions(e[2]) != r0
        flips = float(changed.mean())
        out.update(tips=len(pts), tip_sector_flips=flips, tips_outside_view=float((r0 == 0).mean()))
        if flips > cfg.link_max_flip:
            fails.append(f"{flips:.0%} of nearby tool tips change sector (> {cfg.link_max_flip:.0%})")
    return {**out, "ok": not fails, "fails": "; ".join(fails)}


def choose_bases(refs, samples, geom):
    """Per segment, the base view that holds the most trusted tool-tip time
    inside its nine-region grid (v2.4.3.2): each member reference is tried,
    the segment's tips (in its current base view) mapped into its view with
    its link (base_T). Returns ({segment: reference index}, the segment
    whose best base holds the most, rows of every candidate)."""
    segs = {}
    for r in refs:
        if r.seg is not None:
            segs.setdefault(r.seg, []).append(r)
    choice, rows_, best_in = {}, [], {}
    for sg, members in sorted(segs.items()):
        tips = [s for s in samples if s["valid"] and s["used"] and s["segment"] == sg]
        xy = np.array([(s["tip_ref_x"], s["tip_ref_y"]) for s in tips], float).reshape(-1, 2)
        dt = np.array([s["dt"] for s in tips], float)
        inside = {}
        for r in members:
            q = mtf.apply(r.base_T, xy) if len(xy) else xy
            reg = np.array([mtf.region_of_point(x, y, geom) for x, y in q])
            inside[r.i] = float(dt[reg > 0].sum()) if len(reg) else 0.0
            rows_.append({"segment": sg, "candidate_base": r.f, "index": r.i,
                          "current_base": r.base, "tip_s": float(dt.sum()),
                          "inside_s": inside[r.i], "outside_s": float(dt.sum()) - inside[r.i]})
        best = max(members, key=lambda r: (round(inside[r.i], 6), r.f == r.base, -r.i))
        choice[sg], best_in[sg] = best.i, inside[best.i]
    for row in rows_:
        row["chosen"] = choice[row["segment"]] == row["index"]
    main = max(best_in, key=best_in.get) if best_in else -1
    return choice, main, rows_


def rebase(rows, records, refs, choice):
    """Re-express every segment in the base view choose_bases picked:
    T_new->t = T_base->t . T_base->new^-1, and every member's link likewise."""
    for sg, i in choice.items():
        nb = refs[i]
        if nb.f == nb.base and np.allclose(nb.base_T, mtf.IDENTITY):
            continue
        inv = mtf.invert(nb.base_T)
        for t, row in rows.items():
            if row["T"] is not None and row["segment"] == sg:
                row["T"] = mtf.compose(row["T"], inv)
                row["ref"] = nb.f
                records[t]["base"] = nb.f
        for q in refs:
            if q.seg == sg and q is not nb:
                q.base_T = mtf.compose(q.base_T, inv)
                q.base_err = math.hypot(q.base_err, nb.base_err)
                q.base = nb.f
        nb.base_T, nb.base_err, nb.base = mtf.IDENTITY.copy(), 0.0, nb.f


def coverage(samples, records, main, R, cfg):
    """Trusted tool-tip time, kept apart (v2.4.3.2): with an accepted
    transform; connected to the main segment; inside the main base view's
    nine-region grid; in the main segment but outside that view (out-of-FOV
    observations, a warning about the reference or its registration);
    accepted but uncertain (check error above drift_max_frac x R); without a
    transform. Out-of-FOV time per reference of the main segment too."""
    valid = [s for s in samples if s["valid"]]
    used = [s for s in valid if s["used"]]
    mseg = [s for s in used if s["segment"] == main]
    lim = cfg.drift_max_frac * R
    unc = [s for s in used if records.get(s["frame"], {}).get("check_err_px", NAN) > lim
           or records.get(s["frame"], {}).get("reduced_confidence")]
    sec = lambda xs: float(sum(s["dt"] for s in xs))
    per_ref = {}
    for s in mseg:
        rf = records.get(s["frame"], {}).get("reference")
        a = per_ref.setdefault(rf, [0.0, 0.0])
        a[0] += s["dt"]
        a[1] += s["dt"] if s["region_stab"] == 0 else 0.0
    return {"trusted_tip_s": sec(valid), "tip_s_accepted_transform": sec(used),
            "tip_s_main_segment": sec(mseg),
            "tip_s_main_inside_grid": sec([s for s in mseg if s["region_stab"] > 0]),
            "tip_s_main_outside_view": sec([s for s in mseg if s["region_stab"] == 0]),
            "tip_s_uncertain_transform": sec(unc), "tip_s_no_transform": sec(valid) - sec(used),
            "outside_by_reference": {str(k): {"tip_s": v[0], "outside_s": v[1]}
                                     for k, v in per_ref.items()}}


def track_clip(frames, gray, tool, fov, R, fps, spans, segment, track, acfg, cfg, extras=None):
    """T_{base->t} for every frame (module docstring). segment(t) ->
    ({name: tissue mask}, seg or None); track(f, pts) -> (tracks, visibility)
    over the whole clip. With cfg.motion == "flow" (v2.4.3), `extras` gives
    flow (FlowMotion), depth(f) -> relative depth map 0-1 or None,
    sam2(cond, last) -> SAM2 masks and object scores (step4.sam2_reacquire) or
    None, and tips. With cfg.motion == "bridge" (v2.4.3.1) it gives flow and
    sam2: the clip is tracked as with "cotracker", then its short gaps are
    bridged (bridge_gaps), and the bridge's hold-out rows are left on
    extras.bridge_holdout. Returns (rows {t: row}, records {t: dict},
    references, anchor choice events)."""
    extras = extras or types.SimpleNamespace(flow=None, depth=None, sam2=None, tips={})
    n = len(frames)
    inside = np.zeros(n, bool)
    for a, b in spans:
        inside[a:b + 1] = True
    look_n = max(1, int(round(acfg.lookahead_s * fps)))
    lost_n = max(1, int(round(cfg.lost_s * fps)))
    link_n = max(1, int(round(cfg.link_s * fps)))
    max_err = cfg.max_drift_frac * R
    min_area = acfg.min_area_frac * fov.sum()
    rng = np.random.default_rng(cfg.seed)
    rows = {t: step4._row(None, None, -1, "no reference" if inside[t] else "no tool")
            for t in range(n)}
    records = {t: {"frame": t, "status": rows[t]["status"]} for t in range(n)}
    refs, events, quality, fits = [], [], {}, {}
    state = types.SimpleNamespace(segments=0, current=None)
    flow_mode = cfg.motion == "flow" and extras.flow is not None
    move_n = max(1, int(round(cfg.move_window_s * fps)))
    cond_n = max(1, int(round(0.33 * fps)))
    sam2_n = max(1, int(round(cfg.sam2_window_s * fps)))
    drift_max = cfg.drift_max_frac * R
    zoom = {}
    mv = types.SimpleNamespace(on=False, quiet=0, episode=None)

    ys_, xs_ = np.nonzero(fov)
    probe = np.array([[xs_.mean(), ys_.mean()]] +
                     [[xs_.mean() + 0.6 * R * math.cos(a), ys_.mean() + 0.6 * R * math.sin(a)]
                      for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)])
    geom = getattr(extras, "geom", None) or pg.FovGeometry(float(xs_.mean()), float(ys_.mean()),
                                                           float(R))
    rmap = (pg.region_map(fov, geom)
            if cfg.select == "quality" or cfg.link_check or cfg.moving_anchors != "none"
            or cfg.handover or cfg.link_pooled else None)

    def correspondences(ref, ft, t):
        """Frame t against reference ref under its accepted transform: visible
        points, those within cfg.inlier_px of where it puts them (valid
        correspondences), the rest's share, and how far the camera has moved
        since the reference (mean displacement of the view's centre and 8
        points at 0.6 R)."""
        sel = ref.vis[t]
        res = np.linalg.norm(mtf.apply(ft.M, ref.pts[sel]) - ref.tracks[t, sel], axis=1)
        good = int((res <= cfg.inlier_px).sum())
        return {"visible_points": int(sel.sum()), "valid_correspondences": good,
                "outlier_share": 1.0 - good / sel.sum() if sel.any() else NAN,
                "camera_motion_px": float(np.linalg.norm(mtf.apply(ft.M, probe) - probe,
                                                         axis=1).mean()),
                "groups_used": len(ft.used)}

    conf_cache = {}
    moving = cfg.moving_anchors != "none" and extras.flow is not None

    def conf_of(ref):
        """anchor_confidence of ref over the whole clip (v2.4.3.3), once."""
        if ref.i not in conf_cache:
            conf_cache[ref.i] = anchor_confidence(ref, range(1, n), extras.flow, tool,
                                                  extras.tips or {}, fov, cfg,
                                                  getattr(extras, "depth_rank", None))
        return conf_cache[ref.i]

    def weights_of(ref, t):
        """Anchor weights on frame t: confidence ("soft"), 0/1 ("exclude"), else 1."""
        if not moving:
            return {k: 1.0 for k in ref.names}
        c = conf_of(ref)
        if cfg.moving_anchors == "soft":
            return {k: c[k].get(t, {}).get("weight", 1.0) for k in ref.names}
        return {k: 0.0 if c[k].get(t, {}).get("exclude") else 1.0 for k in ref.names}

    def link_weights_of(ref, t):
        """Anchor weights for pooled links: confidence weights with --link-soft-weights."""
        if cfg.link_soft_weights and extras.flow is not None:
            c = conf_of(ref)
            return {k: c[k].get(t, {}).get("weight", 1.0) for k in ref.names}
        return weights_of(ref, t)

    def fit(ref, t):
        if (ref.i, t) not in fits:
            seed = cfg.seed + 7919 * t + ref.i
            if not moving:
                fits[(ref.i, t)] = fit_frame(ref, t, max_err, seed)
                return fits[(ref.i, t)]
            w, reduced = weights_of(ref, t), False
            if cfg.moving_anchors == "soft":
                ft = fit_frame_weighted(ref, t, max_err, seed, w)
            else:                                   # "exclude": only on strong evidence,
                rr, gone = ref, [k for k, v in w.items() if v == 0.0]   # never every anchor
                keep = [k for k in ref.names if k not in gone
                        and ((ref.owner == k) & ref.vis[t]).sum() >= mtf._CFG.min_inliers]
                if gone and keep:
                    rr = types.SimpleNamespace(**vars(ref))
                    rr.vis = ref.vis.copy()
                    for k in gone:
                        rr.vis[t, ref.owner == k] = False
                elif gone:
                    w, reduced = {k: 1.0 for k in ref.names}, True
                ft = fit_frame(rr, t, max_err, seed)
            q = (fit_quality(ref, t, ft.M, w, cfg, rmap, max_err) if ft.M is not None
                 else {"err_dist": NAN, "n_reliable": 0, "cells": 0, "ok": False})
            ft = types.SimpleNamespace(**vars(ft))
            ft.err_dist, ft.n_reliable, ft.cells = q["err_dist"], q["n_reliable"], q["cells"]
            ft.reduced, ft.weights = reduced or q["n_reliable"] < 2, w
            ft.ok = bool(ft.ok and q["ok"])
            fits[(ref.i, t)] = ft
        return fits[(ref.i, t)]

    def ferr(ft):
        """The error a fit is ranked by: distributed over reliable anchors (v2.4.3.3)."""
        return getattr(ft, "err_dist", ft.err)

    def new_reference(f, keep, reason):
        """Anchors at frame f -- `keep` topped up to acfg.n_anchors from a
        segmentation -- their query points, and CoTracker's tracks of them."""
        tissues, seg = segment(f)
        sampling, sp_rows, pts = "anchors", [], None
        if cfg.sampling == "anatomy":               # every reliable superpixel, evenly
            parts, sp_rows = reliable_superpixels(f, tissues, frames, gray, tool, fov, track, cfg,
                                                  fps)
            pts, owner = anatomy_points(gray[f], parts, cfg.anatomy_points)
            if len(pts):
                sampling = "anatomy"
                anchors = {k: tissues[k] for k in parts}
                ev = {"frame": f, "reason": reason, "scores": {}, "chosen": list(anchors),
                      "kept_masks": {}, "tissues": tissues, "seg": seg, "used": True}
            else:
                reason += ", no reliable superpixel: anchors instead"
        moved = {}
        if sampling == "anchors" and cfg.tool_moved_check and extras.flow is not None:
            moved = tool_moved(f, {**keep, **tissues}, extras.flow, tool, fov, look_n, cfg)
            gone = sorted(k for k, v in moved.items() if v["moved"])
            if gone:                                # tissue the tool moves: not an anchor
                keep = {k: m for k, m in keep.items() if k not in gone}
                tissues = {k: m for k, m in tissues.items() if k not in gone}
                reason += ", left out as moved by the tool: " + " ".join(gone)
        confidence = {}
        if sampling == "anchors" and moving and cfg.anchor_conf_select:   # stable tissue; tissue
            confidence = tissue_confidence(f, {**keep, **tissues}, extras.flow, tool,   # moving
                                           extras.tips or {}, fov, cfg,                   # on its own
                                           getattr(extras, "depth_rank", None), look_n)   # not kept
            weak = sorted(k for k, v in confidence.items() if v["weight"] < cfg.conf_reliable)
            if weak:
                keep = {k: m for k, m in keep.items() if k not in weak}
                tissues = {k: m for k, m in tissues.items() if k not in weak}
                reason += ", left out as moving on their own: " + " ".join(weak)
        if sampling == "anchors":
            tissues = {k: m for k, m in tissues.items()
                       if all(mtf.ats_iou(m, km) <= acfg.max_overlap for km in keep.values())}
            scores = step4.anchor_scores(gray, frames, f, min(f + look_n, n - 1), tissues, tool,
                                         fov, acfg)
            for k, v in confidence.items():         # soft preference for stable tissue
                if k in scores:
                    scores[k]["quality"] *= v["weight"]
            kept = {k: {"quality": quality.get(k, 0.5), "centroid": step4._centroid(m)}
                    for k, m in keep.items()}
            new = [k for k in step4.choose_anchors(scores, R, acfg, kept) if k not in kept]
            quality.update({k: scores[k]["quality"] for k in new})
            anchors = {**keep, **{k: tissues[k] for k in new}}
            ev = {"frame": f, "reason": reason, "scores": scores, "chosen": new,
                  "kept_masks": dict(keep), "tissues": tissues, "seg": seg, "used": True,
                  "moved": moved, "confidence": confidence}
            pts, owner = [], []
            for k, m in anchors.items():
                p = query_points(gray[f], m, tool.get(f), fov, cfg)
                pts.append(p)
                owner += [k] * len(p)
            pts = np.vstack(pts) if owner else np.zeros((0, 2), np.float32)
        events.append(ev)
        if not owner:
            ev["used"] = False
            return None
        tracks, vis = track(f, pts)
        ref = types.SimpleNamespace(
            i=len(refs), f=f, names=list(anchors), masks=anchors, pts=pts, owner=np.array(owner),
            hold=mtf.split_holdout(pts, rng), tracks=tracks, vis=vis, seg=None, base=f,
            base_T=mtf.IDENTITY.copy(), base_err=0.0, link=None, event=ev, mode=cfg.ref_select,
            trigger=f, candidates=[], quality=None, sampling=sampling, superpixels=sp_rows,
            rho=None, rho_work=NAN)
        if cfg.motion == "flow" and extras.depth is not None:
            dmap = extras.depth(f)                  # depth of its points, and the working depth
            if dmap is not None:
                ref.rho = point_depth(dmap, pts)
                tips = extras.tips or {}
                near = sorted((abs(u - f), u) for u in tips if abs(u - f) <= int(fps))
                ref.rho_work = (float(point_depth(dmap, [tips[near[0][1]]])[0]) if near
                                else float(np.median(ref.rho)))
        refs.append(ref)
        return ref

    def link(ref):
        """ref's place: linked to the base view through a recent frame that
        both fit, else a segment of its own. With cfg.link_check
        (v2.4.3.2), validated against every earlier reference
        (validate_link): the best that passes (error, then the current
        segment), else a segment of its own."""
        if cfg.link_pooled:
            return link_pooled(ref)
        if cfg.link_check:
            tried = [validate_link(A, ref, fit, cfg, R, fps, rmap, probe, geom, extras.tips or {})
                     for A in refs if A is not ref and A.seg is not None]
            ref.link_checks = tried
            good = [c for c in tried if c["ok"]]
            cur = state.current
            if good:
                c = min(good, key=lambda c: (round(c["err_px"] / cfg.select_bin_px),
                                             0 if cur is not None and c["segment_a"] == cur.seg
                                             else 1, c["a"]))
                A = refs[c["a"]]
                ref.base, ref.seg, ref.link = A.base, A.seg, c["frame"]
                ref.base_T = mtf.compose(c["T"], A.base_T)
                ref.base_err = math.hypot(A.base_err, c["err_px"])
                ref.event["reason"] += (f", linked to reference {A.f} over "
                                        f"{c['independent_frames']} independent frames "
                                        f"({c['err_px']:.1f} px, estimates within "
                                        f"{c['agree_px']:.1f} px)")
                return
            ref.seg, ref.base = state.segments, ref.f
            state.segments += 1
            near = min(tried, key=lambda c: (-c["independent_frames"], -c["shared_frames"],
                                             c["fails"].count(";")), default=None)
            ref.event["reason"] += ", own segment" + (
                f" (no validated link; nearest: reference {near['reference_a']}: {near['fails']})"
                if near else "")
            return
        cands = [u for u in range(ref.f - 1, max(-1, ref.f - link_n - 1), -1)
                 if rows[u]["T"] is not None][:cfg.link_tries]
        for u in cands:
            fu = fit(ref, u)
            if not fu.ok:
                continue
            err = math.hypot(rows[u]["acc_err"], fu.err)
            if err > cfg.link_frac * max_err:
                continue
            ref.base, ref.seg, ref.base_err, ref.link = rows[u]["ref"], rows[u]["segment"], err, u
            ref.base_T = mtf.compose(mtf.invert(fu.M), rows[u]["T"])
            ref.event["reason"] += f", linked at frame {u} ({err:.1f} px)"
            return
        ref.seg, ref.base = state.segments, ref.f
        state.segments += 1
        ref.event["reason"] += ", own segment"

    pooled_fits, pooled_ctx = {}, {}

    def link_pooled(ref):
        """ref linked by pooled similarity over the frames it shares with an
        earlier reference (link_ablation.evaluate_pair, variant P-sim): the
        current reference first, then the rest; the best that passes the
        floor-relative test (stable independent estimates, tool tips keeping
        their sector, held-out error within 4 px of the frame fits' noise),
        else a segment of its own."""
        la = importlib.import_module("link_ablation")
        if not pooled_ctx:
            pooled_ctx["ctx"] = types.SimpleNamespace(
                run="", n=n, fps=fps, R=R, geom=geom, fov=fov, frames=frames, rmap=rmap,
                probe=probe, tcfg=cfg, max_err=max_err,
                tips={t: (float(p[0]), float(p[1]), 1.0 / fps)
                      for t, p in (extras.tips or {}).items()})

        class Fits(dict):                           # per-frame similarity fits, on demand
            def __contains__(self, key):
                model, i, u = key
                r = refs[i]
                if r.vis[u].sum() < 2 * mtf._CFG.min_inliers:
                    return False
                if key not in pooled_fits:
                    pooled_fits[key] = la.frame_fit(r, u, link_weights_of(r, u), model, max_err,
                                                    cfg.seed + 7919 * u + r.i)
                return True

            def __getitem__(self, key):
                self.__contains__(key)
                return pooled_fits[key]
        var = next(v for v in la.VARIANTS if v[0] == "P-sim")
        lc = la.LinkConfig()
        lc.floor_allow_frac, lc.agree = cfg.link_allow_frac, cfg.link_agree
        cur = state.current
        order = sorted((A for A in refs if A is not ref and A.seg is not None),
                       key=lambda A: (A is not cur, -A.i))
        tried, best = [], None
        for A in order:
            row, ex = la.evaluate_pair(A, ref, var, Fits(), link_weights_of, pooled_ctx["ctx"], lc)
            tried.append({"a": A.i, "reference_a": A.f, "b": ref.i, "reference_b": ref.f,
                          **{k: v for k, v in row.items() if k not in ("run",)}})
            if row.get("passes_floor_relative") and (best is None
                                                     or row["heldout_err_px"] < best[1]["heldout_err_px"]):
                best = (A, row, ex)
        ref.link_checks = tried
        if best is not None:
            A, row, ex = best
            ref.base, ref.seg, ref.link = A.base, A.seg, None
            ref.base_T = mtf.compose(ex["T0"], A.base_T)
            ref.base_err = math.hypot(A.base_err, row["noise_floor_px"])
            ref.event["reason"] += (f", linked to reference {A.f} by pooled similarity over "
                                    f"{row['shared_frames']} frames (held-out {row['heldout_err_px']:.1f} "
                                    f"px, floor {row['noise_floor_px']:.1f}, estimates within "
                                    f"{row['probe_var_median_px']:.1f} px)")
            return
        ref.seg, ref.base = state.segments, ref.f
        state.segments += 1
        ref.event["reason"] += ", own segment (no pooled link passed)"

    def drop_duplicate(ref):
        """A new reference on a frame another reference already holds is
        dropped (True), its cached fits cleared: its index will be reused."""
        if not any(r.f == ref.f for r in refs if r is not ref):
            return False
        refs.remove(ref)
        ref.event["used"] = False
        for cache in (fits, pooled_fits):
            for key in [k for k in cache if ref.i in (k[0], k[1] if len(k) > 2 else None)]:
                del cache[key]
        conf_cache.pop(ref.i, None)
        return True

    def assign(t, now=True):
        """Frame t's transform: the accepted fit in the oldest segment, lowest
        error first (an older reference within cfg.prefer_px)."""
        best, cur = None, state.current
        for ref in refs:
            ft = fit(ref, t)
            if not ft.ok:
                continue
            total = math.hypot(ref.base_err, ferr(ft))
            if total > max_err:
                continue
            sup = (getattr(ft, "cells", None) if moving else None)
            if sup is None:
                sup = support_cells(ref, ft.M, t, rmap, cfg.inlier_px) if rmap is not None else 0
            cont = 0 if ref is cur else (1 if cur is not None and ref.seg == cur.seg else 2)
            key = selection_key(cfg, total, sup, cont, ref.seg, ref.i, 1,
                                getattr(ft, "reduced", False))
            if best is None or key < best[0]:
                best = (key, ref, ft, total)
        n_ok = sum(1 for ref in refs if fit(ref, t).ok)
        if best is None:
            rows[t] = step4._row(None, None, -1, "unstabilized" if inside[t] else "no tool")
            records[t] = {"frame": t, "status": rows[t]["status"], "references_fitting": n_ok}
            return False
        _, ref, ft, total = best
        direct_row(t, ref, ft, total, n_ok)
        if now:
            state.current = ref
        return True

    def direct_row(t, ref, ft, total, n_ok, extra=None):
        """Frame t's row and record from ref's direct CoTracker fit."""
        T = mtf.compose(ft.M, ref.base_T)
        source = "cotracker" if ref.f == ref.base else f"cotracker via reference {ref.f}"
        rows[t] = step4._row(T, ref.base, ref.seg, "stabilized" if inside[t] else "tracked, no tool",
                             total, True, source, outlines(ref, ft, fov))
        tr, rot, sc = mtf.decompose(T)
        records[t] = {"frame": t, "status": rows[t]["status"], "reference": ref.f,
                      "base": ref.base, "segment": ref.seg, "heldout_err_px": ft.err,
                      "link_err_px": ref.base_err, "total_err_px": total,
                      "earlier_reference": ref is not refs[-1], "references_fitting": n_ok,
                      "source": source, "check_err_px": plain_check(ref, ft.M, t),
                      "points": int(len(ref.pts)), "visible_share": float(ref.vis[t].mean()),
                      "ref_index": ref.i, "sampling": ref.sampling, **correspondences(ref, ft, t),
                      "anchors_used": " ".join(ft.used), "anchors_rejected": " ".join(ft.rejected),
                      "visible": " ".join(f"{k}:{v}" for k, v in ft.visible.items()),
                      "inliers": " ".join(f"{k}:{v}" for k, v in ft.inliers.items()),
                      "translation_px": tr, "rotation_deg": rot, "scale": sc, **(extra or {})}
        if rmap is not None:
            records[t]["support_cells"] = support_cells(ref, ft.M, t, rmap, cfg.inlier_px)
        if moving:
            records[t].update(err_dist_px=ft.err_dist, reliable_anchors=ft.n_reliable,
                              reduced_confidence=ft.reduced,
                              anchor_weights=" ".join(f"{k}:{v:.2f}" for k, v in ft.weights.items()))

    def plain_check(ref, M, t):
        """The check error every version records: the median residual of
        ref's visible held-out points under M (fit_frame's held-out error)."""
        sel = ref.vis[t] & ref.hold
        if M is None or not sel.any():
            return NAN
        return float(np.median(np.linalg.norm(mtf.apply(M, ref.pts[sel]) - ref.tracks[t, sel], axis=1)))

    def ref_to_t(ref, T):
        """T_base->t as T_ref->t for reference ref (same segment)."""
        return mtf.compose(T, mtf.invert(ref.base_T))

    def drift(ref, ft, T_ref_t, t):
        """How far a chained transform is from CoTracker: the median residual
        of ref's visible held-out points that are inliers of its direct fit."""
        sel = ref.vis[t] & ref.hold
        if ft.M is not None:
            sel &= np.linalg.norm(mtf.apply(ft.M, ref.pts) - ref.tracks[t], axis=1) <= cfg.inlier_px
        if sel.sum() < 5:
            return NAN
        return float(np.median(np.linalg.norm(mtf.apply(T_ref_t, ref.pts[sel])
                                              - ref.tracks[t, sel], axis=1)))

    def sam2_episode(a, end, ref=None):
        """SAM2 memory of the anchors of `ref` (the current reference) from
        before frame a (warped by the transforms onto frames a-1, a-1-step,
        a-1-2 step), propagated to min(end, a + sam2_window_s)."""
        ref = ref or state.current
        if extras.sam2 is None or ref is None:
            return None
        cond = {}
        for u in range(a - 1, max(-1, a - 1 - cond_n * 3), -cond_n):
            if rows[u]["T"] is not None and rows[u]["segment"] == ref.seg:
                Tr = ref_to_t(ref, rows[u]["T"])
                cond[u] = {k: step4._warp(m, Tr, fov.shape) & fov for k, m in ref.masks.items()}
        cond = {u: {k: m for k, m in c.items() if m.any()} for u, c in cond.items()}
        cond = {u: c for u, c in cond.items() if c}
        if not cond:
            return None
        last = min(end, a + sam2_n)
        masks, logits = extras.sam2(cond, last)
        return types.SimpleNamespace(a=a, last=last, masks=masks, logits=logits, ref=ref)

    def reconnect_fit(ref, t, ep):
        """Recovery (v2.4.3): ref's CoTracker correspondences on frame t, only
        those inside their anchor's SAM2 mask (if SAM2 followed it there),
        weighted by depth band, fitted by weighted RANSAC (held-out blocks)."""
        sel = ref.vis[t].copy()
        visible = int(sel.sum())
        if ep is not None and ep.a <= t <= ep.last:
            xy = np.rint(ref.tracks[t]).astype(int)
            h, w = fov.shape
            inb = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
            for k in ref.names:
                own = ref.owner == k
                m = ep.masks.get(k, {}).get(t)
                if m is None or not ep.logits.get(k, {}).get(t, NAN) > 0:
                    if k in ep.masks:               # SAM2 lost that anchor: its points go
                        sel &= ~own
                    continue
                m = pg.dilate(m, cfg.sam2_margin_px)
                inside = np.zeros(len(sel), bool)
                inside[inb] = m[xy[inb, 1], xy[inb, 0]]
                sel &= ~own | inside
        w = (depth_weights(ref.rho, ref.rho_work, cfg) if ref.rho is not None
             else np.ones(len(ref.pts)))
        M, err, n_in, share = fit_weighted(ref.pts[sel], ref.tracks[t, sel], w[sel],
                                           ref.hold[sel], mtf._CFG.ransac_px,
                                           np.random.default_rng(cfg.seed + 104729 * t + ref.i))
        return types.SimpleNamespace(M=M, err=err, inliers=n_in, share=share,
                                     ok=bool(M is not None and err == err and err <= max_err
                                             and n_in >= mtf._CFG.min_inliers),
                                     sam2_pass=sel.sum() / visible if visible else NAN)

    def row_flow(t, ref, T, acc, source, extra):
        """Frame t's row and record in flow mode (ref: the reference checked).
        check_err_px is measured as v2.4.1's held-out error is, whatever the
        source: the median residual of all of ref's visible held-out points
        under the accepted transform (fit_err_px: the fit's own error)."""
        Tr = ref_to_t(ref, T)
        anchors = {k: step4._warp(m, Tr, fov.shape) & fov for k, m in ref.masks.items()}
        rows[t] = step4._row(T, ref.base, ref.seg, "stabilized" if inside[t] else "tracked, no tool",
                             acc, True, source, anchors)
        tr, rot, sc = mtf.decompose(T)
        sel = ref.vis[t]
        res = np.linalg.norm(mtf.apply(Tr, ref.pts[sel]) - ref.tracks[t, sel], axis=1)
        good = int((res <= cfg.inlier_px).sum())
        ho = res[ref.hold[sel]]
        check = float(np.median(ho)) if len(ho) else NAN
        records[t] = {"frame": t, "status": rows[t]["status"], "reference": ref.f, "base": ref.base,
                      "segment": ref.seg, "source": source, "heldout_err_px": check,
                      "check_err_px": check, "fit_err_px": extra["check"], "total_err_px": acc,
                      "earlier_reference": ref is not refs[-1], "points": int(len(ref.pts)),
                      "visible_share": float(sel.mean()), "ref_index": ref.i,
                      "sampling": ref.sampling, "visible_points": int(sel.sum()),
                      "valid_correspondences": good,
                      "outlier_share": 1.0 - good / sel.sum() if sel.any() else NAN,
                      "camera_motion_px": float(np.linalg.norm(mtf.apply(Tr, probe) - probe,
                                                               axis=1).mean()),
                      "translation_px": tr, "rotation_deg": rot, "scale": sc,
                      **{k: v for k, v in extra.items() if k != "check"}}

    def assign_flow(t, end):
        """v2.4.3: chain the flow affine t-1 -> t, checked against CoTracker for
        drift (corrected by CoTracker's direct fit past drift_max_frac); where
        the chain breaks or a fast move is under way, reconnect with CoTracker
        correspondences checked by SAM2 memory and weighted by depth (one SAM2
        run serves every break within its window)."""
        pr = extras.flow.pair(t) if t > 0 else None
        if pr is not None and pr.ok:
            zoom[t] = math.log(max(pr.scale, 1e-6))
        rate = sum(zoom.get(u, 0.0) for u in range(t - move_n + 1, t + 1))
        if abs(rate) > cfg.move_tau:
            mv.on, mv.quiet = True, 0
        elif mv.on:
            mv.quiet = mv.quiet + 1 if abs(rate) < cfg.move_tau / 2 else 0
            mv.on = mv.quiet < move_n
        info = {"flow_ok": bool(pr is not None and pr.ok), "flow_vectors": pr.vectors if pr else 0,
                "flow_share": pr.share if pr else NAN, "flow_err_px": pr.err if pr else NAN,
                "zoom_rate": rate, "fast_move": mv.on}
        prev = rows.get(t - 1)
        ref = state.current
        if (prev is not None and prev["T"] is not None and pr is not None and pr.ok and not mv.on
                and ref is not None and prev["segment"] == ref.seg):
            T = mtf.compose(pr.M, prev["T"])
            ft = fit(ref, t)
            check = drift(ref, ft, ref_to_t(ref, T), t)
            if check == check and check > drift_max and ft.ok and ft.err < check:
                T = mtf.compose(ft.M, ref.base_T)
                row_flow(t, ref, T, math.hypot(ref.base_err, ft.err), "cotracker correction",
                         {**info, "check": ft.err, "drift_px": check})
                return True
            if not (check == check and check > max_err):
                acc = check if check == check else math.hypot(prev["acc_err"], pr.err)
                row_flow(t, ref, T, acc, "flow", {**info, "check": check, "drift_px": check})
                return True
        # recovery: CoTracker + SAM2 memory + depth
        if mv.episode is None or not (mv.episode.a <= t <= mv.episode.last):
            mv.episode = sam2_episode(t, end)
        best = None
        for r in refs:
            rf = reconnect_fit(r, t, mv.episode)
            if not rf.ok:
                continue
            total = math.hypot(r.base_err, rf.err)
            if total > max_err:
                continue
            key = (r.seg, round(total / cfg.prefer_px), r.i)
            if best is None or key < best[0]:
                best = (key, r, rf, total)
        if best is None:
            rows[t] = step4._row(None, None, -1, "unstabilized" if inside[t] else "no tool")
            records[t] = {"frame": t, "status": rows[t]["status"], **info}
            return False
        _, r, rf, total = best
        row_flow(t, r, mtf.compose(rf.M, r.base_T), total, "reconnected",
                 {**info, "check": rf.err, "sam2_pass_share": rf.sam2_pass})
        state.current = r
        return True

    def assign_quality(t, end):
        """v2.4.3.2 (select "quality"): the flow-chained transform (checked on
        the current reference's held-out points) and every reference's
        accepted direct CoTracker fit compete on registration quality and
        spatial support, continuity only breaking ties (selection_key);
        a chain CoTracker cannot check is taken only when nothing else is;
        otherwise recovery as v2.4.3 (CoTracker + SAM2 memory + depth),
        ranked the same way."""
        pr = extras.flow.pair(t) if t > 0 else None
        if pr is not None and pr.ok:
            zoom[t] = math.log(max(pr.scale, 1e-6))
        rate = sum(zoom.get(u, 0.0) for u in range(t - move_n + 1, t + 1))
        if abs(rate) > cfg.move_tau:
            mv.on, mv.quiet = True, 0
        elif mv.on:
            mv.quiet = mv.quiet + 1 if abs(rate) < cfg.move_tau / 2 else 0
            mv.on = mv.quiet < move_n
        info = {"flow_ok": bool(pr is not None and pr.ok), "flow_vectors": pr.vectors if pr else 0,
                "flow_share": pr.share if pr else NAN, "flow_err_px": pr.err if pr else NAN,
                "zoom_rate": rate, "fast_move": mv.on}
        cur, prev = state.current, rows.get(t - 1)
        cands, unchecked = [], None
        if (prev is not None and prev["T"] is not None and pr is not None and pr.ok and not mv.on
                and cur is not None and prev["segment"] == cur.seg):
            T = mtf.compose(pr.M, prev["T"])
            Tr = ref_to_t(cur, T)
            sel = cur.vis[t] & cur.hold
            if sel.sum() >= 5:
                err = float(np.median(np.linalg.norm(mtf.apply(Tr, cur.pts[sel])
                                                     - cur.tracks[t, sel], axis=1)))
                single = False
                if moving:                          # v2.4.3.3: spread over reliable anchors
                    q = fit_quality(cur, t, Tr, weights_of(cur, t), cfg, rmap, max_err)
                    err, single = (q["err_dist"] if q["err_dist"] == q["err_dist"] else err,
                                   q["n_reliable"] < 2)
                total = math.hypot(cur.base_err, err)
                if total <= max_err:
                    sup = support_cells(cur, Tr, t, rmap, cfg.inlier_px)
                    cands.append((selection_key(cfg, total, sup, 0, cur.seg, cur.i, 0, single),
                                  "flow", cur, T, total, err, sup))
            else:
                unchecked = T
        for r in refs:
            ft = fit(r, t)
            if not ft.ok:
                continue
            total = math.hypot(r.base_err, ferr(ft))
            if total > max_err:
                continue
            sup = ft.cells if moving else support_cells(r, ft.M, t, rmap, cfg.inlier_px)
            cont = 0 if r is cur else (1 if cur is not None and r.seg == cur.seg else 2)
            cands.append((selection_key(cfg, total, sup, cont, r.seg, r.i, 1,
                                        getattr(ft, "reduced", False)), "cotracker", r, ft,
                          total, ferr(ft), sup))
        if cands:
            cands.sort(key=lambda c: c[0])
            _, kind, r, X, total, err, sup = cands[0]
            alt = next((c for c in cands[1:] if c[2] is not r), None)
            sel_info = {"candidates": len(cands), "support_cells": sup,
                        "runner_up": alt[2].f if alt else "",
                        "runner_up_err_px": alt[4] if alt else NAN}
            if kind == "flow":
                row_flow(t, r, X, total, "flow", {**info, "check": err, "drift_px": err, **sel_info})
            else:
                direct_row(t, r, X, total, sum(1 for c in cands if c[1] == "cotracker"),
                           {**info, **sel_info})
            state.current = r
            return True
        if unchecked is not None:                   # nothing to check it against
            row_flow(t, cur, unchecked, math.hypot(prev["acc_err"], pr.err), "flow",
                     {**info, "check": NAN, "drift_px": NAN})
            return True
        if mv.episode is None or not (mv.episode.a <= t <= mv.episode.last):
            mv.episode = sam2_episode(t, end)
        best = None
        for r in refs:
            rf = reconnect_fit(r, t, mv.episode)
            if not rf.ok:
                continue
            total = math.hypot(r.base_err, rf.err)
            if total > max_err:
                continue
            sup, single = support_cells(r, rf.M, t, rmap, cfg.inlier_px), False
            if moving:
                q = fit_quality(r, t, rf.M, weights_of(r, t), cfg, rmap, max_err)
                sup, single = q["cells"], q["n_reliable"] < 2
            cont = 0 if r is cur else (1 if cur is not None and r.seg == cur.seg else 2)
            key = selection_key(cfg, total, sup, cont, r.seg, r.i, 2, single)
            if best is None or key < best[0]:
                best = (key, r, rf, total, sup)
        if best is None:
            rows[t] = step4._row(None, None, -1, "unstabilized" if inside[t] else "no tool")
            records[t] = {"frame": t, "status": rows[t]["status"], **info}
            return False
        _, r, rf, total, sup = best
        row_flow(t, r, mtf.compose(rf.M, r.base_T), total, "reconnected",
                 {**info, "check": rf.err, "sam2_pass_share": rf.sam2_pass, "support_cells": sup})
        state.current = r
        return True

    def backfill(t, first):
        """Frames before t without a transform, from the new reference's
        backward tracks."""
        for u in range(0 if first else max(0, t - link_n), t):
            if rows[u]["T"] is None:
                assign(u, now=False)

    def keep_at(f):
        """The current reference's anchors whose own affine still fits on frame
        f, with at least min_area of them off the tool."""
        if state.current is None:
            return {}
        free = ~pg.dilate(tool[f], mtf._CFG.tool_margin_px) if tool.get(f) is not None \
            else np.ones_like(fov)
        return {k: m for k, m in outlines(state.current, fit(state.current, f), fov).items()
                if (m & free).sum() >= min_area}

    def span_of(t):
        return next(((a, b) for a, b in spans if a <= t <= b), (t, t))

    def start(t, lo, hi, keep_too, reason):
        """A new reference for the need detected at frame t. "first": at t
        (v2.4). "scored": the candidates lo..hi (every cand_step, in a tool
        interval) are scored, the best tried first for anchors (ref_tries of
        them), then t as in v2.4."""
        order, cands = [], []
        if cfg.ref_select == "scored":
            frames_ = [u for u in range(max(0, lo), min(n - 1, hi) + 1, cfg.cand_step) if inside[u]]
            if t not in frames_ and inside[t]:
                frames_.append(t)
            cands = score_candidates(sorted(frames_), frames, gray, tool, fov, track, cfg, fps)
            order = [c for c in sorted(cands, key=lambda c: c["rank"]) if c["score"] > 0]
        tries = [(c["frame"], c) for c in order[:cfg.ref_tries]] + [(t, None)]
        for f, c in tries:
            ref = new_reference(f, keep_at(f) if keep_too else {}, reason)
            if c is not None:
                c["tried"] = True
            if ref is None:
                continue
            ref.trigger, ref.candidates = t, cands
            ref.mode = cfg.ref_select if c is not None or cfg.ref_select == "first" \
                else "scored, fell back to the trigger frame"
            ref.quality = c
            if c is not None:
                c["chosen"] = True
            return ref
        return None

    # v2.4.3.1: flow bridges over CoTracker's short gaps -------------------
    bridge_n = max(1, int(round(cfg.bridge_max_s * fps)))

    def ref_of(u):
        """The reference frame u was fitted to (its record's ref_index)."""
        i = records[u].get("ref_index")
        return refs[i] if i is not None else None

    def flow_pair(u):
        """The flow affine u-1 -> u if a bridge may use it: an affine on at
        least flow_min_inliers vectors. v2.4.3's reliability bar does not
        apply -- the check against CoTracker or SAM2 decides."""
        if u <= 0 or u >= n:
            return None
        p = extras.flow.pair(u)
        return p if p.M is not None and p.inliers >= cfg.flow_min_inliers else None

    def probe_px(T1, T2):
        """Mean distance between where two transforms put the probe points."""
        return float(np.linalg.norm(mtf.apply(T1, probe) - mtf.apply(T2, probe), axis=1).mean())

    def reliable(ref, t, brackets):
        """ref's points visible on t that sat within inlier_px of ref's
        accepted transform on each bracket frame (frames fitted to ref)."""
        sel = ref.vis[t].copy()
        for u in brackets:
            Tr = ref_to_t(ref, rows[u]["T"])
            sel &= ref.vis[u] & (np.linalg.norm(mtf.apply(Tr, ref.pts) - ref.tracks[u], axis=1)
                                 <= cfg.inlier_px)
        return sel

    def landmarks(t, T, seg, ep):
        """The anchors SAM2 followed onto t (object score > 0), how many of
        them T (segment seg) puts within max_err of their SAM2 mask's
        centroid, and the median distance."""
        if ep is None or ep.ref.seg != seg or not ep.a <= t <= ep.last:
            return 0, 0, NAN
        Tr = ref_to_t(ep.ref, T)
        dists = []
        for k in ep.ref.names:
            m = ep.masks.get(k, {}).get(t)
            if m is None or not m.any() or not ep.logits.get(k, {}).get(t, NAN) > 0:
                continue
            w = step4._warp(ep.ref.masks[k], Tr, fov.shape) & fov
            dists.append(math.dist(step4._centroid(w), step4._centroid(m)) if w.any()
                         else math.inf)
        return (len(dists), sum(d <= max_err for d in dists),
                float(np.median(dists)) if dists else NAN)

    def verify(t, cand, get_ep):
        """A bridge candidate (side, T, segment, [(reference, bracket
        frames)]) on frame t. CoTracker first: on every reference with at
        least bridge_min_points reliable points, their median residual must
        be within drift_max (a disagreement rejects). With too few on all,
        SAM2: at least bridge_min_anchors anchors, a majority of those it
        followed, within max_err. Returns (ok, reference, info)."""
        side, T, seg, checks = cand
        info = {"reliable_points": 0, "agree_px": NAN, "landmarks_agreeing": "",
                "verified_by": "", "bridge_reject": ""}
        worst, first = None, None
        for ref, br in checks:
            sel = reliable(ref, t, br)
            info["reliable_points"] += int(sel.sum())
            if sel.sum() < cfg.bridge_min_points:
                continue
            med = float(np.median(np.linalg.norm(mtf.apply(ref_to_t(ref, T), ref.pts[sel])
                                                 - ref.tracks[t, sel], axis=1)))
            worst = med if worst is None else max(worst, med)
            first = first or ref
        if first is not None:
            info["agree_px"] = worst
            if worst <= drift_max:
                return True, first, {**info, "verified_by": "cotracker points"}
            return False, None, {**info, "bridge_reject": "CoTracker points disagree"}
        ep = get_ep()
        if ep is None or ep.ref.seg != seg:
            return False, None, {**info, "bridge_reject": "too few CoTracker points, no SAM2 check"}
        followed, agree, dist = landmarks(t, T, seg, ep)
        info.update(landmarks_agreeing=f"{agree}/{followed}", agree_px=dist)
        if agree >= cfg.bridge_min_anchors and 2 * agree > followed:
            return True, ep.ref, {**info, "verified_by": "sam2 anatomy"}
        return False, None, {**info, "bridge_reject": "SAM2 anchors disagree"
                             if followed >= cfg.bridge_min_anchors
                             else "too few anchors followed by SAM2"}

    def bridge_window(a, b, L, B, use_sam2=True):
        """Frames a..b bridged by flow from the brackets L = a-1 and B = b+1
        (None: no transform there): chained forward from L and backward from
        B (stopping at the first pair a bridge may not use); where both
        chains run through in one segment and the forward one lands within
        drift_max of B (closure), their linear blend is tried first, then
        each side (older segment first, then forward). The first candidate
        that verify passes is taken; with SAM2 (use_sam2), one episode for
        the window, from L's reference, only if needed. Returns ({t:
        namespace(ok, T, ref, side, first candidate, info)}, closure px)."""
        fwd, bwd = {}, {}
        if L is not None:
            T = rows[L]["T"]
            for t in range(a, b + 1):
                p = flow_pair(t)
                if p is None:
                    break
                T = fwd[t] = mtf.compose(p.M, T)
        if B is not None:
            T = rows[B]["T"]
            for t in range(b, a - 1, -1):
                p = flow_pair(t + 1)
                if p is None:
                    break
                T = bwd[t] = mtf.compose(mtf.invert(p.M), T)
        closure = NAN
        if (L is not None and B is not None and b in fwd
                and rows[L]["segment"] == rows[B]["segment"] and flow_pair(B) is not None):
            closure = probe_px(mtf.compose(flow_pair(B).M, fwd[b]), rows[B]["T"])
        rL = ref_of(L) if L is not None else None
        rB = ref_of(B) if B is not None else None
        memo = {}

        def get_ep():
            if "ep" not in memo:
                memo["ep"] = sam2_episode(a, b, rL) if use_sam2 and rL is not None else None
            return memo["ep"]

        out = {}
        for t in range(a, b + 1):
            cands = []
            if closure == closure and closure <= drift_max:
                lam = (t - L) / (B - L)
                checks = [(rL, [L, B])] if rL is rB else [(rL, [L]), (rB, [B])]
                cands.append(("both", (1 - lam) * fwd[t] + lam * bwd[t], rows[L]["segment"],
                              checks))
            sides = []
            if t in fwd:
                sides.append(("forward", fwd[t], rows[L]["segment"], [(rL, [L])]))
            if t in bwd:
                sides.append(("backward", bwd[t], rows[B]["segment"], [(rB, [B])]))
            cands += sorted(sides, key=lambda c: c[2])
            res = types.SimpleNamespace(ok=False, T=None, ref=None, side="",
                                        first=cands[0][1] if cands else None,
                                        info={"bridge_reject": "no usable flow pair"})
            for k, c in enumerate(cands):
                ok, ref, info = verify(t, c, get_ep)
                if ok:
                    res.ok, res.T, res.ref, res.side, res.info = True, c[1], ref, c[0], info
                    break
                if k == 0:
                    res.info = info                 # why the first candidate failed
            out[t] = res
        return out, closure

    def bridge_gaps():
        """v2.4.3.1: every gap of tool-interval frames CoTracker left without
        a transform, up to bridge_max_s, bridged where the check passes
        (bridge_window). All gaps are found and bridged on v2.4.1's frames
        before any is written, so no bridge starts from, or is conditioned
        on, another."""
        gaps, t = [], 0
        while t < n:
            if inside[t] and rows[t]["T"] is None:
                a = t
                while t < n and inside[t] and rows[t]["T"] is None:
                    t += 1
                gaps.append((a, t - 1))
            else:
                t += 1
        done = []
        for a, b in gaps:
            gap = {"bridge_window": f"{a}-{b}", "bridge_gap": b - a + 1}
            L = a - 1 if a > 0 and rows[a - 1]["T"] is not None else None
            B = b + 1 if b + 1 < n and rows[b + 1]["T"] is not None else None
            why = ("gap longer than bridge_max_s" if b - a + 1 > bridge_n
                   else "no tracked frame either side" if L is None and B is None else "")
            if why:
                for t in range(a, b + 1):
                    records[t].update(gap, bridge_reject=why)
                continue
            res, closure = bridge_window(a, b, L, B)
            done.append((a, b, {**gap, "closure_px": closure}, res))
        for a, b, gap, res in done:
            for t in range(a, b + 1):
                r, p = res[t], extras.flow.pair(t) if t > 0 else None
                info = {**gap, "flow_ok": bool(p is not None and p.ok),
                        "flow_vectors": p.vectors if p else 0,
                        "flow_share": p.share if p else NAN, "flow_err_px": p.err if p else NAN,
                        **r.info}
                if r.ok:
                    row_flow(t, r.ref, r.T, math.hypot(r.ref.base_err, r.info["agree_px"]),
                             "flow bridge", {**info, "check": r.info["agree_px"],
                                             "bridge_side": r.side})
                else:
                    records[t].update(info)

    def bridge_holdout():
        """The bridge where CoTracker did track: windows of each of
        holdout_lengths frames (up to bridge_max_s) in the tool intervals
        that CoTracker fitted, brackets too, all in one segment --
        holdout_windows of them evenly spread -- hidden and bridged
        (bridge_window, no SAM2), against CoTracker's own transforms there
        (probe_px): the bridge's first candidate (before the check), the
        accepted one, linear interpolation of the brackets (no flow), and
        holding the last transform."""
        cot = [bool(inside[t] and rows[t]["T"] is not None
                    and str(records[t].get("source", "")).startswith("cotracker")) for t in range(n)]
        out = []
        for k in cfg.holdout_lengths:
            if k > bridge_n:
                continue
            starts = [a for a in range(1, n - k) if all(cot[a - 1:a + k + 1])
                      and len({rows[u]["segment"] for u in range(a - 1, a + k + 1)}) == 1]
            if not starts:
                continue
            pick = np.unique(np.linspace(0, len(starts) - 1,
                                         min(cfg.holdout_windows, len(starts))).round().astype(int))
            for a in (starts[i] for i in pick):
                b, L, B = a + k - 1, a - 1, a + k
                res, closure = bridge_window(a, b, L, B, use_sam2=False)
                for t in range(a, b + 1):
                    truth, r, lam = rows[t]["T"], res[t], (t - L) / (B - L)
                    out.append({"length": k, "window": f"{a}-{b}", "frame": t,
                                "closure_px": closure, "accepted": r.ok, "side": r.side,
                                "verified_by": r.info.get("verified_by", ""),
                                "reject": r.info.get("bridge_reject", ""),
                                "flow_px": probe_px(r.first, truth) if r.first is not None else NAN,
                                "accepted_px": probe_px(r.T, truth) if r.ok else NAN,
                                "interp_px": probe_px((1 - lam) * rows[L]["T"] + lam * rows[B]["T"],
                                                      truth),
                                "hold_px": probe_px(rows[L]["T"], truth)})
        return out

    miss, miss_from, last_try, weak_run = 0, 0, -10 ** 9, 0
    handover_n = max(1, int(round(cfg.handover_s * fps)))
    handover_gap = max(1, int(round(cfg.handover_gap_s * fps)))
    first_n = max(1, int(round(cfg.first_window_s * fps)))
    ahead_n = max(0, int(round(cfg.ahead_s * fps)))
    for t in range(n):
        if not refs:
            if inside[t] and t - last_try >= lost_n:
                last_try = t
                ref = start(t, t, min(span_of(t)[1], t + first_n), False, "reference")
                if ref is not None:
                    link(ref)
                    backfill(ref.f, first=True)
            if not refs:
                continue
        if flow_mode and t > refs[0].f:
            ok = assign_quality(t, n - 1) if cfg.select == "quality" else assign_flow(t, n - 1)
        else:
            ok = assign(t)
        # v2.4.3: a flow frame CoTracker could not check (too few of the current
        # reference's points visible) counts as a miss, so that lost_s of them
        # bring a new reference, linked through the chain, to check against.
        d_px = records[t].get("drift_px", 0.0)
        unchecked = ok and flow_mode and records[t].get("source") == "flow" and d_px != d_px
        if inside[t]:
            if ok and not unchecked:
                miss = 0
            else:
                miss_from = t if miss == 0 else miss_from
                miss += 1
        if cfg.handover and ok and inside[t] and state.current is not None \
                and rows[t]["T"] is not None:
            def strong(r):                          # r fits t with enough points, spread out
                ft = fit(r, t)
                return bool(ft.ok and r.vis[t].mean() >= cfg.handover_visible
                            and support_cells(r, ft.M, t, rmap, cfg.inlier_px) >= cfg.handover_cells)
            # weakening: no reference fits t strongly any more (the current one included)
            weak = not any(strong(r) for r in refs)
            weak_run = weak_run + 1 if weak else 0
            if (weak_run >= handover_n and len(refs) < cfg.max_refs
                    and t - max([r.trigger for r in refs] + [last_try]) >= handover_gap):
                last_try, weak_run = t, 0
                a, b = span_of(t)
                ref = start(t, t, min(b, t + ahead_n), True, "handover (current weakening)")
                if ref is not None and not drop_duplicate(ref):
                    link(ref)
                    backfill(ref.f, first=False)
        if miss >= lost_n and len(refs) < cfg.max_refs and t - last_try >= lost_n:
            last_try, miss = t, 0
            a, b = span_of(t)
            ref = start(t, max(a, miss_from), min(b, t + ahead_n), True,
                        "new reference" + (", flow unchecked by CoTracker" if unchecked else ""))
            if ref is not None and (cfg.handover or cfg.link_pooled) and drop_duplicate(ref):
                ref = None                          # (v2.4.1's path unchanged)
            if ref is not None:
                link(ref)
                assign(t)
                backfill(ref.f, first=False)
    if cfg.cycle_every:
        cycle_checks(refs, records, track, cfg)
    if cfg.motion == "bridge" and extras.flow is not None:
        extras.bridge_holdout = bridge_holdout()
        bridge_gaps()
    return rows, records, refs, events


# --------------------------------------------------------------------------
# report and outputs


def report(stem, rows, records, refs, events, fp, geom, cfg, circle=None, fps=15.0, holdout=None):
    n = len(rows)
    inside = [t for t in range(n) if rows[t]["status"] not in ("no tool", "tracked, no tool")]
    stab = [t for t in inside if rows[t]["T"] is not None]
    gap = [t for t in range(n) if rows[t]["status"] == "tracked, no tool"]
    errs = [e for e in (records[t].get("heldout_err_px", NAN) for t in stab) if e == e]
    tot = [e for e in (records[t].get("total_err_px", NAN) for t in stab) if e == e]
    again = sum(1 for t in stab if records[t]["earlier_reference"])
    vc = [records[t]["valid_correspondences"] for t in stab]
    chk = [e for e in (records[t].get("check_err_px", NAN) for t in stab) if e == e]
    cyc_pts = sum(records[t].get("cycle_points", 0) for t in stab)
    cyc_false = sum(records[t].get("cycle_false", 0) for t in stab)
    segs = sorted({r.seg for r in refs})
    L = [f"# Step 4 v2.4: CoTracker3 anchors and tool-tip footprint, {stem}", "",
         "Every frame is fitted straight to a reference from CoTracker3 point tracks, never "
         "chained. T is an image-plane affine approximation of camera motion, not a 3D pose. "
         "The footprint is where the step-1 tip is, time-weighted, wherever step 2 trusts it; "
         "it is not verified tissue contact.", "",
         "## Camera motion", "",
         f"- {len(stab)}/{len(inside)} tool-interval frames have a transform; {len(gap)} frames "
         "with no tool were tracked too (anchors drawn).",
         f"- References: {len(refs)}, in {len(segs)} segment(s): "
         + "; ".join(f"frame {r.f} ({r.event['reason']}): {', '.join(r.names)}" for r in refs) + ".",
         f"- An earlier reference was used again on {again} frames (its points visible and "
         "fitting again).",
         f"- Reference frames chosen by {cfg.ref_select!r}: "
         + "; ".join(f"frame {r.f} (needed at {r.trigger}"
                     + (f", score {r.quality['score']:.2f}, rank {r.quality['rank']} of "
                        f"{len(r.candidates)}" if r.quality else "") + ")" for r in refs)
         + ". Points still visible within 1 s of their reference: "
         + ", ".join(step4._fmt(reference_survival(r, fps, 1.0), "{:.0%}") for r in refs) + ".",
         f"- Camera motion ({cfg.motion!r}): transforms from "
         + ", ".join(f"{k} on {v} frames" for k, v in sorted(collections.Counter(
             records[t].get("source", "") for t in stab).items()))
         + f"; fast-move frames {sum(1 for t in stab if records[t].get('fast_move'))}; "
         f"CoTracker check of the final transforms: median "
         f"{step4._fmt(np.median(chk) if chk else NAN)} px over {len(chk)} frames.",
         f"- Points ({cfg.sampling!r}): "
         + "; ".join(f"frame {r.f}: {len(r.pts)} in {len(r.names)} "
                     f"{'superpixels' if r.sampling == 'anatomy' else 'anchors'}" for r in refs)
         + f". Valid correspondences per frame (within {cfg.inlier_px:g} px of the transform): "
         f"mean {step4._fmt(np.mean(vc) if vc else NAN, '{:.1f}')}; cycle-check false matches "
         f"{step4._fmt(cyc_false / cyc_pts if cyc_pts else NAN, '{:.1%}')} of {cyc_pts} "
         "checked points.",
         f"- Held-out error of the fit: median {step4._fmt(np.median(errs) if errs else NAN)} px, "
         f"max {step4._fmt(max(errs) if errs else NAN)} px; with the link to the base view: "
         f"median {step4._fmt(np.median(tot) if tot else NAN)} px, max "
         f"{step4._fmt(max(tot) if tot else NAN)} px (limit "
         f"{cfg.max_drift_frac * geom.radius:.1f} px).", ""]
    if cfg.motion == "bridge":
        L[-1:-1] = [bridge_summary(records, cfg)]
    if circle:
        L += [f"Nine-region grid: centre ({circle['cx']:.1f}, {circle['cy']:.1f}), radius "
              f"{circle['radius']:.1f} px, fitted by RANSAC to the FOV mask's rim "
              f"({circle['rim_share_within']:.0%} of it within {circle['rim_within_px']:g} px; a "
              f"plain least-squares fit was {circle['least_squares_off_px']:.1f} px off), then to "
              f"the view's visible edge: on {circle['edge_rays']} of 360 rays the edge lies "
              f"{step4._fmt(circle['edge_offset_median_px'])} px from the circle (90%: "
              f"{step4._fmt(circle['edge_offset_p90_px'])} px). See grid.png.", ""]
    pts = np.array([[geom.cx, geom.cy]] + [list(pg.region_anchor(r, geom, 0.9)) for r in range(2, 10)])
    disp = [float(np.linalg.norm(mtf.apply(rows[t]["T"], pts) - pts, axis=1).max()) for t in stab]
    if disp:
        L += [f"Camera motion: the grid moved up to {max(disp):.1f} px "
              f"({max(disp) / geom.radius:.0%} of R) from its reference.", ""]
    if holdout:
        L += holdout_table(holdout)
    cov = fp.get("coverage")
    if cov:
        warn = [f"reference {k}: {v['outside_s']:.2f} of {v['tip_s']:.2f} s outside"
                for k, v in cov["outside_by_reference"].items()
                if v["tip_s"] >= 0.5 and v["outside_s"] > 0.5 * v["tip_s"]]
        L += ["## Coverage (trusted tool-tip time)", "",
              f"- with an accepted transform: {cov['tip_s_accepted_transform']:.2f} s of "
              f"{cov['trusted_tip_s']:.2f} s",
              f"- connected to the main segment ({fp['main_segment']}, base frame "
              f"{fp['reference']}): {cov['tip_s_main_segment']:.2f} s",
              f"- inside the main base view's nine-region grid: {cov['tip_s_main_inside_grid']:.2f} s",
              f"- in the main segment but outside that view (out-of-FOV): "
              f"{cov['tip_s_main_outside_view']:.2f} s"
              + (f" -- warning, mostly outside on {'; '.join(warn)}" if warn else ""),
              f"- accepted but uncertain (check error above {cfg.drift_max_frac:.1%} of R): "
              f"{cov['tip_s_uncertain_transform']:.2f} s; without a transform: "
              f"{cov['tip_s_no_transform']:.2f} s", ""]
    c = fp["clip"]
    L += ["## Footprint (tool tip, seconds per region)", "",
          f"Main segment {fp['main_segment']} (reference frame {fp['reference']}): {c['frames']} "
          f"frames, {c['seconds']:.2f} s, the same for raw and stabilized. Left out: "
          f"{fp['unstabilized_frames']} trusted-tip frames without a transform "
          f"({fp['unstabilized_s']:.2f} s) and {fp['other_segment_frames']} in other segments "
          f"({fp['other_segment_s']:.2f} s), of {fp['valid_frames']} ({fp['valid_s']:.2f} s).", "",
          "| | " + " | ".join(f"R{k}" for k in range(1, 10)) + " | outside | max share | norm. entropy |",
          "|---|" + "---|" * 12]
    for lab, key, out, conc in (("raw (s)", "raw_s", c["raw_outside_s"], c["conc_raw"]),
                                ("stabilized (s)", "stab_s", c["stab_outside_s"], c["conc_stab"])):
        L.append(f"| {lab} | " + " | ".join(f"{v:.2f}" if v else "·" for v in c[key])
                 + f" | {out:.2f} | {step4._fmt(conc[0], '{:.0%}')} | {step4._fmt(conc[1])} |")
    L += ["", f"JSD raw vs stabilized {step4._fmt(c['jsd_raw_vs_stab'])}; region changed by "
          f"compensation on {c['region_changed']}/{c['frames']} frames; the tip's median distance "
          f"to a region boundary {step4._fmt(c['boundary_px_median'], '{:.0f}')} px.", "",
          "### Per tool interval (share of its time)", "",
          "| interval | frames | " + " | ".join(f"R{k} raw/stab" for k in range(1, 10)) + " | JSD |",
          "|---|---|" + "---|" * 10]
    for k, v in fp["intervals"].items():
        L.append(f"| {k} | {v['frames']} | "
                 + " | ".join(f"{a:.0%}/{b:.0%}" if a or b else "·" for a, b in zip(v["raw"], v["stab"]))
                 + f" | {step4._fmt(v['jsd_raw_vs_stab'])} |")
    return "\n".join(L) + "\n"


def bridge_summary(records, cfg):
    """One report line: the gaps CoTracker left in the tool intervals, those
    within bridge_max_s, the frames bridged (by what check) and why the
    rest were not."""
    win = collections.defaultdict(list)
    for t in sorted(records):
        if records[t].get("bridge_window"):
            win[records[t]["bridge_window"]].append(t)
    frames = [t for ts in win.values() for t in ts]
    br = [t for t in frames if records[t].get("source") == "flow bridge"]
    by = collections.Counter(records[t]["verified_by"] for t in br)
    rej = collections.Counter(records[t].get("bridge_reject") or "?" for t in frames
                              if records[t].get("source") != "flow bridge")
    short = [w for w, ts in win.items()
             if records[ts[0]].get("bridge_reject") != "gap longer than bridge_max_s"]
    return (f"- Bridge (v2.4.3.1): {len(win)} gaps CoTracker left in the tool intervals "
            f"({len(frames)} frames), {len(short)} within {cfg.bridge_max_s:g} s; "
            f"{len(br)} frames bridged by flow ("
            + (", ".join(f"{v} checked by {k}" for k, v in sorted(by.items())) or "none")
            + "); left unstabilized: "
            + (", ".join(f"{v} ({k})" for k, v in sorted(rej.items())) or "none") + ".")


def holdout_table(holdout):
    """Report lines: the bridge on windows CoTracker tracked, hidden, against
    CoTracker's own transforms, by window length."""
    def mp(rs, key):
        v = [r[key] for r in rs if r[key] == r[key]]
        return f"{np.median(v):.1f} / {np.percentile(v, 90):.1f}" if v else "·"
    L = ["## Bridge hold-out", "",
         "Windows CoTracker tracked, hidden and bridged by the same code (no SAM2). Distance "
         "from CoTracker's own transform at the probe points, px, median / 90th percentile; "
         "CoTracker's own error is the floor. Flow bridge = the first candidate, before the "
         "check; accepted = the frames the check passed.", "",
         "| frames hidden | windows | frames | flow bridge | accepted | accepted bridge "
         "| interpolation (no flow) | hold last |", "|---|---|---|---|---|---|---|---|"]
    for k in sorted({r["length"] for r in holdout}):
        rs = [r for r in holdout if r["length"] == k]
        L.append(f"| {k} | {len({r['window'] for r in rs})} | {len(rs)} | {mp(rs, 'flow_px')} "
                 f"| {np.mean([r['accepted'] for r in rs]):.0%} | {mp(rs, 'accepted_px')} "
                 f"| {mp(rs, 'interp_px')} | {mp(rs, 'hold_px')} |")
    return L + [""]


def points_picture(frame, fov, tool_t, ref):
    """A reference frame with the pixels points may not be sampled on dimmed
    (valid_mask) and its query points, coloured by the anchor or superpixel
    they belong to; cropped to the view. No text."""
    img = frame.copy()
    bad = ~valid_mask(frame, tool_t, fov)
    img[bad] = (0.35 * img[bad]).astype(np.uint8)
    colour = {k: step4.ANCHOR_BGR[i % len(step4.ANCHOR_BGR)] for i, k in enumerate(ref.names)}
    for (x, y), k in zip(ref.pts, ref.owner):
        cv2.circle(img, (int(round(x)), int(round(y))), 3, colour[k], -1, cv2.LINE_AA)
    x0, x1, y0, y1 = tracking._crop_box(fov)
    return img[y0:y1, x0:x1]


def reference_rows(refs, records, fps):
    """One row per reference: where and how it was chosen, its points'
    survival around it, and the frames it was used on with their error."""
    out = []
    for r in refs:
        used = [rec for rec in records.values() if rec.get("reference") == r.f
                and rec["status"] == "stabilized"]
        errs = [rec["heldout_err_px"] for rec in used if rec.get("heldout_err_px", NAN) == rec.get("heldout_err_px", NAN)]
        q = r.quality or {}
        out.append({"reference": r.f, "mode": r.mode, "sampling": r.sampling,
                    "groups": len(r.names), "trigger": r.trigger, "base": r.base,
                    "segment": r.seg, "anchors": " ".join(r.names), "points": int(len(r.pts)),
                    "survival_1s": reference_survival(r, fps, 1.0),
                    "survival_2s": reference_survival(r, fps, 2.0),
                    "frames_used": len(used),
                    "heldout_err_median_px": float(np.median(errs)) if errs else NAN,
                    "visible_share_mean": float(np.mean([rec["visible_share"] for rec in used]))
                    if used else NAN,
                    **{k: q.get(k, "") for k in ("score", "rank", "sharp_still", "coverage",
                                                 "spread", "unoccluded", "persistence",
                                                 "sharpness", "motion_px", "tool_share")}})
    return out


LINK_FIELDS = ("segment", "reference_a", "reference_b", "index_a", "index_b", "base",
               "link_frame_a", "link_frame_b", "link_err_a_px", "link_err_b_px", "err_px",
               "m00", "m01", "m02", "m10", "m11", "m12", "translation_px", "rotation_deg",
               "scale")


def reference_links(refs):
    """The transform between every two references A (older) and B of one
    segment: T_A->B = T_base->B . T_base->A^-1, from the links each made to
    the base view (link), its error estimated from theirs. References of
    different segments have none."""
    out = []
    for a in refs:
        for b in refs:
            if a.i >= b.i or a.seg is None or a.seg != b.seg:
                continue
            M = mtf.compose(b.base_T, mtf.invert(a.base_T))
            tr, rot, sc = mtf.decompose(M)
            out.append({"segment": a.seg, "reference_a": a.f, "reference_b": b.f,
                        "index_a": a.i, "index_b": b.i, "base": a.base,
                        "link_frame_a": "" if a.link is None else a.link,
                        "link_frame_b": "" if b.link is None else b.link,
                        "link_err_a_px": a.base_err, "link_err_b_px": b.base_err,
                        "err_px": math.hypot(a.base_err, b.base_err),
                        **{f"m{r}{c}": float(M[r, c]) for r in range(2) for c in range(3)},
                        "translation_px": tr, "rotation_deg": rot, "scale": sc})
    return out


def write_outputs(out_dir, stem, frames, tool, fov, geom, fps, rows, records, refs, events,
                  samples, fp, acfg, cfg, circle=None, holdout=None, tables=None):
    os.makedirs(out_dir, exist_ok=True)
    mtf.write_csv(os.path.join(out_dir, "samples.csv"), samples)
    mtf.write_csv(os.path.join(out_dir, "registration.csv"), [records[t] for t in sorted(records)])
    mtf.write_csv(os.path.join(out_dir, "anchors.csv"), step4.anchor_rows(events))
    with open(os.path.join(out_dir, "footprint.json"), "w") as f:
        json.dump(step4._jsonable(fp), f, indent=1)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({"tracker": asdict(cfg), "anchors": asdict(acfg), "features": asdict(mtf._CFG),
                   "view_circle": circle}, f, indent=1)
    if circle:
        with open(os.path.join(out_dir, "view_circle.json"), "w") as f:
            json.dump(step4._jsonable(circle), f, indent=1)
    cv2.imwrite(os.path.join(out_dir, "grid.png"), grid_picture(frames, fov, geom))
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(report(stem, rows, records, refs, events, fp, geom, cfg, circle, fps, holdout))
    mtf.write_csv(os.path.join(out_dir, "references.csv"), reference_rows(refs, records, fps))
    links = reference_links(refs)
    if links:
        mtf.write_csv(os.path.join(out_dir, "reference_links.csv"), links)
    else:                                           # none: the header only
        with open(os.path.join(out_dir, "reference_links.csv"), "w") as f:
            f.write(",".join(LINK_FIELDS) + "\n")
    if holdout:
        mtf.write_csv(os.path.join(out_dir, "bridge_holdout.csv"), holdout)
    for name, rows_ in (tables or {}).items():
        mtf.write_csv(os.path.join(out_dir, name), rows_)
    mtf.write_csv(os.path.join(out_dir, "reference_candidates.csv"),
                  [{"reference": r.f, "trigger": r.trigger, **{k: v for k, v in c.items()}}
                   for r in refs for c in r.candidates])
    mtf.write_csv(os.path.join(out_dir, "superpixels.csv"),
                  [{**row, "points": int(np.sum(r.owner == row["superpixel"]))}
                   for r in refs for row in r.superpixels])
    for r in refs:
        cv2.imwrite(os.path.join(out_dir, f"points_frame_{r.f:03d}.png"),
                    points_picture(frames[r.f], fov, tool.get(r.f), r))
    if fp["clip"]["frames"]:
        step4.footprint_figure(os.path.join(out_dir, "footprint.png"), fp, geom)
    colour_of = {}
    for ev in events:
        for k in [*ev["kept_masks"], *ev["chosen"]]:
            if ev["used"] and k not in colour_of:
                colour_of[k] = step4.ANCHOR_BGR[len(colour_of) % len(step4.ANCHOR_BGR)]
    for ev in events:
        if ev["used"]:
            cv2.imwrite(os.path.join(out_dir, f"anchors_frame_{ev['frame']:03d}.png"),
                        step4.anchors_picture(frames[ev["frame"]], fov, tool.get(ev["frame"]), ev,
                                              colour_of))
    step4.write_video(os.path.join(out_dir, "stabilized.mp4"), frames, fov, geom, tool, rows,
                      samples, colour_of, fps)


def load_clip(video, cache_dir, tip_quality=True):
    """A clip as step 4 v2.4 reads it: frames, step 1's masks (`tool`; `present`:
    those it takes for an instrument), tips and tool intervals, the view
    circle (RANSAC on the FOV mask's rim, refined to the visible edge) and
    the FOV trimmed to it, grey frames, step 2's tip quality (tip_quality)
    and the timestamps."""
    frames, fps, tool, tips, fov = tool_mask.analyze_clip(
        video, mask_cache=tool_mask.cache_path(video, cache_dir))
    n = len(frames)
    # Only masks step 1 takes for an instrument: a rejected one would hide the anatomy.
    status = tool_mask.frame_status(tool, fov, n, frames=frames)
    present = {t: m for t, m in tool.items() if status[t] in ("tool", "no_rim")}
    intervals = tool_mask.load_intervals(video, cache_dir)
    spans = sorted((iv["start_frame"], iv["end_frame"]) for iv in intervals)
    pcfg, tcfg = pg.PromptConfig(), tracking.TrackConfig()
    # The nine-region grid's circle: RANSAC on the FOV mask's rim, then
    # refined to the view's visible edge in the image, and checked against it.
    geom, circle = view_circle(fov, pcfg.center_ratio, pcfg.sector_offset_deg)
    circle["mask_circle"] = [circle["cx"], circle["cy"], circle["radius"]]
    geom, refined = refine_to_edge(frames, geom)
    circle.update(cx=round(geom.cx, 2), cy=round(geom.cy, 2), radius=round(geom.radius, 2),
                  refined_to_edge=refined, **edge_offsets(frames, geom))
    # The FOV mask's leaks outside the view (a black border not quite black) go.
    disk = np.zeros(fov.shape, np.uint8)
    cv2.circle(disk, (int(round(geom.cx)), int(round(geom.cy))), int(round(geom.radius + 3)), 1, -1)
    fov = fov & disk.astype(bool)
    print(f"view circle: centre ({geom.cx:.1f}, {geom.cy:.1f}), radius {geom.radius:.1f}; "
          f"visible edge {circle['edge_offset_median_px']} px from it (90%: "
          f"{circle['edge_offset_p90_px']} px) on {circle['edge_rays']} of 360 rays")
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    tipq = None
    if tip_quality:
        tipq, _, _, _ = tracking.tip_and_contour(frames, dict(enumerate(gray)), tool, tips, fov,
                                                 geom, 0, n - 1, pcfg, tcfg, intervals)
    timestamps = step4.clip_timestamps(video, n, fps)
    return types.SimpleNamespace(frames=frames, fps=fps, tool=tool, tips=tips, fov=fov, n=n,
                                 present=present, intervals=intervals, spans=spans, geom=geom,
                                 circle=circle, gray=gray, tipq=tipq, timestamps=timestamps)


def write_dump(out_dir, refs, rows, records, shape):
    """What a run tracked, for reference_diagnostics.py: per reference its
    frame, segment, link to the base view, anchors (masks packed), query
    points with owner and held-out flags, and CoTracker's tracks and
    visibility over the whole clip; per frame the transform T_base->t (NaN
    without one), the reference fitted (-1 none), segment and source.
    Writes tracks.npz and tracks.json in out_dir."""
    n = len(rows)
    arr = {"T": np.stack([rows[t]["T"] if rows[t]["T"] is not None else np.full((2, 3), np.nan)
                          for t in range(n)]).astype(np.float64),
           "ref_index": np.array([records[t].get("ref_index", -1) for t in range(n)], np.int32),
           "segment": np.array([rows[t]["segment"] if rows[t]["T"] is not None else -1
                                for t in range(n)], np.int32)}
    meta = {"frames": n, "shape": list(shape), "refs": [],
            "source": [rows[t]["source"] for t in range(n)],
            "status": [rows[t]["status"] for t in range(n)]}
    for r in refs:
        k = f"r{r.i}_"
        arr[k + "pts"] = np.asarray(r.pts, np.float32)
        arr[k + "owner"] = np.array([r.names.index(o) for o in r.owner], np.int32)
        arr[k + "hold"] = np.asarray(r.hold, bool)
        arr[k + "tracks"] = np.asarray(r.tracks, np.float32)
        arr[k + "vis"] = np.asarray(r.vis, bool)
        arr[k + "base_T"] = np.asarray(r.base_T, np.float64)
        arr[k + "masks"] = np.stack([np.packbits(r.masks[nm].ravel()) for nm in r.names])
        if getattr(r, "rho", None) is not None:
            arr[k + "rho"] = np.asarray(r.rho, np.float32)
        meta["refs"].append({"i": r.i, "f": int(r.f), "names": list(r.names),
                             "seg": None if r.seg is None else int(r.seg), "base": int(r.base),
                             "base_err": float(r.base_err),
                             "link": None if r.link is None else int(r.link),
                             "sampling": r.sampling, "mode": r.mode, "trigger": int(r.trigger),
                             "rho_work": float(getattr(r, "rho_work", NAN)),
                             "reason": r.event["reason"]})
    np.savez_compressed(os.path.join(out_dir, "tracks.npz"), **arr)
    with open(os.path.join(out_dir, "tracks.json"), "w") as f:
        json.dump(meta, f, indent=1)


def load_dump(run_dir):
    """write_dump's references as namespaces fit_frame and the rest take,
    and the per-frame arrays: (refs, frames namespace(T, ref_index,
    segment, source, status))."""
    with open(os.path.join(run_dir, "tracks.json")) as f:
        meta = json.load(f)
    z = np.load(os.path.join(run_dir, "tracks.npz"))
    h, w = meta["shape"]
    refs = []
    for m in meta["refs"]:
        k = f"r{m['i']}_"
        names = m["names"]
        packed = z[k + "masks"]
        masks = {nm: np.unpackbits(packed[j])[:h * w].reshape(h, w).astype(bool)
                 for j, nm in enumerate(names)}
        refs.append(types.SimpleNamespace(
            i=m["i"], f=m["f"], names=names, masks=masks, pts=z[k + "pts"],
            owner=np.array([names[j] for j in z[k + "owner"]]), hold=z[k + "hold"],
            tracks=z[k + "tracks"], vis=z[k + "vis"], seg=m["seg"], base=m["base"],
            base_T=z[k + "base_T"], base_err=m["base_err"], link=m["link"],
            sampling=m["sampling"], mode=m["mode"], trigger=m["trigger"],
            rho=z[k + "rho"] if k + "rho" in z.files else None, rho_work=m["rho_work"],
            reason=m["reason"]))
    frames = types.SimpleNamespace(T=z["T"], ref_index=z["ref_index"], segment=z["segment"],
                                   source=meta["source"], status=meta["status"])
    return refs, frames


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Step 4 v2.4: CoTracker3 anchors, camera motion and the tool-tip footprint.")
    p.add_argument("video")
    p.add_argument("--output", default=OUTPUT_DIR, help="outputs go to <output>/<clip>/")
    p.add_argument("--cache-dir", default=tool_mask.TOOL_MASK_DIR,
                   help="folder of step 1's mask cache and tool intervals")
    p.add_argument("--anchors", type=int, default=step4.AnchorConfig.n_anchors)
    p.add_argument("--points", type=int, default=TrackerConfig.points_per_anchor,
                   help="points CoTracker3 follows per anchor")
    p.add_argument("--lost-s", type=float, default=TrackerConfig.lost_s,
                   help="tool-interval frames without a fit this long -> a new reference")
    p.add_argument("--sam2-ckpt", default=ats.DEFAULT_SAM2_CKPT)
    p.add_argument("--sam2-cfg", default=ats.DEFAULT_SAM2_CFG)
    p.add_argument("--ref-select", choices=("first", "scored"), default=TrackerConfig.ref_select,
                   help="reference frames: first = where one is needed (v2.4); scored = the best "
                        "nearby frame by sharpness, coverage, point spread, occlusion and "
                        "persistence (v2.4.1)")
    p.add_argument("--sampling", choices=("anchors", "anatomy"), default=TrackerConfig.sampling,
                   help="query points: in the three anchors (v2.4) or spread evenly over every "
                        "reliable superpixel (v2.4.2)")
    p.add_argument("--anatomy-points", type=int, default=TrackerConfig.anatomy_points,
                   help="points spread across the anatomy (--sampling anatomy)")
    p.add_argument("--motion", choices=("cotracker", "flow", "bridge"), default=TrackerConfig.motion,
                   help="camera motion: CoTracker3 straight to the reference (v2.4); optical "
                        "flow chained frame to frame, CoTracker3 + SAM2 + depth reconnecting "
                        "(v2.4.3); or CoTracker3 as v2.4, flow bridging its short gaps where "
                        "CoTracker's points or SAM2's anchors agree (v2.4.3.1)")
    p.add_argument("--bridge-max-s", type=float, default=TrackerConfig.bridge_max_s,
                   help="--motion bridge: gaps up to this long are bridged")
    p.add_argument("--select", choices=("oldest", "quality"), default=TrackerConfig.select,
                   help="competing references: oldest segment first (v2.4), or registration "
                        "quality and spatial support, continuity breaking ties (v2.4.3.2)")
    p.add_argument("--tool-moved-check", action="store_true",
                   help="leave tissue the tool moves out of the anchors (v2.4.3.2)")
    p.add_argument("--link-check", action="store_true",
                   help="validate every link over independent shared frames (v2.4.3.2)")
    p.add_argument("--rebase", action="store_true",
                   help="each segment's base: the reference with most tip time inside its grid; "
                        "the main segment: the one whose base holds most (v2.4.3.2)")
    p.add_argument("--moving-anchors", choices=("none", "soft", "exclude"),
                   default=TrackerConfig.moving_anchors,
                   help="anchors moving on their own (anchor_confidence): weighted down, or left "
                        "out on strong evidence (v2.4.3.3)")
    p.add_argument("--anchor-confidence-select", action="store_true",
                   help="also screen candidate tissues by tissue_confidence at anchor choice")
    p.add_argument("--link-multi-only", action="store_true",
                   help="links: only frames both fit with 2+ reliable anchors count (v2.4.3.3)")
    p.add_argument("--handover", action="store_true",
                   help="start a new reference while the current one still fits, once it weakens")
    p.add_argument("--link-pooled", action="store_true",
                   help="links: pooled similarity over shared frames, floor-relative validation")
    p.add_argument("--anatomy-min-cover", type=float, default=TrackerConfig.anatomy_min_cover,
                   help="--sampling anatomy: top up the reliable superpixels until they cover this "
                        "share of the view (e.g. 0.3; 0 = off)")
    p.add_argument("--link-soft-weights", action="store_true",
                   help="pooled links: anchors weighted by anchor_confidence, as link_ablation")
    p.add_argument("--link-allow-frac", type=float, default=TrackerConfig.link_allow_frac,
                   help="pooled links: held-out within floor + max(4 px, this x R); 0.025 = 2.5%% R")
    p.add_argument("--link-agree", choices=("sector", "tip"), default=TrackerConfig.link_agree,
                   help="pooled links: estimates agree by sector flips or distance at the tips")
    p.add_argument("--dump", action="store_true",
                   help="also save every reference's CoTracker tracks and every frame's transform "
                        "(tracks.npz, tracks.json) for reference_diagnostics.py")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    import torch

    acfg = step4.AnchorConfig(n_anchors=args.anchors)
    cfg = TrackerConfig(points_per_anchor=args.points, lost_s=args.lost_s,
                        ref_select=args.ref_select, sampling=args.sampling,
                        anatomy_points=args.anatomy_points, motion=args.motion,
                        bridge_max_s=args.bridge_max_s, select=args.select,
                        tool_moved_check=args.tool_moved_check, link_check=args.link_check,
                        rebase=args.rebase, moving_anchors=args.moving_anchors,
                        link_multi_only=args.link_multi_only,
                        anchor_conf_select=args.anchor_confidence_select,
                        handover=args.handover, link_pooled=args.link_pooled,
                        link_soft_weights=args.link_soft_weights,
                        anatomy_min_cover=args.anatomy_min_cover,
                        link_allow_frac=args.link_allow_frac, link_agree=args.link_agree)
    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = os.path.join(args.output, stem)
    clip = load_clip(args.video, args.cache_dir)
    frames, fps, tool, tips, fov, n = clip.frames, clip.fps, clip.tool, clip.tips, clip.fov, clip.n
    present, intervals, spans, geom, circle = (clip.present, clip.intervals, clip.spans, clip.geom,
                                               clip.circle)
    gray, tipq, timestamps = clip.gray, clip.tipq, clip.timestamps

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA not available; pass --device cpu (slow)")
    dino = tissue_regions.load_dinov2(device=args.device)
    depther = tissue_regions.load_depther(device=args.device)
    ipred = ats.load_sam2(args.sam2_cfg, args.sam2_ckpt, args.device)
    tracker = CoTracker(load_cotracker(args.device), frames, fov, args.device)
    rcfg = tissue_regions.RegionConfig()
    min_area = acfg.min_area_frac * fov.sum()

    def segment(t):
        with contextlib.ExitStack() as stack:
            stack.enter_context(torch.inference_mode())
            if args.device.startswith("cuda"):
                stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
            seg = tissue_regions.segment_regions(frames[t], fov, present.get(t), dino, depther,
                                                 ipred, rcfg, args.device)
        tissues = {f"f{t}_tissue{k}": seg["final"] == k for k in range(len(seg["tissues"]))}
        print(f"  frame {t}: {len(seg['tissues'])} tissues segmented")
        return {k: m for k, m in tissues.items() if m.sum() >= min_area}, seg

    def track(f, pts, lo=None, hi=None):
        if lo is None and hi is None:
            print(f"  CoTracker3: {len(pts)} points from frame {f}")
        return tracker.track(f, pts, lo, hi)

    extras = types.SimpleNamespace(flow=None, depth=None, sam2=None, tips=tips, geom=geom)
    if cfg.tool_moved_check:                    # it measures tissue motion with optical flow
        extras.flow = FlowMotion(frames, gray, present, fov, cfg)
    workdir = None
    if cfg.motion in ("flow", "bridge"):        # v2.4.3: flow, depth, SAM2; v2.4.3.1: flow, SAM2
        import tempfile
        extras.flow = extras.flow or FlowMotion(frames, gray, present, fov, cfg)
        vpred = tracking.load_video_predictor(args.sam2_cfg, args.sam2_ckpt, args.device)
        workdir = tempfile.mkdtemp(prefix="v243_")
        ys_, xs_ = np.nonzero(fov)
        y0, y1, x0, x1 = ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1

        def depth(f):
            with contextlib.ExitStack() as stack:
                stack.enter_context(torch.inference_mode())
                d = tissue_regions.predict_depth(depther, frames[f][y0:y1, x0:x1], args.device)
            full = np.full(fov.shape, np.nan, np.float32)
            full[y0:y1, x0:x1] = d
            full[~fov] = np.nan
            v = full[fov]
            full[fov] = np.argsort(np.argsort(v)) / max(len(v) - 1, 1)   # rank in the view, 0-1
            return full

        def sam2(cond, last):
            print(f"  SAM2 memory of the anchors from frame {max(cond)} to {last}")
            with contextlib.ExitStack() as stack:
                stack.enter_context(torch.inference_mode())
                if args.device.startswith("cuda"):
                    stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
                return step4.sam2_reacquire(vpred, frames, cond, last, workdir)

        extras.depth, extras.sam2 = (depth if cfg.motion == "flow" else None), sam2
        if cfg.motion == "flow" and (cfg.moving_anchors != "none" or cfg.link_soft_weights):
            small = {}                              # every frame's rank depth, at 1/4 size
            hh, ww = fov.shape

            def depth_rank(t):
                if t not in small:
                    small[t] = cv2.resize(depth(t), (ww // 4, hh // 4),
                                          interpolation=cv2.INTER_AREA).astype(np.float16)
                return cv2.resize(small[t].astype(np.float32), (ww, hh),
                                  interpolation=cv2.INTER_LINEAR)
            extras.depth_rank = depth_rank
    if extras.flow is not None and (cfg.moving_anchors != "none" or cfg.link_soft_weights):
        extras.flow.keep = 10 ** 6                  # every pair's vectors: each anchor reads them
    rows, records, refs, events = track_clip(frames, gray, present, fov, geom.radius, fps, spans,
                                             segment, track, acfg, cfg, extras)
    if workdir:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)
    samples = step4.tip_samples(n, timestamps, tips, tipq, rows, geom, fov, intervals)
    main_seg, tables = None, {}
    if cfg.rebase:                              # base views by tip time inside their grids
        choice, main_seg, tables["rebase.csv"] = choose_bases(refs, samples, geom)
        rebase(rows, records, refs, choice)
        samples = step4.tip_samples(n, timestamps, tips, tipq, rows, geom, fov, intervals)
    fp = step4.footprints(samples, intervals, main=main_seg)
    fp["coverage"] = coverage(samples, records, fp["main_segment"], geom.radius, cfg)
    tables["moved_anchors.csv"] = [{"frame": ev["frame"], "tissue": k, **v}
                                   for ev in events for k, v in (ev.get("moved") or {}).items()]
    tables["anchor_selection_confidence.csv"] = [
        {"frame": ev["frame"], "tissue": k, "chosen": k in ev["chosen"] or k in ev["kept_masks"], **v}
        for ev in events for k, v in (ev.get("confidence") or {}).items()]
    tables["link_checks.csv"] = [{k: v for k, v in c.items() if k != "T"}
                                 for r in refs for c in getattr(r, "link_checks", [])]
    write_outputs(out_dir, stem, frames, present, fov, geom, fps, rows, records, refs, events,
                  samples, fp, acfg, cfg, circle, getattr(extras, "bridge_holdout", None), tables)
    if extras.flow is not None:
        mtf.write_csv(os.path.join(out_dir, "flow_pairs.csv"), extras.flow.rows())
    if args.dump:
        write_dump(out_dir, refs, rows, records, fov.shape)
    for r in refs:
        print(f"  reference frame {r.f} ({r.event['reason']}): {', '.join(r.names)}")
    c = fp["clip"]
    print(f"{sum(1 for r in rows.values() if r['T'] is not None)}/{n} frames with a transform; "
          f"footprint of {c['frames']} tip frames ({c['seconds']:.2f} s), reference frame "
          f"{fp['reference']}")
    print("  raw  " + " ".join(f"R{k + 1} {v:.0%}" for k, v in enumerate(c["raw"])))
    print("  stab " + " ".join(f"R{k + 1} {v:.0%}" for k, v in enumerate(c["stab"])))
    print(f"Wrote {out_dir}/")


if __name__ == "__main__":
    main()
