"""Geometry for automatic SAM2 tissue prompts.

Fits the endoscopic field-of-view circle, defines the nine-region grid, and
generates positive points beyond the instrument tip and negative points on the
instrument and in other grid regions.

Pure NumPy / OpenCV: nothing here touches SAM2, so every function can be
tested without a GPU (see test_prompt_geometry.py).

Coordinates are (x, y) pixels throughout -- x is the column, y the row --
matching tool_tip.estimate_tool_tip and SAM2's point_coords. Arrays are
indexed [y, x].

Nine-region grid
    Region 1 is the central disc of radius center_ratio * R. Regions 2-9 are
    eight 45-degree sectors of the surrounding annulus, numbered clockwise.
    With sector_offset_deg = 0, region 2 spans 12:00-1:30 on a clock face (the
    upper-right sector touching 12 o'clock), 3 spans 1:30-3:00, ..., 9 spans
    10:30-12:00. A positive offset rotates every boundary clockwise.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

N_SECTORS = 8
SECTOR_DEG = 360.0 / N_SECTORS
OUTSIDE_FOV = 0


@dataclass
class PromptConfig:
    """Prompt-generation parameters.

    Distances ending in _frac are fractions of the fitted FOV radius R, so the
    same values work at any video resolution; _mult values are multiples of
    the local instrument width.
    """
    center_ratio: float = 1.0 / 3.0
    sector_offset_deg: float = 0.0

    # Shaft direction
    shaft_window_frac: float = 0.20     # tool pixels within this of the tip...
    shaft_window_width_mult: float = 4.0  # ...or this many tool widths if larger
    min_anisotropy: float = 2.0         # PCA axis ratio below this -> ambiguous
    max_global_disagreement_deg: float = 60.0

    # Positive points
    pos_offset_mults: tuple = (0.75, 1.5, 2.5)
    min_offset_frac: float = 0.03       # floor on the offset unit for thin tools
    pos_angles_deg: tuple = (0.0, -20.0, 20.0)
    pos_angles_ambiguous_deg: tuple = (0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0)
    pos_tool_margin_frac: float = 0.015
    pos_fov_margin_frac: float = 0.03
    dedupe_frac: float = 0.02

    # Tool negatives (Configuration A)
    n_tool_negatives: int = 3
    tool_neg_min_dist_mult: float = 1.5  # stay this far behind the tip
    tool_neg_quantiles: tuple = (0.15, 0.5, 0.9)

    # Sector negatives (Configuration B)
    tip_zone_frac: float = 0.25          # no negatives this close to tip/positive
    neg_tool_margin_frac: float = 0.04
    neg_fov_margin_frac: float = 0.06
    neg_boundary_margin_frac: float = 0.05
    sector_radial_fracs: tuple = (0.5, 0.35, 0.65)
    sector_dtheta_deg: tuple = (0.0, -10.0, 10.0)

    # Pixel quality
    dark_thresh: int = 35
    specular_v: int = 235
    specular_s: int = 40
    metal_s: int = 35
    metal_v: int = 90


@dataclass(frozen=True)
class FovGeometry:
    cx: float
    cy: float
    radius: float
    center_ratio: float = 1.0 / 3.0
    sector_offset_deg: float = 0.0

    @property
    def center_radius(self):
        return self.center_ratio * self.radius


@dataclass
class ShaftEstimate:
    direction: tuple        # unit (dx, dy) pointing from the shaft to the tip
    width: float            # local instrument width, px
    ambiguous: bool
    reason: str = ""


@dataclass
class PromptPoint:
    x: float
    y: float
    label: int              # 1 = positive, 0 = negative (SAM2 convention)
    kind: str               # tip_ext | tool | proposal | sector
    region: int


@dataclass
class PositiveHypothesis:
    id: str
    point: PromptPoint
    angle_deg: float        # relative to the estimated shaft direction
    offset_px: float
    flags: list = field(default_factory=list)


# --------------------------------------------------------------------------
# validation helpers


def _as_bool_2d(mask, name):
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {mask.shape}")
    return mask.astype(bool)


def _check_same_shape(shape, **masks):
    for name, m in masks.items():
        if m is not None and np.asarray(m).shape[:2] != tuple(shape[:2]):
            raise ValueError(
                f"{name} has shape {np.asarray(m).shape[:2]}, expected {shape[:2]}")


def _check_point(x, y, shape, name="point"):
    if not (np.isfinite(x) and np.isfinite(y)):
        raise ValueError(f"{name} ({x}, {y}) is not finite")
    h, w = shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError(f"{name} ({x}, {y}) is outside the {w}x{h} image")


def _disk(radius):
    r = max(1, int(round(radius)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), _disk(radius)).astype(bool)


def erode(mask, radius):
    return cv2.erode(mask.astype(np.uint8), _disk(radius)).astype(bool)


# --------------------------------------------------------------------------
# FOV circle and nine-region grid


def fit_fov_circle(fov_mask, center_ratio=1.0 / 3.0, sector_offset_deg=0.0):
    """Least-squares circle through the FOV rim.

    The image center is not assumed to be the scope center. Rim points where
    the frame edge clips the circle lie on the image border, not on the
    circle, so they are left out of the fit.
    """
    fov = _as_bool_2d(fov_mask, "fov_mask")
    if fov.sum() < 100:
        raise ValueError("fov_mask is empty")
    h, w = fov.shape

    contours, _ = cv2.findContours(
        fov.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float)
    on_border = ((pts[:, 0] <= 1) | (pts[:, 0] >= w - 2)
                 | (pts[:, 1] <= 1) | (pts[:, 1] >= h - 2))
    if (~on_border).sum() >= 20:
        pts = pts[~on_border]

    x, y = pts[:, 0], pts[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    c, *_ = np.linalg.lstsq(a, x * x + y * y, rcond=None)
    cx, cy = c[0] / 2.0, c[1] / 2.0
    radius = math.sqrt(c[2] + cx * cx + cy * cy)
    return FovGeometry(float(cx), float(cy), float(radius),
                       center_ratio, sector_offset_deg)


def clock_angle(dx, dy):
    """Degrees clockwise from 12 o'clock. Image y points down."""
    return np.degrees(np.arctan2(dx, -dy)) % 360.0


def region_of_offset(dx, dy, geom):
    """Region number (1-9) for offsets from the FOV center; vectorized."""
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)
    ang = (clock_angle(dx, dy) - geom.sector_offset_deg) % 360.0
    sector = 2 + np.minimum(np.floor(ang / SECTOR_DEG).astype(int), N_SECTORS - 1)
    return np.where(np.hypot(dx, dy) <= geom.center_radius, 1, sector)


def assign_region(x, y, fov_mask, center_ratio=1.0 / 3.0,
                  sector_offset_deg=0.0, geometry=None):
    """Region number of pixel (x, y): 1-9, or 0 if it is outside the FOV.

    Pass `geometry` (from fit_fov_circle) when calling this in a loop; without
    it the circle is refitted on every call.
    """
    fov = _as_bool_2d(fov_mask, "fov_mask")
    _check_point(x, y, fov.shape)
    h, w = fov.shape
    if not fov[min(int(round(y)), h - 1), min(int(round(x)), w - 1)]:
        return OUTSIDE_FOV
    geom = geometry or fit_fov_circle(fov, center_ratio, sector_offset_deg)
    return int(region_of_offset(x - geom.cx, y - geom.cy, geom))


def region_map(fov_mask, geom):
    """HxW int array of region numbers, 0 outside the FOV."""
    fov = _as_bool_2d(fov_mask, "fov_mask")
    yy, xx = np.mgrid[:fov.shape[0], :fov.shape[1]]
    regions = region_of_offset(xx - geom.cx, yy - geom.cy, geom).astype(np.int8)
    regions[~fov] = OUTSIDE_FOV
    return regions


def distance_to_region_boundary(x, y, geom):
    """Pixel distance from (x, y) to the nearest internal grid boundary.

    Measures distance to the central circle and to the two radial sector
    edges; distance to the FOV rim is checked separately by the callers.
    """
    dx, dy = x - geom.cx, y - geom.cy
    r = math.hypot(dx, dy)
    if r <= geom.center_radius:
        return geom.center_radius - r
    ang = (float(clock_angle(dx, dy)) - geom.sector_offset_deg) % SECTOR_DEG
    lateral = r * math.sin(math.radians(min(ang, SECTOR_DEG - ang)))
    return min(lateral, r - geom.center_radius)


def region_anchor(region, geom, radial_frac=0.5, dtheta_deg=0.0):
    """A point well inside `region`.

    For sectors: on the bisector (rotated by dtheta_deg), radial_frac of the
    way from the central circle to the rim. For region 1: radial_frac *
    center_radius from the FOV center in clock direction dtheta_deg.
    """
    if region == 1:
        theta = math.radians(dtheta_deg)
        rho = radial_frac * geom.center_radius
        return geom.cx + rho * math.sin(theta), geom.cy - rho * math.cos(theta)
    if not 2 <= region <= 9:
        raise ValueError(f"region must be 1-9, got {region}")
    theta = math.radians(geom.sector_offset_deg + SECTOR_DEG * (region - 2)
                         + SECTOR_DEG / 2 + dtheta_deg)
    rho = geom.center_radius + radial_frac * (geom.radius - geom.center_radius)
    return geom.cx + rho * math.sin(theta), geom.cy - rho * math.cos(theta)


# --------------------------------------------------------------------------
# pixel quality


def pixel_quality_masks(frame_bgr, fov_mask, cfg):
    """Masks of pixels a prompt should avoid or be flagged on.

    dark: near-black (scope border, deep shadow).
    specular: saturated white highlights, dilated so points avoid their halo.
    metal_like: grey, unsaturated, reasonably bright -- a crude cue for
        instrument surfaces the SAM3 mask missed. Pale bone can also match,
        so this is used for flags only, never to reject.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"frame must be HxWx3 BGR, got {frame_bgr.shape}")
    _check_same_shape(frame_bgr.shape, fov_mask=fov_mask)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    fov = fov_mask.astype(bool)
    dark = (gray < cfg.dark_thresh) & fov
    specular = dilate((v >= cfg.specular_v) & (s <= cfg.specular_s), 5) & fov
    metal = (s <= cfg.metal_s) & (v >= cfg.metal_v) & fov
    # Speckle is noise, not surface: keep only metal-like areas of some size.
    metal = cv2.morphologyEx(metal.astype(np.uint8), cv2.MORPH_OPEN,
                             _disk(3)).astype(bool)
    return {"dark": dark, "specular": specular, "metal_like": metal}


# --------------------------------------------------------------------------
# instrument shaft


def _tool_component(tool_mask, tip):
    """The connected component of the tool mask containing (or nearest) the tip."""
    n, labels = cv2.connectedComponents(tool_mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    tx, ty = int(round(tip[0])), int(round(tip[1]))
    lab = labels[ty, tx]
    if lab == 0:
        _, (iy, ix) = distance_transform_edt(labels == 0, return_indices=True)
        lab = labels[iy[ty, tx], ix[ty, tx]]
    return labels == lab


def estimate_shaft(tool_mask, tip, geom, cfg=None):
    """Distal shaft direction and width from the tool mask near the tip.

    The direction is the principal axis of the tool pixels within
    shaft_window_frac * R of the tip, oriented from their centroid towards
    the tip -- i.e. distally, away from the instrument entry. It is marked
    ambiguous when that pixel cloud is not elongated, or when it disagrees
    with the coarse centroid-to-tip direction of the whole instrument (a
    bent or partially segmented tool).

    Returns ShaftEstimate, or None if there is not enough mask near the tip.
    """
    cfg = cfg or PromptConfig()
    tool = _as_bool_2d(tool_mask, "tool_mask")
    _check_point(tip[0], tip[1], tool.shape, "tip")
    comp = _tool_component(tool, tip)
    if comp is None:
        return None

    tx, ty = float(tip[0]), float(tip[1])
    ys, xs = np.nonzero(comp)
    dist = np.hypot(xs - tx, ys - ty)
    dt = distance_transform_edt(comp)
    skel = skeletonize(comp)
    sk_y, sk_x = np.nonzero(skel)
    sk_d = np.hypot(sk_x - tx, sk_y - ty)

    def local_width(radius):
        sel = sk_d <= radius
        vals = dt[sk_y[sel], sk_x[sel]] if sel.any() else dt[ys[dist <= radius], xs[dist <= radius]]
        return 2.0 * float(np.median(vals)) if len(vals) else 0.0

    # A window of fixed size sees only a blob on a wide instrument, so it
    # grows to several tool widths: the axis is then measured on a segment
    # that is clearly longer than it is wide.
    window = cfg.shaft_window_frac * geom.radius
    window = max(window, cfg.shaft_window_width_mult * local_width(window))
    near = dist <= window
    if near.sum() < 30:
        return None

    pts = np.column_stack([xs[near], ys[near]]).astype(float)
    mean = pts.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((pts - mean).T))
    axis = evecs[:, 1]
    anisotropy = math.sqrt(evals[1] / max(evals[0], 1e-6))

    to_tip = np.array([tx, ty]) - mean
    if np.dot(axis, to_tip) < 0:
        axis = -axis
    orient_known = np.linalg.norm(to_tip) >= 2.0

    whole = np.array([tx, ty]) - np.array([xs.mean(), ys.mean()])
    if np.linalg.norm(whole) > 1e-6:
        whole = whole / np.linalg.norm(whole)
        disagree = math.degrees(math.acos(float(np.clip(np.dot(axis, whole), -1, 1))))
    else:
        disagree = 180.0

    width = local_width(window)

    reasons = []
    if anisotropy < cfg.min_anisotropy:
        reasons.append(f"anisotropy {anisotropy:.1f} < {cfg.min_anisotropy}")
    if disagree > cfg.max_global_disagreement_deg:
        reasons.append(f"local/global axes differ by {disagree:.0f} deg")
    if not orient_known:
        reasons.append("tip sits on the local centroid; orientation unknown")

    return ShaftEstimate(
        direction=(float(axis[0]), float(axis[1])),
        width=max(width, 1.0),
        ambiguous=bool(reasons),
        reason="; ".join(reasons),
    )


def _rotate(vec, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c


# --------------------------------------------------------------------------
# positive points


def generate_positive_points(tool_mask, tip, fov_mask, geom, shaft, quality,
                             cfg=None):
    """Candidate tissue points just beyond the instrument tip.

    Points are laid out along the distal shaft direction (and a fan around it,
    wider when the direction is ambiguous) at several offsets scaled to the
    tool width. Each candidate must be inside the FOV (with a margin), off
    the tool mask (with a margin), and not on a dark or specular pixel.

    Returns (accepted: list[PositiveHypothesis], rejected: list[dict]).
    Never substitutes a fallback point: an empty list means no valid
    candidate exists.
    """
    cfg = cfg or PromptConfig()
    tool = _as_bool_2d(tool_mask, "tool_mask")
    fov = _as_bool_2d(fov_mask, "fov_mask")
    _check_same_shape(tool.shape, fov_mask=fov)
    if shaft is None:
        return [], [{"reason": "no shaft estimate"}]

    h, w = tool.shape
    fov_safe = erode(fov, cfg.pos_fov_margin_frac * geom.radius)
    tool_keepout = dilate(tool, max(cfg.pos_tool_margin_frac * geom.radius,
                                    0.25 * shaft.width))
    unit = max(shaft.width, cfg.min_offset_frac * geom.radius)
    angles = (cfg.pos_angles_ambiguous_deg if shaft.ambiguous
              else cfg.pos_angles_deg)
    min_sep = cfg.dedupe_frac * geom.radius

    accepted, rejected = [], []
    for angle in angles:
        d = _rotate(shaft.direction, angle)
        for mult in cfg.pos_offset_mults:
            off = mult * unit
            x = tip[0] + d[0] * off
            y = tip[1] + d[1] * off
            info = {"x": x, "y": y, "angle_deg": angle, "offset_px": off}
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < w and 0 <= yi < h):
                rejected.append({**info, "reason": "outside image"})
                continue
            if not fov_safe[yi, xi]:
                rejected.append({**info, "reason": "outside FOV margin"})
                continue
            if tool_keepout[yi, xi]:
                rejected.append({**info, "reason": "on/near tool mask"})
                continue
            if quality["dark"][yi, xi]:
                rejected.append({**info, "reason": "dark pixel"})
                continue
            if quality["specular"][yi, xi]:
                rejected.append({**info, "reason": "specular highlight"})
                continue
            if any(math.hypot(x - a.point.x, y - a.point.y) < min_sep
                   for a in accepted):
                rejected.append({**info, "reason": "duplicate"})
                continue
            flags = ["metal_like_pixel"] if quality["metal_like"][yi, xi] else []
            region = region_of_offset(x - geom.cx, y - geom.cy, geom)
            accepted.append(PositiveHypothesis(
                id=f"p{len(accepted)}",
                point=PromptPoint(x, y, 1, "tip_ext", int(region)),
                angle_deg=angle, offset_px=off, flags=flags))
    return accepted, rejected


# --------------------------------------------------------------------------
# negative points


def tool_negative_points(tool_mask, tip, shaft, geom, cfg=None):
    """Negatives on the instrument's own centerline, behind the tip.

    Taken on the skeleton (well inside the mask) at spread-out distances from
    the tip, never closer than tool_neg_min_dist_mult tool widths, since the
    tool/tissue boundary right at the tip is where the target begins.
    """
    cfg = cfg or PromptConfig()
    tool = _as_bool_2d(tool_mask, "tool_mask")
    comp = _tool_component(tool, tip)
    if comp is None or shaft is None:
        return []
    dt = distance_transform_edt(comp)
    cand = skeletonize(comp) & (dt >= max(2.0, 0.25 * shaft.width))
    ys, xs = np.nonzero(cand)
    if len(xs) == 0:
        ys, xs = np.nonzero(dt >= 2.0)
    if len(xs) == 0:
        return []
    d = np.hypot(xs - tip[0], ys - tip[1])
    keep = d >= cfg.tool_neg_min_dist_mult * shaft.width
    if not keep.any():
        return []
    xs, ys, d = xs[keep], ys[keep], d[keep]

    points, used = [], set()
    targets = np.quantile(d, cfg.tool_neg_quantiles[:cfg.n_tool_negatives])
    for t in targets:
        i = int(np.argmin(np.abs(d - t)))
        if i in used:
            continue
        used.add(i)
        region = region_of_offset(xs[i] - geom.cx, ys[i] - geom.cy, geom)
        points.append(PromptPoint(float(xs[i]), float(ys[i]), 0, "tool", int(region)))
    return points


def sector_negative_points(positive, tip, tool_mask, fov_mask, geom, quality,
                           cfg=None):
    """Configuration B negatives: one point well inside each other region.

    Regions holding the positive point or the tip are left out. Each other
    region gets the first point, from a small search around its anchor, that
    is inside the FOV margin, off the tool (with margin), outside the tip /
    positive safety zone, away from grid boundaries, and not dark or specular.

    Returns (points ordered farthest-first from the positive, skipped: list
    of (region, reason)). Farthest-first lets callers add negatives
    progressively, starting with the least likely to be target anatomy.
    """
    cfg = cfg or PromptConfig()
    tool = _as_bool_2d(tool_mask, "tool_mask")
    fov = _as_bool_2d(fov_mask, "fov_mask")
    _check_same_shape(tool.shape, fov_mask=fov)
    h, w = tool.shape

    fov_safe = erode(fov, cfg.neg_fov_margin_frac * geom.radius)
    tool_keepout = dilate(tool, cfg.neg_tool_margin_frac * geom.radius)
    zone = cfg.tip_zone_frac * geom.radius
    margin = cfg.neg_boundary_margin_frac * geom.radius
    excluded = {positive.region,
                int(region_of_offset(tip[0] - geom.cx, tip[1] - geom.cy, geom))}

    points, skipped = [], []
    for region in range(1, 10):
        if region in excluded:
            skipped.append((region, "contains positive/tip"))
            continue
        if region == 1:
            trials = [(0.0, 0.0)] + [(0.5, a) for a in range(0, 360, 90)]
        else:
            trials = [(rf, dth) for rf in cfg.sector_radial_fracs
                      for dth in cfg.sector_dtheta_deg]
        reason = "no trial point"
        for rf, dth in trials:
            x, y = region_anchor(region, geom, rf, dth)
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < w and 0 <= yi < h) or not fov_safe[yi, xi]:
                reason = "outside FOV margin"
                continue
            if tool_keepout[yi, xi]:
                reason = "on/near tool"
                continue
            if (math.hypot(x - tip[0], y - tip[1]) < zone
                    or math.hypot(x - positive.x, y - positive.y) < zone):
                reason = "inside tip/positive safety zone"
                continue
            if distance_to_region_boundary(x, y, geom) < margin:
                reason = "too close to a grid boundary"
                continue
            if quality["dark"][yi, xi] or quality["specular"][yi, xi]:
                reason = "dark/specular"
                continue
            if region_of_offset(x - geom.cx, y - geom.cy, geom) != region:
                reason = "anchor left its region"
                continue
            points.append(PromptPoint(x, y, 0, "sector", region))
            break
        else:
            skipped.append((region, reason))

    points.sort(key=lambda p: -math.hypot(p.x - positive.x, p.y - positive.y))
    return points, skipped
