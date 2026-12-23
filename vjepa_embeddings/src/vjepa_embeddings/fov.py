"""Field of view for direct video input: circle/crop estimate and the legacy FOV mask.

The endoscope image is a bright disc on a black surround. `estimate_fov_circle` fits
that disc from many frames and centres the square crop (rows 0:side, as in every
legacy masks run) on it. `fov_from_video` is the 18-frame rule that produced the
existing legacy caches' fov_mask.npy (tissue_segmentation prepare.write_fov), applied
through the unchanged tokens.fov_mask_from_frames.
"""
import json
from pathlib import Path
import cv2
import numpy as np
from .constants import GRID
from .tokens import fov_mask_from_frames

LIT_THRESH = 20          # same grey threshold as fov_mask_from_frames
LIT_FRAC = 0.5


def _frames(path, n, margin=0.02):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or total <= 0:
        raise OSError(f"Cannot open {path}")
    picks = np.linspace(margin * total, (1 - margin) * (total - 1), n).astype(int)
    out = []
    for fi in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, f = cap.read()
        if ok:
            out.append((int(fi), f))
    cap.release()
    if not out:
        raise OSError(f"No decodable frames in {path}")
    return out


def fit_circle(x, y):
    """Algebraic (Kasa) least-squares circle, refit after dropping 3-MAD outliers."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.ones(len(x), bool)
    for _ in range(3):
        A = np.c_[2 * x[keep], 2 * y[keep], np.ones(keep.sum())]
        b = x[keep] ** 2 + y[keep] ** 2
        cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
        r = np.sqrt(c + cx * cx + cy * cy)
        res = np.hypot(x - cx, y - cy) - r
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-9
        new = np.abs(res) <= 3 * 1.4826 * mad + 1.0
        if (new == keep).all():
            break
        keep = new
    return float(cx), float(cy), float(r), res[keep], int(keep.sum())


def estimate_fov_circle(path, side=1080, n=60):
    """-> dict(cx, cy, r, crop_x0, crop_side, ...), plus the mean frame and lit map."""
    frames = _frames(path, n)
    H, W = frames[0][1].shape[:2]
    if side > H or side > W:
        raise ValueError(f"crop side {side} exceeds frame {W}x{H}")
    lit = np.mean([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > LIT_THRESH for _, f in frames], axis=0)
    alive = (lit > LIT_FRAC).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    alive = cv2.morphologyEx(cv2.morphologyEx(alive, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(alive)
    if nlab < 2:
        raise ValueError("No lit field of view found")
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    disc = (lab == big).astype(np.uint8)
    cnt = max(cv2.findContours(disc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
              key=cv2.contourArea)[:, 0]
    # Points on the image border are where the frame cuts the circle, not its edge.
    inner = (cnt[:, 0] > 2) & (cnt[:, 0] < W - 3) & (cnt[:, 1] > 2) & (cnt[:, 1] < H - 3)
    if inner.sum() < 50:
        raise ValueError("Too few circle edge points to fit the field of view")
    cx, cy, r, res, n_used = fit_circle(cnt[inner, 0], cnt[inner, 1])
    x0 = int(np.clip(round(cx - side / 2), 0, W - side))
    est = dict(method="lit-fraction disc (grey>20 in >50% of frames), Kasa circle fit "
                      "to non-border contour points, square crop rows 0:side centred on cx",
               video=str(Path(path).resolve()), frame_size=[W, H], n_frames_sampled=len(frames),
               sampled_frames=[fi for fi, _ in frames],
               cx=cx, cy=cy, r=r, fit_points=n_used,
               fit_residual_rms=float(np.sqrt(np.mean(res ** 2))),
               fit_residual_max=float(np.abs(res).max()),
               disc_area_px=int(disc.sum()), crop_x0=x0, crop_side=int(side),
               fov_cx_720p=cx * 1280 / W)
    mean = np.mean([f.astype(np.float32) for _, f in frames], axis=0).astype(np.uint8)
    return est, mean, lit


def draw_fov_estimate(est, mean, dead, out_png):
    """Mean frame with the fitted circle, the crop square and dead FOV token cells."""
    img = mean.copy()
    x0, side = est["crop_x0"], est["crop_side"]
    cell = side / GRID
    over = img.copy()
    for gy, gx in zip(*np.nonzero(dead)):
        a, b = int(round(gy * cell)), int(round(gx * cell)) + x0
        cv2.rectangle(over, (b, a), (int(b + cell), int(a + cell)), (0, 0, 255), -1)
    img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
    cv2.circle(img, (int(round(est["cx"])), int(round(est["cy"]))), int(round(est["r"])),
               (0, 255, 0), 3)
    cv2.drawMarker(img, (int(round(est["cx"])), int(round(est["cy"]))), (0, 255, 0),
                   cv2.MARKER_CROSS, 40, 3)
    cv2.rectangle(img, (x0, 0), (x0 + side - 1, side - 1), (0, 255, 255), 3)
    txt = (f"circle cx={est['cx']:.1f} cy={est['cy']:.1f} r={est['r']:.1f}  "
           f"crop x0={x0} side={side}  dead cells={int(dead.sum())}/{GRID * GRID}")
    cv2.putText(img, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.imwrite(str(out_png), img)


def fov_from_video(path, x0, side, n=18):
    """Legacy single-video FOV: n frames evenly inside the video, square crop, grey."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    grays = []
    for fi in np.linspace(0, total - 1, n + 2)[1:-1].astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, f = cap.read()
        if ok:
            grays.append(cv2.cvtColor(f[0:side, x0:x0 + side], cv2.COLOR_BGR2GRAY))
    cap.release()
    if not grays:
        raise ValueError("No FOV reference frames")
    return fov_mask_from_frames(grays)[0]


def write_estimate(out_dir, est, mean, dead):
    out_dir = Path(out_dir)
    (out_dir / "fov_estimate.json").write_text(json.dumps(est, indent=1) + "\n")
    draw_fov_estimate(est, mean, dead, out_dir / "fov_estimate.png")
