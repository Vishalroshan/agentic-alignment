"""Reusable image-plane registration extracted unchanged from the flow experiment.

Transforms map previous-frame pixels into current-frame pixels. Affine motion
is an image-plane approximation; it does not resolve 3D parallax or camera pose.
Config retains legacy flow-scoring fields for compatibility with old callers.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Config:
    # Pixel distances assume ~720-pixel image height. Scale for other sizes.
    analysis_height: float = 720.0
    near_inner: float = 8.0
    near_outer: float = 55.0
    ref_inner: float = 85.0
    ref_outer: float = 155.0
    background_inner: float = 75.0
    min_near: int = 35
    min_reference: int = 100
    min_features: int = 20
    min_inliers: int = 12
    min_inlier_ratio: float = 0.45
    min_background_valid: int = 300
    fb_error_limit: float = 2.5
    ransac_reproj_threshold: float = 3.0
    # Selection parameters; exploratory, not tuned using ground truth.
    event_percentile: float = 75.0
    event_spacing_s: float = 0.8
    frame_selection_radius_s: float = 0.5
    max_candidates: int = 6



def _circle_region(xx, yy, x, y, inner, outer):
    d2 = (xx - x) ** 2 + (yy - y) ** 2
    return (d2 >= inner ** 2) & (d2 <= outer ** 2)



def _safe_masks(mask_prev, mask_curr, fov_mask):
    # Both masks should be in original frame coordinates.
    exclude_tool = cv2.dilate(
        (mask_prev.astype(bool) | mask_curr.astype(bool)).astype(np.uint8),
        np.ones((7, 7), np.uint8),
    ).astype(bool)
    fov = cv2.erode(fov_mask.astype(np.uint8),
                    np.ones((9, 9), np.uint8)).astype(bool)
    return fov & ~exclude_tool



def _estimate_affine(gray0, gray1, background, config):
    """Robust image-plane motion from tissue feature correspondences.

    Returns (2x3 matrix, quality dict, failure string). Motion maps pixel
    coordinates from frame t-1 to frame t. Cannot correct 3D parallax.
    """
    quality = dict(features=0, tracked=0, inliers=0,
                   inlier_ratio=np.nan, reproj_error=np.nan)

    pts = cv2.goodFeaturesToTrack(
        gray0, maxCorners=550, qualityLevel=0.01, minDistance=7,
        mask=(background * 255).astype(np.uint8), blockSize=7,
    )
    if pts is None or len(pts) < config.min_features:
        quality['features'] = 0 if pts is None else len(pts)
        return None, quality, 'insufficient_features'
    quality['features'] = len(pts)

    lk = dict(winSize=(25, 25), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    pts1, ok1, _ = cv2.calcOpticalFlowPyrLK(gray0, gray1, pts, None, **lk)
    if pts1 is None:
        return None, quality, 'optical_flow_failed'
    pts_back, ok_back, _ = cv2.calcOpticalFlowPyrLK(
        gray1, gray0, pts1, None, **lk)
    if pts_back is None:
        return None, quality, 'optical_flow_failed'

    orig = pts.reshape(-1, 2)
    dest = pts1.reshape(-1, 2)
    backward = pts_back.reshape(-1, 2)
    h, w = gray0.shape
    xy = np.rint(dest).astype(np.int32)
    in_img = ((xy[:, 0] >= 0) & (xy[:, 0] < w) &
              (xy[:, 1] >= 0) & (xy[:, 1] < h))
    # Exclude points that land on tool/invalid FOV region in the next frame.
    in_background = np.zeros(len(pts), dtype=bool)
    in_background[in_img] = background[xy[in_img, 1], xy[in_img, 0]]
    fb_err = np.linalg.norm(backward - orig, axis=1)
    good = ((ok1.reshape(-1) != 0) & (ok_back.reshape(-1) != 0) &
            in_background & np.isfinite(fb_err) &
            (fb_err <= config.fb_error_limit))
    orig = orig[good]
    dest = dest[good]
    quality['tracked'] = len(orig)
    if len(orig) < config.min_features:
        return None, quality, 'insufficient_tracked_features'

    # Full affine: translation, rotation, scale and image-plane shear.
    # This is still an approximation to viewpoint change in 3D anatomy.
    M, ransac_inliers = cv2.estimateAffine2D(
        orig, dest, method=cv2.RANSAC,
        ransacReprojThreshold=config.ransac_reproj_threshold,
        maxIters=2000, confidence=0.99, refineIters=10,
    )
    if M is None or ransac_inliers is None or not np.isfinite(M).all():
        return None, quality, 'affine_fit_failed'
    keep = ransac_inliers.ravel().astype(bool)
    n_inliers = int(keep.sum())
    ratio = float(keep.mean())
    quality['inliers'] = n_inliers
    quality['inlier_ratio'] = ratio
    pred = cv2.transform(orig[keep][None].astype(np.float32), M)[0]
    quality['reproj_error'] = float(np.median(
        np.linalg.norm(pred - dest[keep], axis=1))) if n_inliers else np.nan
    if n_inliers < config.min_inliers or ratio < config.min_inlier_ratio:
        return None, quality, 'low_registration_confidence'
    return M, quality, ''


# Public names for new callers; private spellings preserve old imports.
circle_region = _circle_region
safe_background_mask = _safe_masks
estimate_affine = _estimate_affine
