"""
Geometry and token masking for the V-JEPA embedding stage.

Every token-index formula lives here and nowhere else. No models are imported, so all
of it is unit-testable on CPU.

Coordinate chain
----------------
The SAM masks are already the square endoscopic crop (x0=367, side=1080 for case_e).
V-JEPA sees that square resized to 384, giving a 24x24 patch grid, and 1080/24 = 45
exactly -- one token is a clean 45x45 native block.

Token index, matching PatchEmbed3D's Conv3d -> flatten(2) row-major ravel over
(T', H', W') and confirmed against the encoder's RoPE separate_positions():

    idx = t * (GRID*GRID) + y * GRID + x
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .constants import (IMG, PATCH, GRID, TOKENS_PER_FRAME, TUBELET,
                         NUM_FRAMES, T_PRIME, N_TOKENS, K_T_MIN)

TAU_S_DEFAULT = 0.05
TAU_LADDER = (0.15, 0.30, 0.50)
RHO_MIN = 0.25
K_MIN = 64                       # absolute floor for pooling stability
DILATE_FRAC = 0.01               # 11px at side=1080


def tyx_to_index(t, y, x) -> int:
    """The one canonical index formula."""
    return t * TOKENS_PER_FRAME + y * GRID + x


def index_to_tyx(idx: int):
    t, rem = divmod(int(idx), TOKENS_PER_FRAME)
    y, x = divmod(rem, GRID)
    return t, y, x


def dilate(masks: np.ndarray, side: int, frac: float = DILATE_FRAC) -> np.ndarray:
    """Grow native-resolution masks by a disk, sized to SAM's under-segmentation of
    thin shafts and specular highlights -- not to any attention radius (attention is
    global, so only pre-encoder dropping bounds leakage)."""
    r = int(round(frac * side))
    if r <= 0:
        return masks
    import cv2
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    disk = (yy * yy + xx * xx) <= r * r
    return np.stack([cv2.dilate(m.astype(np.uint8), disk.astype(np.uint8),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
                     for m in masks])


def coverage_from_masks(masks, device="cpu") -> torch.Tensor:
    """[M, side, side] bool -> [M, GRID, GRID] fractional coverage in [0,1].

    Pooled STRAIGHT to the token grid, not via the 384 image: 1080/384 = 2.8125, whose
    adaptive_avg_pool2d bin edges do not align and add ~1e-3 error. Direct pooling is
    exact to float precision. Only the RGB needs the 384 step.
    """
    if isinstance(masks, np.ndarray):
        masks = torch.from_numpy(np.ascontiguousarray(masks))
    m = masks.to(device=device, dtype=torch.float32)
    if m.ndim == 2:
        m = m[None]
    if m.ndim != 3:
        raise ValueError(f"expected [M,H,W], got {tuple(m.shape)}")
    if m.shape[-1] != m.shape[-2]:
        raise ValueError(f"expected a square crop, got {tuple(m.shape[-2:])}")
    return F.adaptive_avg_pool2d(m[:, None], (GRID, GRID)).squeeze(1).clamp_(0, 1)


def fov_mask_from_frames(gray_frames, thresh: int = 20, lit_frac: float = 0.5):
    """Static per-video mask of the constant-black surround.

    The circular FOV inscribed in a square leaves the corners (and here the bottom two
    token rows) permanently black. Measured on case_e: 25.6% of the square, 124/576
    token cells >95% black. Those cells are identical in every clip, so they inject a
    shared constant that compresses cosine range between clips.

    Returns (dead[GRID,GRID] bool, lit_fraction[GRID,GRID] float).
    """
    a = np.stack([(g > thresh) for g in gray_frames]).astype(np.float32)
    alive = a.mean(0) > lit_frac
    cov = coverage_from_masks(alive[None].astype(bool))[0]
    return (cov < 0.05).numpy(), cov.numpy()


def tubelet_coverage(cov: torch.Tensor) -> torch.Tensor:
    """[M,GRID,GRID] per frame -> [M//2,GRID,GRID] per tubelet, by UNION (max).

    Conv3d(k=(2,16,16)) mixes both frames into one token, so a mean would let a tool
    visible in only one of the two slip under the threshold.
    """
    m = cov.shape[0]
    if m % TUBELET != 0:
        raise ValueError(f"frame count {m} must be divisible by {TUBELET}")
    return torch.maximum(cov[0::2], cov[1::2])


def keep_indices(cov_tube: torch.Tensor, tau_s: float = TAU_S_DEFAULT) -> torch.Tensor:
    """Per-tubelet coverage -> ascending int64 keep-indices for the encoder's masks=."""
    if cov_tube.ndim != 3 or cov_tube.shape[1:] != (GRID, GRID):
        raise ValueError(f"expected [T',{GRID},{GRID}], got {tuple(cov_tube.shape)}")
    return torch.nonzero((cov_tube <= tau_s).reshape(-1), as_tuple=False).squeeze(-1)


def guard_keep_fraction(cov_tube, tau_s=TAU_S_DEFAULT, rho_min=RHO_MIN,
                        ladder=TAU_LADDER):
    """Keep-indices, relaxing tau_s if too little survives.

    n_relaxations is the number of ladder STEPS TAKEN (0 = the requested tau was
    enough). If no rung satisfies the floor, report the last rung and mark invalid
    rather than pooling noise.
    """
    n_total = int(cov_tube.numel())
    rungs = (tau_s, *ladder)
    n_relax, tau = len(rungs) - 1, rungs[-1]
    keep = keep_indices(cov_tube, tau)
    for i, t in enumerate(rungs):
        k = keep_indices(cov_tube, t)
        if k.numel() / n_total >= rho_min and k.numel() >= K_MIN:
            n_relax, tau, keep = i, t, k
            break
    rho = keep.numel() / n_total
    k_t = (torch.bincount(keep // TOKENS_PER_FRAME, minlength=cov_tube.shape[0])
           if keep.numel() else torch.zeros(cov_tube.shape[0], dtype=torch.long))
    return {"keep": keep, "tau_used": tau, "rho": rho, "n_relaxations": n_relax,
            "valid": bool(rho >= rho_min and keep.numel() >= K_MIN), "k_t": k_t}


def sample_indices(n_frames: int, src_fps: float, tgt_fps: float = 4.0):
    """Frame indices at tgt_fps, reflect-padded to NUM_FRAMES.

    Reflect-pad, never black-pad: black frames produce real tokens that pollute the
    mean. Returns (idx[64], real[64] bool) where real marks non-padded positions.
    """
    step = src_fps / tgt_fps
    n = max(1, int(np.floor(n_frames / step)))
    idx = [min(n_frames - 1, int(round(k * step))) for k in range(n)]
    real = [True] * len(idx)
    if len(idx) < NUM_FRAMES:
        pad = NUM_FRAMES - len(idx)
        refl = np.pad(np.arange(len(idx)), (0, pad), mode="reflect") if len(idx) > 1 \
            else np.zeros(NUM_FRAMES, dtype=int)
        idx = [idx[i] for i in refl[:NUM_FRAMES]]
        real = [i < n for i in range(NUM_FRAMES)]
    return idx[:NUM_FRAMES], np.array(real[:NUM_FRAMES], dtype=bool)


def sample_windows(n_frames: int, src_fps: float, tgt_fps: float = 4.0):
    """Tile the WHOLE clip into consecutive NUM_FRAMES windows at tgt_fps.

    `sample_indices` keeps only the first NUM_FRAMES samples, which silently threw
    away everything past 16 s -- 55 of the 355 clips here, the worst keeping 29% of
    itself. Long clips are the ones most likely to span an anatomy change, so
    truncating them guts exactly the signal the grouping depends on.

    Windows tile without overlap, so concatenating their trajectories yields one
    contiguous 2 Hz sequence and the dynamic half's lambda-lag stays meaningful
    across the joins. Only the final window is reflect-padded, and its pad
    positions come back marked not-real so they can be excluded from pooling.

    Returns [(idx[64], real[64] bool), ...], always at least one window.
    """
    step = src_fps / tgt_fps
    n = max(1, int(np.floor(n_frames / step)))
    full = [min(n_frames - 1, int(round(k * step))) for k in range(n)]
    out = []
    for s in range(0, max(1, n), NUM_FRAMES):
        chunk = full[s:s + NUM_FRAMES]
        if not chunk:
            break
        if len(chunk) < NUM_FRAMES:
            pad = NUM_FRAMES - len(chunk)
            refl = np.pad(np.arange(len(chunk)), (0, pad), mode="reflect") \
                if len(chunk) > 1 else np.zeros(NUM_FRAMES, dtype=int)
            real = np.arange(NUM_FRAMES) < len(chunk)
            chunk = [chunk[i] for i in refl[:NUM_FRAMES]]
        else:
            real = np.ones(NUM_FRAMES, dtype=bool)
        out.append((chunk, real))
    return out


def timestep_valid(real_frames: np.ndarray, k_t, k_min: int = K_T_MIN) -> np.ndarray:
    """A timestep is usable if BOTH its frames are real and enough tokens survived."""
    both_real = real_frames[0::2] & real_frames[1::2]
    kt = k_t.numpy() if hasattr(k_t, "numpy") else np.asarray(k_t)
    return both_real & (kt >= k_min)
