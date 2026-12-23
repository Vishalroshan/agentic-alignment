"""Frozen RBF-MMD numerics, unchanged from legacy pipeline."""
import numpy as np
from .constants import FPS, GRID_SECONDS
# ---------------------------------------------------------- DENSE CANDIDATE GRID
def dense_candidates(clips, grid_s=GRID_SECONDS):
    """Fixed 2 s grid anchored to the processed video's own start. No GT involved."""
    t_end = clips[-1]["end_s"]
    edges = np.arange(0.0, t_end + grid_s, grid_s)
    edges[-1] = min(edges[-1], t_end)
    out = []
    for i in range(len(edges) - 1):
        a, b = float(edges[i]), float(edges[i + 1])
        if b - a <= 1e-6:
            continue
        out.append({"microclip_index": len(out), "start_time": a, "end_time": b,
                    "duration": b - a, "start_frame": int(round(a * FPS)),
                    "end_frame": int(round(b * FPS)) - 1})
    return out


def pool_grid(mc, t, X):
    """Mean trajectory vector inside each grid cell; NaN row where unsupported."""
    Z = np.full((len(mc), X.shape[1]), np.nan)
    n = np.zeros(len(mc), int)
    for i, m in enumerate(mc):
        sel = (t >= m["start_time"]) & (t < m["end_time"])
        n[i] = int(sel.sum())
        if sel.any():
            Z[i] = X[sel].mean(0)
    return Z, n


def prep_mat(Z, center=False):
    """L2-normalise pooled rows; V marks rows with full support."""
    V = ~np.isnan(Z).any(1)
    W = Z.copy()
    if center and V.any():
        W[V] = W[V] - W[V].mean(0, keepdims=True)
    W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)
    return W, V


# ------------------------------------------------------ DISTRIBUTIONAL DISTANCE
def sq_dists(A, B):
    """Squared Euclidean distances, clamped at zero."""
    return np.maximum(((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :]
                       - 2 * A @ B.T), 0.0)


def case_sigma(X, multiplier):
    """(median pairwise distance, sigma) from a deterministic subsample of <=2000."""
    sub = X[:: max(1, len(X) // 2000)][:2000]
    d = np.sqrt(sq_dists(sub, sub))[np.triu_indices(len(sub), 1)]
    med = float(np.median(d))
    return med, multiplier * med


def rbf_mmd(L, R, sigma):
    """Biased squared MMD with the Gaussian kernel, diagonal INCLUDED.

    This is the estimator that produced the reported rbf_0.5x numbers. Do not switch
    to the unbiased form.
    """
    g = 1.0 / (2.0 * sigma * sigma)
    return float(np.exp(-g * sq_dists(L, L)).mean()
                 + np.exp(-g * sq_dists(R, R)).mean()
                 - 2 * np.exp(-g * sq_dists(L, R)).mean())


def nms(bt, s, radius):
    """Greedy temporal NMS, returning kept indices in descending score order.

    The comparison is `abs(dt) < radius` -> suppress, i.e. radius is the TOTAL
    separation between retained peaks, not a +-radius exclusion zone.
    """
    order = np.argsort(-np.where(np.isnan(s), -np.inf, s))
    keep, taken = [], []
    for i in order:
        if np.isnan(s[i]):
            continue
        if any(abs(bt[i] - x) < radius for x in taken):
            continue
        keep.append(int(i))
        taken.append(float(bt[i]))
    return keep
