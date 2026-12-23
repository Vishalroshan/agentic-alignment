"""Boundary matching metrics. Inputs are plain arrays of seconds; no I/O."""
import numpy as np
from scipy.optimize import linear_sum_assignment

TOLERANCES = (1.0, 3.0, 5.0, 10.0)


def match(pred, true, tol):
    """Optimal one-to-one matching of predictions to GT within tol -> [(i_pred, j_true, dist)]."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    if not len(pred) or not len(true):
        return []
    d = np.abs(pred[:, None] - true[None, :])
    cost = np.where(d <= tol, d, 1e9)
    ri, cj = linear_sum_assignment(cost)
    return [(int(i), int(j), float(d[i, j])) for i, j in zip(ri, cj) if cost[i, j] < 1e9]


def recall(pred, true, tol):
    return len(match(pred, true, tol)) / len(true) if len(true) else float("nan")


def f1(pred, true, tol):
    tp = len(match(pred, true, tol))
    p = tp / len(pred) if len(pred) else 0.0
    r = tp / len(true) if len(true) else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def recall_at_k(ranked, true, tols=TOLERANCES):
    """{tol: [recall using the top-1, top-2, ... top-N ranked candidates]}."""
    return {t: [recall(ranked[:k], true, t) for k in range(1, len(ranked) + 1)] for t in tols}


def k_for_recall(curve, target=1.0):
    """Smallest K whose recall reaches target, or None."""
    for k, r in enumerate(curve, 1):
        if r >= target - 1e-12:
            return k
    return None


def nearest(ranked, true):
    """Per GT boundary: nearest candidate time, signed offset (cand - GT), its rank."""
    ranked = np.asarray(ranked, float)
    out = []
    for g in true:
        i = int(np.argmin(np.abs(ranked - g)))
        out.append({"nearest_candidate_s": float(ranked[i]), "signed_offset_s": float(ranked[i] - g),
                    "abs_distance_s": float(abs(ranked[i] - g)), "nearest_candidate_rank": i + 1})
    return out
