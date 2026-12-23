"""Per-candidate boundary evidence: V-JEPA RBF-MMD and DINOv2 distances between the nearest valid anchors
on opposite sides of the candidate. Percentile ranks within the surgery; no annotations, no fitting."""
import numpy as np

LONG_GAP_S = 8.0     # an anchor farther than this from the candidate (half the 16 s V-JEPA window) -> long_gap
NEUTRAL = 0.5        # percentile used where a distance is missing


def percentile_rank(x):
    """Mid-rank percentile in (0, 1] of each finite value among the finite values; NaN stays NaN."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    v = x[ok]
    if len(v):
        order = v.argsort(kind="mergesort")
        ranks = np.empty(len(v))
        ranks[order] = np.arange(1, len(v) + 1)
        for u in np.unique(v):                                  # average ties
            m = v == u
            ranks[m] = ranks[m].mean()
        out[ok] = ranks / len(v)
    return out


def boundary_evidence(cands, v1_feat, v1_sim, v2_sim=None):
    """One record per candidate (time order). v1_feat: features.npz; v1_sim / v2_sim: similarities.npz."""
    t = np.asarray(v1_feat["surgery_time_s"], float)
    ids = np.asarray(v1_feat["anchor_id"])
    valid = np.asarray(v1_sim["full_valid"], bool)
    recs = []
    for c in cands:
        x = c["time_s"]
        left = np.flatnonzero(valid & (t < x))
        right = np.flatnonzero(valid & (t > x))
        r = {**c, "anchor_left": None, "anchor_right": None, "anchor_dt_s": None, "global_dino_distance": None,
             "anatomy_distance": None, "local_distance": None, "flags": []}
        if not len(left) or not len(right):
            r["flags"].append("missing_similarity: no valid anchor on one side")
            recs.append(r)
            continue
        a, b = left[np.argmax(t[left])], right[np.argmin(t[right])]
        r.update(anchor_left={"id": str(ids[a]), "time_s": round(float(t[a]), 4)},
                 anchor_right={"id": str(ids[b]), "time_s": round(float(t[b]), 4)},
                 anchor_dt_s=round(float(t[b] - t[a]), 4),
                 global_dino_distance=round(float(1 - v1_sim["full"][a, b]), 6))
        if v1_sim["anatomy_valid"][a] and v1_sim["anatomy_valid"][b]:
            r["anatomy_distance"] = round(float(1 - v1_sim["anatomy"][a, b]), 6)
        if v2_sim is not None and v2_sim["local_valid"][a] and v2_sim["local_valid"][b]:
            r["local_distance"] = round(float(1 - v2_sim["local"][a, b]), 6)
        if max(x - t[a], t[b] - x) > LONG_GAP_S:
            r["flags"].append(f"long_gap: nearest anchor more than {LONG_GAP_S:g} s from the candidate")
        recs.append(r)
    rbf = percentile_rank([r["raw_rbf_mmd"] for r in recs])
    dino = percentile_rank([np.nan if r["global_dino_distance"] is None else r["global_dino_distance"] for r in recs])
    for r, p, q in zip(recs, rbf, dino):
        r["vjepa_pct"] = round(float(p), 4)
        r["dino_pct"] = None if np.isnan(q) else round(float(q), 4)
        r["dino_pct_used"] = NEUTRAL if np.isnan(q) else round(float(q), 4)
    return recs
