"""Clip-level V-JEPA and DINO comparisons (pure NumPy, no I/O, no annotations)."""
import numpy as np

SIGMA_MULTIPLIER = 0.5      # as the frozen boundary detector
MIN_ROWS = 4                # 2 s of 0.5 s rows; fewer marks a side "insufficient"
CONTEXT_CLIPS = (1, 2, 3)
CONTEXT_SECONDS = (4.0, 8.0, 16.0)
FROZEN_WINDOW_S = 16.0
VJEPA_WINDOW_S = 16.0       # 64 frames at 4 fps; windows tile from processed frame 0
EDGE_ANCHORS = 2            # final / initial anchors compared across an edge


# ------------------------------------------------------------------ KERNEL TWO-SAMPLE
def sq_dists(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def case_sigma(X, multiplier=SIGMA_MULTIPLIER):
    """Frozen detector's bandwidth: multiplier x median pairwise distance of <=2000 rows."""
    sub = X[:: max(1, len(X) // 2000)][:2000]
    return multiplier * float(np.median(np.sqrt(sq_dists(sub, sub))[np.triu_indices(len(sub), 1)]))


def mmd2(A, B, sigma, unbiased=True):
    """Squared RBF-MMD. Unbiased drops self-similarity terms, so its null mean is 0 for any
    sample sizes (needed for variable-length clips); biased equals the frozen estimator."""
    g = 1.0 / (2 * sigma * sigma)
    kaa, kbb, kab = (np.exp(-g * sq_dists(P, Q)) for P, Q in ((A, A), (B, B), (A, B)))
    if not unbiased:
        return float(kaa.mean() + kbb.mean() - 2 * kab.mean())
    n, m = len(A), len(B)
    if n < 2 or m < 2:
        return float("nan")
    return float((kaa.sum() - n) / (n * (n - 1)) + (kbb.sum() - m) / (m * (m - 1)) - 2 * kab.mean())


# ------------------------------------------------------------------ V-JEPA
def clip_rows(clip_of_row, n_clips):
    return [np.flatnonzero(clip_of_row == c) for c in range(n_clips)]


def vjepa_matrices(X, rows, sigma):
    """Clip x clip cosine of mean-pooled rows and unbiased MMD^2 (NaN for <2 rows)."""
    n = len(rows)
    M = np.full((n, X.shape[1]), np.nan)
    for c, r in enumerate(rows):
        if len(r):
            m = X[r].mean(0)
            M[c] = m / (np.linalg.norm(m) + 1e-8)
    cos = M @ M.T
    mmd = np.full((n, n), np.nan)
    for a in range(n):
        for b in range(a, n):
            mmd[a, b] = mmd[b, a] = 0.0 if a == b else mmd2(X[rows[a]], X[rows[b]], sigma)
    return cos, mmd


def vjepa_edge_scores(t, X, rows, edges_s, sigma, row_window):
    """One dict per clip edge: unbiased MMD for k-clip and +-D s contexts, the frozen
    biased 16 s score, sample sizes and context flags. Edge e lies between clips e, e+1."""
    n = len(rows)
    out = []
    for e, b in enumerate(edges_s):
        d = {"edge": e, "time_s": float(b), "left_clip": e, "right_clip": e + 1}
        for k in CONTEXT_CLIPS:
            L = np.concatenate(rows[max(0, e - k + 1): e + 1])
            R = np.concatenate(rows[e + 1: min(n, e + 1 + k)])
            d[f"k{k}"], d[f"k{k}_n_left"], d[f"k{k}_n_right"] = mmd2(X[L], X[R], sigma), len(L), len(R)
        for D in CONTEXT_SECONDS:
            lo, mid, hi = np.searchsorted(t, [b - D, b, b + D])
            d[f"d{int(D)}"] = mmd2(X[lo:mid], X[mid:hi], sigma)
            d[f"d{int(D)}_n_left"], d[f"d{int(D)}_n_right"] = int(mid - lo), int(hi - mid)
        lo, mid, hi = np.searchsorted(t, [b - FROZEN_WINDOW_S, b, b + FROZEN_WINDOW_S])
        d["frozen16_biased"] = mmd2(X[lo:mid], X[mid:hi], sigma, unbiased=False)
        d["insufficient"] = bool(min(len(rows[e]), len(rows[e + 1])) < MIN_ROWS)
        join = round(b / VJEPA_WINDOW_S) * VJEPA_WINDOW_S
        d["window_join_within_1s"] = bool(join > 0 and abs(b - join) < 1.0)
        # rows either side drawn from one 16 s window: their context overlaps, MMD understated
        d["shared_window"] = bool(mid > 0 and mid < len(t) and row_window[mid - 1] == row_window[mid])
        out.append(d)
    return out


def context_outside_frac(t, row_window, rows, starts_s, ends_s, total_s):
    """Per clip: mean share of each row's 16 s window lying outside the clip."""
    out = []
    for c, r in enumerate(rows):
        if not len(r):
            out.append(float("nan"))
            continue
        w0 = row_window[r] * VJEPA_WINDOW_S
        w1 = np.minimum(w0 + VJEPA_WINDOW_S, total_s)
        inside = np.clip(np.minimum(w1, ends_s[c]) - np.maximum(w0, starts_s[c]), 0, None)
        out.append(float(np.mean(1 - inside / (w1 - w0))))
    return out


# ------------------------------------------------------------------ DINO
def gap_curve(S, valid, times, n_bins=12, min_pairs=10):
    """Label-free expected similarity vs anchor time gap: median per log-dt bin."""
    i, j = np.triu_indices(len(times), 1)
    keep = valid[i] & valid[j] & np.isfinite(S[i, j])
    dt, s = np.abs(times[j] - times[i])[keep], S[i, j][keep]
    keep = dt > 0
    dt, s = dt[keep], s[keep]
    edges = np.geomspace(dt.min(), dt.max() * (1 + 1e-9), n_bins + 1)
    idx = np.clip(np.searchsorted(edges, dt, "right") - 1, 0, n_bins - 1)
    centres, med, cnt = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() >= min_pairs:
            centres.append(float(np.sqrt(edges[b] * edges[b + 1])))
            med.append(float(np.median(s[m])))
            cnt.append(int(m.sum()))
    return {"dt_s": centres, "median_similarity": med, "n_pairs": cnt}


def expected_similarity(curve, dt):
    return np.interp(np.log(np.maximum(dt, 1e-6)), np.log(curve["dt_s"]), curve["median_similarity"])


def dino_clip_matrices(S, valid, anchor_clip, n_clips):
    """Clip x clip mean / median anchor-pair similarity and pair counts. The diagonal is
    the within-clip similarity (distinct anchors only; NaN with fewer than two)."""
    members = [np.flatnonzero((anchor_clip == c) & valid) for c in range(n_clips)]
    mean = np.full((n_clips, n_clips), np.nan)
    med = np.full((n_clips, n_clips), np.nan)
    cnt = np.zeros((n_clips, n_clips), int)
    for a in range(n_clips):
        for b in range(a, n_clips):
            blk = S[np.ix_(members[a], members[b])]
            v = blk[np.triu_indices(len(members[a]), 1)] if a == b else blk.ravel()
            v = v[np.isfinite(v)]
            cnt[a, b] = cnt[b, a] = len(v)
            if len(v):
                mean[a, b] = mean[b, a] = v.mean()
                med[a, b] = med[b, a] = np.median(v)
    return mean, med, cnt, members


def dino_edge_scores(S, members, times, curve):
    """Final <=2 valid anchors of the left side vs initial <=2 of the right side, per edge.
    Runs of anchorless clips are bridged: the score goes on the LAST edge of the run (the
    grouping attaches anchorless clips to the preceding clip); other run edges are NaN."""
    n = len(members)
    out = []
    for e in range(n - 1):
        d = {"edge": e, "sim": np.nan, "gap_s": np.nan, "expected": np.nan, "residual": np.nan,
             "left_anchor_clip": None, "right_anchor_clip": None, "bridged": False, "observable": False}
        r = e + 1
        if len(members[r]):
            lc = e
            while lc >= 0 and not len(members[lc]):
                lc -= 1
            if lc >= 0:
                A, B = members[lc][-EDGE_ANCHORS:], members[r][:EDGE_ANCHORS]
                gap = float(np.mean(np.abs(times[B][None, :] - times[A][:, None])))
                sim = float(np.nanmean(S[np.ix_(A, B)]))
                exp = float(expected_similarity(curve, gap))
                d.update(sim=sim, gap_s=gap, expected=exp, residual=sim - exp, left_anchor_clip=int(lc),
                         right_anchor_clip=r, bridged=lc != e, observable=True)
        out.append(d)
    return out


# ------------------------------------------------------------------ SHARED
def pct_rank(x):
    """Within-case percentile rank in [0, 1]; NaN stays NaN; ties get the mean rank."""
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    f = np.isfinite(x)
    v = x[f]
    if len(v) < 2:
        out[f] = 0.5
        return out
    order = np.argsort(v, kind="stable")
    ranks = np.empty(len(v))
    ranks[order] = np.arange(len(v))
    for u in np.unique(v):            # average ties
        m = v == u
        ranks[m] = ranks[m].mean()
    out[f] = ranks / (len(v) - 1)
    return out


def rank_matrix(D):
    """Percentile-rank the off-diagonal entries of a symmetric matrix; diagonal 0."""
    n = len(D)
    i, j = np.triu_indices(n, 1)
    R = np.full((n, n), np.nan)
    R[i, j] = R[j, i] = pct_rank(D[i, j])
    np.fill_diagonal(R, 0.0)
    return R


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    f = np.isfinite(a) & np.isfinite(b)
    if f.sum() < 3:
        return float("nan")
    return float(np.corrcoef(pct_rank(a[f]), pct_rank(b[f]))[0, 1])
