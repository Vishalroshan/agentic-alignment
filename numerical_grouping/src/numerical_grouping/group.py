"""Grouping of consecutive micro-clips (pure NumPy, no I/O, no annotations, no fixed K).

Every method takes values that are larger for "more different" and uses one label-free
threshold, tau = median + MAD of the adjacent-clip values of its own source.
"""
import numpy as np

BETA_SWEEP = (0.5, 0.75, 1.0, 1.5, 2.0)
UNCERTAIN_BAND = 0.25
BOUNDARY = ("boundary", "uncertain")


def robust_threshold(x):
    v = np.asarray(x, float)
    v = v[np.isfinite(v)]
    med = float(np.median(v))
    return med + float(np.median(np.abs(v - med))), med


def initial_groups(observed):
    """Clips without evidence are attached to the preceding clip (leading ones to the next)."""
    groups = []
    for c, o in enumerate(observed):
        if o or not groups:
            groups.append([c])
        else:
            groups[-1].append(c)
    if len(groups) > 1 and not observed[groups[0][0]]:
        groups[1] = groups[0] + groups[1]
        groups.pop(0)
    return groups


def linkage(D, a, b):
    v = D[np.ix_(a, b)]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def change_points(score):
    """Local maxima (+-1 edge, NaN neighbours ignored) at or above tau are boundaries."""
    s = np.asarray(score, float)
    tau, med = robust_threshold(s)
    status = []
    for e, x in enumerate(s):
        if not np.isfinite(x):
            status.append("unobservable")
            continue
        nb = [s[i] for i in (e - 1, e + 1) if 0 <= i < len(s) and np.isfinite(s[i])]
        is_max = all(x >= y for y in nb)
        status.append("boundary" if is_max and x >= tau else "alternative" if is_max and x >= med
                      else "alternative_location" if x >= tau else "none")
    return {"tau": tau, "median": med, "status": status, "value": s.tolist()}


def agglomerative(D, observed):
    """Temporally constrained average-linkage clustering. Merges adjacent groups in order of
    linkage until the smallest adjacent linkage exceeds tau; keeps merging to record the height
    at which every edge would disappear (the full tree)."""
    G = initial_groups(observed)
    n_edges = len(D) - 1
    tau, med = robust_threshold([linkage(D, G[i], G[i + 1]) for i in range(len(G) - 1)])
    height = np.full(n_edges, np.nan)
    merges, cut = [], None
    while len(G) > 1:
        L = np.array([linkage(D, G[i], G[i + 1]) for i in range(len(G) - 1)])
        if not np.isfinite(L).any():
            break
        i = int(np.nanargmin(L))
        if cut is None and L[i] > tau + 1e-12:
            cut = [list(g) for g in G]
        height[G[i][-1]] = L[i]
        merges.append({"edge": G[i][-1], "height": float(L[i]), "n_groups_before": len(G)})
        G[i] = G[i] + G.pop(i + 1)
    cut = cut or [list(g) for g in G]
    cuts = {g[-1] for g in cut[:-1]}
    status = []
    for e in range(n_edges):
        h = height[e]
        if not np.isfinite(h) and e not in cuts:
            status.append("unobservable")
        elif e in cuts:
            status.append("uncertain" if h <= tau * (1 + UNCERTAIN_BAND) else "boundary")
        else:
            status.append("alternative" if h >= tau * (1 - UNCERTAIN_BAND) else "none")
    return {"tau": tau, "median": med, "status": status, "value": height.tolist(), "merges": merges}


def _optimal_partition(E, beta):
    """Min over partitions of sum(within-segment scatter) + beta per segment, where the
    scatter of segment S is sum_{a<b in S} E_ab / |S| (= sum of squared deviations from the
    mean when E is a squared distance)."""
    g = len(E)
    P = np.zeros((g + 1, g + 1))
    P[1:, 1:] = E.cumsum(0).cumsum(1)
    pair_sum = lambda i, j: (P[j, j] - P[i, j] - P[j, i] + P[i, i]) / 2
    F = np.full(g + 1, np.inf)
    F[0] = 0.0
    back = np.zeros(g + 1, int)
    for j in range(1, g + 1):
        for i in range(j):
            v = F[i] + pair_sum(i, j) / (j - i) + beta
            if v < F[j]:
                F[j], back[j] = v, i
    cuts, j = [], g
    while j > 0:
        cuts.append(j)
        j = back[j]
    return sorted(cuts)[:-1]          # element indices where a new segment starts


def coherence_dp(D, observed, sweep=BETA_SWEEP):
    """Optimal coherence partition with beta = tau/2 (two singletons split exactly when their
    distance exceeds tau, as in the agglomerative rule); beta swept for stability."""
    G = initial_groups(observed)
    g = len(G)
    E = np.array([[0.0 if a == b else linkage(D, G[a], G[b]) for b in range(g)] for a in range(g)])
    off = E[~np.eye(g, dtype=bool)]
    E[~np.isfinite(E)] = np.nanmedian(off) if np.isfinite(off).any() else 0.0
    tau, med = robust_threshold([E[i, i + 1] for i in range(g - 1)])
    n_edges = len(D) - 1
    solutions = {}
    for m in sweep:
        solutions[m] = {G[k - 1][-1] for k in _optimal_partition(E, m * tau / 2)}
    stability = np.zeros(n_edges)
    for s in solutions.values():
        for e in s:
            stability[e] += 1 / len(sweep)
    inner = {c for grp in G for c in grp[:-1]}   # edges hidden inside an evidence-less run
    status = []
    for e in range(n_edges):
        if e in inner:
            status.append("unobservable")
        elif e in solutions[1.0]:
            status.append("boundary" if stability[e] >= 0.6 else "uncertain")
        else:
            status.append("alternative" if stability[e] > 0 else "none")
    return {"tau": tau, "median": med, "beta": tau / 2, "status": status, "value": stability.tolist(),
            "sweep": {str(m): sorted(int(e) for e in s) for m, s in solutions.items()}}


def groups_from_boundaries(edges, n_clips):
    cuts = [-1] + sorted(edges) + [n_clips - 1]
    return [list(range(a + 1, b + 1)) for a, b in zip(cuts, cuts[1:])]


def coherence(groups, D):
    """Per group: mean distance between its distinct clips, and to the adjacent groups."""
    out = []
    for i, g in enumerate(groups):
        within = [D[a, b] for a in g for b in g if a < b and np.isfinite(D[a, b])]
        prev = linkage(D, groups[i - 1], g) if i else float("nan")
        nxt = linkage(D, g, groups[i + 1]) if i + 1 < len(groups) else float("nan")
        out.append({"within": float(np.mean(within)) if within else float("nan"),
                    "between_prev": prev, "between_next": nxt})
    return out


def consensus(statuses):
    """statuses: {hypothesis: [status per edge]} -> per-edge support and class."""
    names = list(statuses)
    n_edges = len(statuses[names[0]])
    out = []
    for e in range(n_edges):
        st = {h: statuses[h][e] for h in names}
        support = sum(s in BOUNDARY for s in st.values()) / len(names)
        hedged = any(s in ("uncertain", "alternative", "alternative_location", "unobservable")
                     for s in st.values())
        cls = ("consensus" if support >= 2 / 3 else "ambiguous" if support >= 1 / 3 or (support > 0 and hedged)
               else "minority" if support > 0 else "none")
        out.append({"edge": e, "support": support, "class": cls,
                    "boundary_in": [h for h, s in st.items() if s in BOUNDARY],
                    "hedged_in": [h for h, s in st.items() if s not in BOUNDARY + ("none",)]})
    return out
