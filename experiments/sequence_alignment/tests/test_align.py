import itertools

import numpy as np

from sequence_alignment.align import dp_align
from sequence_alignment.boundary import percentile_rank


def brute(d, U, B, w_sem, w_b):
    N, K = U.shape
    best = (None, -np.inf)
    for cut in itertools.combinations(range(1, N), K - 1):
        starts = [0, *cut]
        ends = [*cut, N]
        J = w_sem * sum(d[a:b] @ U[a:b, k] for k, (a, b) in enumerate(zip(starts, ends))) / d.sum()
        J += w_b * sum(B[c - 1, k] for k, c in enumerate(cut)) / max(K - 1, 1)
        if J > best[1] + 1e-12:
            best = (starts, J)
    return best


def test_known_segmentation():
    """Three steps over 12 intervals with true starts 0, 4, 9: semantics alone recover them."""
    d = np.ones(12)
    U = np.zeros((12, 3))
    U[0:4, 0] = U[4:9, 1] = U[9:, 2] = 1.0
    starts, _ = dp_align(d, U, np.zeros((11, 2)), 1.0, 0.0)
    assert starts == [0, 4, 9]
    B = np.zeros((11, 2))
    B[[2, 7], :] = 1.0                      # boundaries before intervals 3 and 8 only
    assert dp_align(d, np.zeros((12, 3)), B, 0.0, 1.0)[0] == [0, 3, 8]


def test_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(30):
        N, K = rng.integers(3, 9), rng.integers(2, 4)
        if K > N:
            continue
        d, U, B = rng.uniform(0.5, 3, N), rng.uniform(0, 1, (N, K)), rng.uniform(0, 1, (N - 1, K - 1))
        w = rng.uniform(0, 1, 2)
        s, J = dp_align(d, U, B, *w)
        sb, Jb = brute(d, U, B, *w)
        assert np.isclose(J, Jb) and s == sb


def test_infeasible_and_percentiles():
    assert dp_align(np.ones(2), np.zeros((2, 3)), np.zeros((1, 2)), 1, 1) == (None, -np.inf)
    p = percentile_rank([3.0, 1.0, np.nan, 1.0])
    assert np.isnan(p[2]) and np.allclose(p[[0, 1, 3]], [1.0, 0.5, 0.5])


def test_spearman():
    from sequence_alignment.boundary_select import spearman
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0 and spearman([1, 1, 1], [1, 2, 3]) is None
