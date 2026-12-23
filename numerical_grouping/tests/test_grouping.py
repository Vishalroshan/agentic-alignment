"""Synthetic tests: no caches, models or annotations."""
import numpy as np
import pytest

from numerical_grouping import group as G
from numerical_grouping import scores as S

rng = np.random.default_rng(0)


def test_unbiased_mmd_null_and_shift():
    A, B = rng.normal(size=(40, 8)), rng.normal(size=(7, 8))
    sigma = S.case_sigma(np.vstack([A, B]))
    null = [S.mmd2(rng.normal(size=(30, 8)), rng.normal(size=(5, 8)), sigma) for _ in range(200)]
    assert abs(np.mean(null)) < 0.02                 # unbiased for unequal, small n
    assert S.mmd2(A, B + 3, sigma) > 0.2
    assert np.isnan(S.mmd2(A[:1], B, sigma))


def test_biased_matches_frozen_detector():
    numerics = pytest.importorskip("boundary_proposals.numerics")
    A, B = rng.normal(size=(32, 6)), rng.normal(size=(32, 6)) + 0.5
    assert S.mmd2(A, B, 0.7, unbiased=False) == pytest.approx(numerics.rbf_mmd(A, B, 0.7))


def planted(n=12, cuts=(4, 8), noise=0.0):
    lab = np.searchsorted(cuts, np.arange(n), "right")
    D = np.where(lab[:, None] == lab[None, :], 0.1, 0.9) + rng.uniform(0, noise, (n, n))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return D, {c - 1 for c in cuts}


def test_optimal_partition_recovers_planted_segments():
    D, truth = planted()
    assert {k - 1 for k in G._optimal_partition(D, beta=0.2)} == truth


def test_rules_keep_planted_boundaries_under_noise():
    # tau = median + MAD deliberately over-segments; planted edges must always be firm boundaries
    D, truth = planted(noise=0.05)
    obs = np.ones(len(D), bool)
    for res in (G.agglomerative(D, obs), G.coherence_dp(D, obs)):
        assert all(res["status"][e] == "boundary" for e in truth)


def test_agglomerative_merges_only_adjacent():
    # clips 0 and 2 identical, clip 1 different: 0 and 2 must not join without 1
    D = np.array([[0, .9, 0], [.9, 0, .9], [0, .9, 0.]])
    res = G.agglomerative(D, np.ones(3, bool))
    assert all(m["edge"] in (0, 1) for m in res["merges"])
    assert len(res["merges"]) == 2


def test_change_points_local_maxima_and_threshold():
    s = np.array([0.1, 0.9, 0.8, 0.1, 0.12, 0.1, 0.5, 0.1, np.nan])
    st = G.change_points(s)["status"]
    assert st[1] == "boundary" and st[2] == "alternative_location" and st[-1] == "unobservable"
    assert st[0] == "none"


def test_missing_clips_attach_to_previous_and_are_unobservable():
    assert G.initial_groups([False, True, False, False, True]) == [[0, 1, 2, 3], [4]]
    D, _ = planted(6, (3,), noise=0.05)
    D[1, :] = D[:, 1] = np.nan
    obs = np.array([True, False, True, True, True, True])
    for res in (G.agglomerative(D, obs), G.coherence_dp(D, obs)):
        assert res["status"][0] == "unobservable"     # edge 0|1 hidden inside the attached run
        assert res["status"][2] in G.BOUNDARY


def test_dino_edges_bridge_anchorless_clips():
    times = np.array([0.0, 1.0, 5.0, 6.0])
    Sm = np.eye(4) * 0.5 + 0.5
    members = [np.array([0, 1]), np.array([], int), np.array([2, 3])]
    curve = {"dt_s": [1.0, 10.0], "median_similarity": [0.6, 0.4]}
    E = S.dino_edge_scores(Sm, members, times, curve)
    assert not E[0]["observable"] and E[1]["bridged"] and E[1]["left_anchor_clip"] == 0


def test_pct_rank_and_rank_matrix():
    assert S.pct_rank([3, 1, 2, np.nan]).tolist()[:3] == [1.0, 0.0, 0.5]
    R = S.rank_matrix(np.array([[0, 1, 3], [1, 0, 2], [3, 2, 0.]]))
    assert R[0, 2] == 1 and R[0, 1] == 0 and np.allclose(R, R.T)


def test_timeline_check_raises():
    from numerical_grouping.index import TimelineMismatch, check
    with pytest.raises(TimelineMismatch):
        check(False, "anchor outside clip", {}, "anchors_inside_clips")
