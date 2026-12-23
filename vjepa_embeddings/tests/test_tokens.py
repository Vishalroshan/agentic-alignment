"""CPU unit tests for the token geometry. Run: python test_tokens.py"""
import numpy as np
import torch

from vjepa_embeddings.tokens import (GRID, N_TOKENS, NUM_FRAMES, TOKENS_PER_FRAME, T_PRIME,
                    coverage_from_masks, guard_keep_fraction, index_to_tyx,
                    keep_indices, sample_indices, timestep_valid, tubelet_coverage,
                    tyx_to_index)

SIDE = 1080
_n = _f = 0


def ok(c, m):
    global _n, _f
    _n += 1
    _f += (not c)
    print(("  PASS  " if c else "  FAIL  ") + m)


def run():
    ok(GRID == 24 and TOKENS_PER_FRAME == 576 and N_TOKENS == 18432, "grid constants")
    ok(SIDE % GRID == 0 and SIDE // GRID == 45, "1080/24 = 45px per token, exact")

    for t, y, x in [(0, 0, 0), (0, 7, 19), (31, 23, 23), (17, 3, 11)]:
        ok(index_to_tyx(tyx_to_index(t, y, x)) == (t, y, x), f"index roundtrip {t},{y},{x}")

    # plan verification #2: one cell excluded at every timestep, nothing else
    cov = torch.zeros(T_PRIME, GRID, GRID)
    cov[:, 7, 19] = 1.0
    keep = keep_indices(cov, 0.05)
    dropped = set(range(N_TOKENS)) - set(keep.tolist())
    ok(dropped == {tyx_to_index(t, 7, 19) for t in range(T_PRIME)}, "single-cell exclusion")
    ok(keep.numel() + len(dropped) == N_TOKENS, "keep + drop == 18432")
    ok(torch.equal(keep, keep.sort().values), "keep indices ascending")

    # geometry: a mask over exactly one 45x45 native block
    m = np.zeros((2, SIDE, SIDE), dtype=bool)
    m[:, 45 * 5:45 * 6, 45 * 11:45 * 12] = True
    c = coverage_from_masks(m)
    ok(abs(c[0, 5, 11].item() - 1.0) < 1e-5, "exact block -> coverage 1.0")
    c2 = c.clone(); c2[:, 5, 11] = 0
    ok(c2.abs().max() < 1e-5, "no leakage into neighbours")

    # area-exactness: half a block
    m2 = np.zeros((1, SIDE, SIDE), dtype=bool)
    m2[:, 45 * 2:45 * 2 + 22, 45 * 3:45 * 4] = True
    got = coverage_from_masks(m2)[0, 2, 3].item()
    ok(abs(got - 22 / 45) < 1e-6, f"area exact: {got:.10f} vs {22/45:.10f}")

    # tubelet union, not mean
    cv = torch.zeros(4, GRID, GRID); cv[0, 1, 1] = 1.0
    ct = tubelet_coverage(cv)
    ok(ct.shape == (2, GRID, GRID) and ct[0, 1, 1].item() == 1.0, "tubelet union keeps 1.0")
    try:
        tubelet_coverage(torch.zeros(5, GRID, GRID)); ok(False, "odd frame count rejected")
    except ValueError:
        ok(True, "odd frame count rejected")

    # guards
    g = guard_keep_fraction(torch.zeros(T_PRIME, GRID, GRID))
    ok(g["valid"] and g["n_relaxations"] == 0 and g["rho"] == 1.0, "clean window, no relax")
    g2 = guard_keep_fraction(torch.full((T_PRIME, GRID, GRID), 0.9))
    ok(not g2["valid"] and g2["n_relaxations"] == 3, "fully covered -> invalid after ladder")
    g3 = guard_keep_fraction(torch.full((T_PRIME, GRID, GRID), 0.4))
    ok(g3["valid"] and g3["tau_used"] == 0.50, "0.4 coverage rescued at tau=0.50")
    cov4 = torch.zeros(T_PRIME, GRID, GRID); cov4[3] = 1.0
    g4 = guard_keep_fraction(cov4)
    ok(g4["k_t"][3].item() == 0 and g4["k_t"][0].item() == TOKENS_PER_FRAME, "k_t per timestep")

    # temporal sampling
    idx, real = sample_indices(261, 30.0, 4.0)      # median clip, 8.7s
    ok(len(idx) == NUM_FRAMES and real.sum() == 34, f"8.7s clip -> 34 real of 64 ({real.sum()})")
    ok(max(idx) <= 260 and min(idx) >= 0, "indices in range")
    idx2, real2 = sample_indices(810, 30.0, 4.0)    # longest clip, 27s
    ok(real2.all(), "27s clip fully real (108 frames >= 64)")
    idx3, real3 = sample_indices(50, 30.0, 4.0)     # shortest, 1.7s
    ok(len(idx3) == NUM_FRAMES and real3.sum() == 6, f"1.7s clip -> 6 real ({real3.sum()})")
    ok(len(set(idx3)) <= 7, "short clip reflects existing frames, invents none")

    # timestep validity needs BOTH frames real
    rf = np.zeros(NUM_FRAMES, dtype=bool); rf[:35] = True
    kt = torch.full((T_PRIME,), 500)
    tv = timestep_valid(rf, kt)
    ok(tv[:17].all() and not tv[18:].any(), f"validity from real frames ({tv.sum()} valid)")
    kt2 = torch.full((T_PRIME,), 500); kt2[5] = 3
    ok(not timestep_valid(rf, kt2)[5], "timestep with too few tokens invalidated")

    print(f"\n{_n - _f}/{_n} passed")
    return _f


def test_legacy_geometry():
    assert run() == 0


if __name__ == "__main__":
    raise SystemExit(1 if run() else 0)
