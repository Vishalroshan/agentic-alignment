"""Tests for multi_tissue_footprint: grid numbering, known-transform registration,
reference chains, dwell rules and footprint histograms. No SAM or GPU.

    python test_multi_tissue_footprint.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _project import ROOT  # noqa: E402  project root; puts every code folder on sys.path

import math

import cv2
import numpy as np

import multi_tissue_footprint as mtf
import prompt_geometry as pg

H, W = 720, 1280
CX, CY, R = 649.0, 353.0, 350.0


def fov_mask():
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (int(CX), int(CY)), int(R), 1, -1)
    return m.astype(bool)


def texture(seed=1):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (H, W)).astype(np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 2.5)


def affine(deg=0.0, scale=1.0, tx=0.0, ty=0.0, cx=CX, cy=CY):
    M = cv2.getRotationMatrix2D((cx, cy), deg, scale)
    M[:, 2] += (tx, ty)
    return M


def tissues(fov):
    yy, xx = np.mgrid[:H, :W]
    left = fov & (xx < CX - 60) & (yy > CY - 220) & (yy < CY + 220)
    right = fov & (xx > CX + 60) & (yy > CY - 220) & (yy < CY + 220)
    return {"H1": left, "H2": right}


def warp(img, M):
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def point_error(M_est, M_true, fov):
    ys, xs = np.nonzero(fov[::40, ::40])
    pts = np.column_stack([xs * 40, ys * 40]).astype(float)
    return float(np.max(np.linalg.norm(mtf.apply(M_est, pts) - mtf.apply(M_true, pts), axis=1)))


def test_region_numbering_matches_convention():
    geom = pg.fit_fov_circle(fov_mask())
    for hours, region in {0.5: 2, 2.0: 3, 4.0: 4, 5.0: 5, 6.5: 6, 8.0: 7, 10.0: 8, 11.5: 9}.items():
        th = math.radians(30 * hours)
        x, y = geom.cx + 0.7 * geom.radius * math.sin(th), geom.cy - 0.7 * geom.radius * math.cos(th)
        assert mtf.region_of_point(x, y, geom) == region, hours
    assert mtf.region_of_point(geom.cx, geom.cy, geom) == 1


def test_outside_fov_is_reported_not_clipped():
    geom = pg.fit_fov_circle(fov_mask())
    assert mtf.region_of_point(geom.cx + 1.05 * geom.radius, geom.cy, geom) == 0
    assert mtf.region_of_point(float("nan"), 3, geom) == 0
    assert mtf.region_of_point(-50, -50, geom, fov_mask()) == 0


def test_known_transform_recovered_by_multi_and_global():
    fov = fov_mask()
    g0 = texture()
    M_true = affine(deg=3.0, scale=0.97, tx=12, ty=-7)       # rotation + retraction + shift
    g1 = warp(g0, M_true)
    p = mtf.register_pair(0, g0, g1, tissues(fov), None, None, fov, np.random.default_rng(0))
    for m in ("multi", "global", "single:H1", "single:H2"):
        M = p["methods"][m]
        assert M is not None, m
        assert point_error(M, M_true, fov) < 1.0, (m, point_error(M, M_true, fov))
    err, _ = mtf.heldout_error(p["methods"]["multi"], p["heldout"])
    assert err < 0.5, err
    err_none, _ = mtf.heldout_error(p["methods"]["none"], p["heldout"])
    assert err_none > 5, err_none                             # uncompensated motion is large
    assert p["disagreement_px"] < 1.0                         # rigid scene: tissues agree


def test_parallax_between_tissues_is_reported():
    fov = fov_mask()
    g0 = texture(2)
    yy, xx = np.mgrid[:H, :W]
    a = warp(g0, affine(tx=6))
    b = warp(g0, affine(tx=-6))                               # right half moves the other way
    g1 = np.where(xx < CX, a, b).astype(np.uint8)
    p = mtf.register_pair(0, g0, g1, tissues(fov), None, None, fov, np.random.default_rng(0))
    assert p["disagreement_px"] > mtf._CFG.parallax_px, p["disagreement_px"]


def test_chain_maps_points_back_to_reference():
    fov = fov_mask()
    Ms = [affine(deg=1.5, tx=5), affine(scale=0.98, ty=4), affine(deg=-1.0, tx=-3)]
    pairs = {}
    for t, M in enumerate(Ms):
        pairs[t] = {"methods": {"multi": M, "none": mtf.IDENTITY.copy()},
                    "errors": {"multi": 0.3, "none": 9.0}}
    chains = mtf.build_chains(0, 3, pairs, ["multi", "none"], R)
    p0 = np.array([[700.0, 300.0], [500.0, 450.0]])
    pt = p0.copy()
    for M in Ms:
        pt = mtf.apply(M, pt)
    back = mtf.apply(mtf.invert(chains["multi"][3]["T"]), pt)
    assert np.allclose(back, p0, atol=1e-6)
    assert chains["multi"][3]["ref"] == 0 and chains["multi"][3]["status"] == "stabilized"
    assert abs(chains["multi"][3]["acc_err"] - math.sqrt(3 * 0.09)) < 1e-9


def test_chain_restarts_on_failure_and_drift():
    pairs = {0: {"methods": {"multi": affine(tx=2)}, "errors": {"multi": 0.5}},
             1: {"methods": {"multi": None}, "errors": {"multi": float("nan")}},
             2: {"methods": {"multi": affine(tx=2)}, "errors": {"multi": 0.9 * mtf._CFG.max_drift_frac * R}},
             3: {"methods": {"multi": affine(tx=2)}, "errors": {"multi": 0.9 * mtf._CFG.max_drift_frac * R}}}
    ch = mtf.build_chains(0, 4, pairs, ["multi"], R)["multi"]
    assert ch[2]["status"].startswith("new_reference") and ch[2]["ref"] == 2 and ch[2]["segment"] == 1
    assert ch[3]["status"] == "stabilized" and ch[3]["ref"] == 2
    assert ch[4]["status"].startswith("new_reference (drift")   # accumulated error exceeded
    assert ch[4]["segment"] == 2


def _samples(near1, near2, valid=True, dt=0.1):
    out = []
    for k, (a, b) in enumerate(zip(near1, near2)):
        out.append({"time_s": k * dt, "dt": dt, "tool_status": "ok" if valid else "no_tool_mask",
                    "valid_H1": valid, "valid_H2": valid, "near_H1": bool(a), "near_H2": bool(b),
                    "near_label": "+".join(h for h, n in (("H1", a), ("H2", b)) if n) or "none"})
    return out


def test_dwell_ambiguous_when_close():
    s = _samples([1] * 14 + [0] * 6, [1] * 13 + [0] * 7)       # 1.4s vs 1.3s
    d = mtf.dwell_summary(s, ["H1", "H2"], 0, 2.0)
    assert abs(d["tissues"]["H1"]["dwell_s"] - 1.4) < 1e-9 and d["dominant"] == ""
    assert d["decision"].startswith("ambiguous")
    assert d["ambiguous_frames"] == 13


def test_dwell_dominant_with_margin_and_insufficient_time():
    s = _samples([1] * 15 + [0] * 5, [1] * 4 + [0] * 16)
    d = mtf.dwell_summary(s, ["H1", "H2"], 0, 2.0)
    assert d["dominant"] == "H1" and d["decision"].startswith("dominant")
    short = mtf.dwell_summary(_samples([1] * 5, [0] * 5), ["H1", "H2"], 0, 0.5)
    assert short["decision"] == "insufficient_observation"      # 0.5s < min_obs_s
    absent = mtf.dwell_summary(_samples([0] * 20, [0] * 20, valid=False), ["H1", "H2"], 0, 2.0)
    assert absent["no_tool_mask_s"] > 1.9 and absent["tissues"]["H1"]["valid_s"] == 0


def test_histogram_ignores_missing_and_outside_and_weights_time():
    s = [{"r": 2, "dt": 0.2}, {"r": 2, "dt": 0.2}, {"r": 5, "dt": 0.1},
         {"r": -1, "dt": 5.0}, {"r": 0, "dt": 5.0}]
    h, n, tot = mtf.histogram(s, "r")
    assert n == 3 and abs(tot - 0.5) < 1e-9
    assert abs(h.sum() - 1) < 1e-9 and abs(h[1] - 0.8) < 1e-9 and abs(h[4] - 0.2) < 1e-9
    assert mtf.histogram([], "r")[0].sum() == 0


def test_jsd_bounds():
    p = np.zeros(9); p[0] = 1
    q = np.zeros(9); q[1] = 1
    assert abs(mtf.jsd(p, p)) < 1e-9 and abs(mtf.jsd(p, q) - 1) < 1e-9
    assert mtf.jsd(p, np.zeros(9)) != mtf.jsd(p, np.zeros(9))  # NaN when empty


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
