"""Tests for prompt_geometry on synthetic masks; no SAM2 or GPU needed.

    python test_prompt_geometry.py        (or: pytest test_prompt_geometry.py)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _project import ROOT  # noqa: E402  project root; puts every code folder on sys.path

import math

import cv2
import numpy as np

import prompt_geometry as pg

H, W = 400, 420
CX, CY, R = 215.0, 190.0, 150.0


def make_fov(cy=CY, r=R):
    fov = np.zeros((H, W), np.uint8)
    cv2.circle(fov, (int(round(CX)), int(round(cy))), int(round(r)), 1, -1)
    return fov.astype(bool)


def make_tool(entry, tip):
    tool = np.zeros((H, W), np.uint8)
    cv2.line(tool, entry, tip, 1, 14)
    return tool.astype(bool)


def clock_point(hours, frac):
    """Point at clock position `hours`, frac * R from the center."""
    theta = math.radians(hours * 30.0)
    return CX + frac * R * math.sin(theta), CY - frac * R * math.cos(theta)


def blank_quality():
    z = np.zeros((H, W), bool)
    return {"dark": z, "specular": z, "metal_like": z}


def setup_scene():
    fov = make_fov()
    geom = pg.fit_fov_circle(fov)
    entry = (int(CX - 0.95 * R * math.cos(math.radians(45))),
             int(CY + 0.95 * R * math.sin(math.radians(45))))
    tip = (int(CX + 10), int(CY - 15))
    tool = make_tool(entry, tip) & fov
    return fov, geom, tool, entry, tip


def test_fit_fov_circle_off_center():
    geom = pg.fit_fov_circle(make_fov())
    assert abs(geom.cx - CX) < 1.5 and abs(geom.cy - CY) < 1.5
    assert abs(geom.radius - R) < 1.5


def test_fit_fov_circle_clipped_by_frame():
    # Circle runs off the top of the frame, as on the real clips.
    fov = make_fov(cy=140.0, r=160.0)
    geom = pg.fit_fov_circle(fov)
    assert abs(geom.cy - 140.0) < 2.0 and abs(geom.radius - 160.0) < 2.0


def test_assign_region_numbering():
    fov = make_fov()
    geom = pg.fit_fov_circle(fov)
    expected = {  # clock position -> region, offset 0 (region 2 = 12:00-1:30)
        0.5: 2, 2.0: 3, 4.0: 4, 5.0: 5, 6.5: 6, 8.0: 7, 10.0: 8, 11.5: 9,
    }
    for hours, region in expected.items():
        x, y = clock_point(hours, 0.7)
        assert pg.assign_region(x, y, fov, geometry=geom) == region, hours
    assert pg.assign_region(CX, CY, fov, geometry=geom) == 1
    x, y = clock_point(3.0, 0.2)
    assert pg.assign_region(x, y, fov, geometry=geom) == 1
    assert pg.assign_region(5, 5, fov, geometry=geom) == pg.OUTSIDE_FOV


def test_assign_region_without_geometry_and_offset():
    fov = make_fov()
    x, y = clock_point(0.0, 0.7)            # 12 o'clock, on the 2|9 boundary
    x += 3                                  # nudge clockwise into region 2
    assert pg.assign_region(x, y, fov) == 2
    # Offset 22.5 centers the sectors on compass directions: 12:00 -> 9.
    x, y = clock_point(0.0, 0.7)
    assert pg.assign_region(x, y, fov, sector_offset_deg=22.5) == 9
    x, y = clock_point(1.5, 0.7)
    assert pg.assign_region(x, y, fov, sector_offset_deg=22.5) == 2


def test_assign_region_rejects_bad_input():
    fov = make_fov()
    for bad in [(-1, 10), (W, 10), (10, H), (float("nan"), 3)]:
        try:
            pg.assign_region(bad[0], bad[1], fov)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_region_map_matches_assign_region():
    fov = make_fov()
    geom = pg.fit_fov_circle(fov)
    regions = pg.region_map(fov, geom)
    rng = np.random.default_rng(0)
    for _ in range(300):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        assert regions[y, x] == pg.assign_region(x, y, fov, geometry=geom)
    assert set(np.unique(regions)) == set(range(10))


def test_region_anchor_inside_and_away_from_boundaries():
    geom = pg.fit_fov_circle(make_fov())
    for region in range(2, 10):
        x, y = pg.region_anchor(region, geom)
        assert pg.region_of_offset(x - geom.cx, y - geom.cy, geom) == region
        assert pg.distance_to_region_boundary(x, y, geom) > 0.1 * geom.radius
    x, y = pg.region_anchor(1, geom, radial_frac=0.0)
    assert math.hypot(x - geom.cx, y - geom.cy) < 1e-6


def test_estimate_shaft_points_distally():
    fov, geom, tool, entry, tip = setup_scene()
    shaft = pg.estimate_shaft(tool, tip, geom)
    assert shaft is not None and not shaft.ambiguous, shaft
    expect = np.subtract(tip, entry) / np.linalg.norm(np.subtract(tip, entry))
    assert np.dot(shaft.direction, expect) > 0.98  # towards tip, not entry
    assert 10 <= shaft.width <= 18


def test_estimate_shaft_ambiguous_for_blob():
    fov = make_fov()
    geom = pg.fit_fov_circle(fov)
    blob = np.zeros((H, W), np.uint8)
    cv2.circle(blob, (int(CX), int(CY)), 25, 1, -1)
    shaft = pg.estimate_shaft(blob.astype(bool), (int(CX), int(CY) - 20), geom)
    assert shaft is not None and shaft.ambiguous


def test_positive_points_valid_and_beyond_tip():
    fov, geom, tool, entry, tip = setup_scene()
    shaft = pg.estimate_shaft(tool, tip, geom)
    pos, rejected = pg.generate_positive_points(
        tool, tip, fov, geom, shaft, blank_quality())
    assert len(pos) >= 3
    keepout = pg.dilate(tool, 0.015 * geom.radius)
    safe = pg.erode(fov, 0.03 * geom.radius)
    for h in pos:
        x, y = int(round(h.point.x)), int(round(h.point.y))
        assert not tool[y, x] and not keepout[y, x]
        assert safe[y, x]
        v = (h.point.x - tip[0], h.point.y - tip[1])
        assert np.dot(v, shaft.direction) > 0       # in front of the tip
        assert h.point.label == 1
        assert h.point.region == pg.assign_region(x, y, fov, geometry=geom)


def test_positive_points_rejects_specular_and_never_substitutes():
    fov, geom, tool, entry, tip = setup_scene()
    shaft = pg.estimate_shaft(tool, tip, geom)
    q = blank_quality()
    q["specular"] = fov.copy()                      # everything is a highlight
    pos, rejected = pg.generate_positive_points(tool, tip, fov, geom, shaft, q)
    assert pos == [] and rejected
    assert pg.generate_positive_points(tool, tip, fov, geom, None, q)[0] == []


def test_positive_points_none_when_tip_points_out_of_fov():
    fov = make_fov()
    geom = pg.fit_fov_circle(fov)
    entry = (int(CX), int(CY))
    tip = (int(CX + 0.97 * R), int(CY))             # at the rim, pointing out
    tool = make_tool(entry, tip) & fov
    shaft = pg.estimate_shaft(tool, tip, geom)
    pos, rejected = pg.generate_positive_points(
        tool, tip, fov, geom, shaft, blank_quality())
    # Every straight-ahead offset leaves the FOV; nothing may be substituted.
    assert pos == [] and rejected
    assert all("FOV" in r["reason"] or "image" in r["reason"] for r in rejected)


def test_tool_negatives_on_tool_behind_tip():
    fov, geom, tool, entry, tip = setup_scene()
    shaft = pg.estimate_shaft(tool, tip, geom)
    negs = pg.tool_negative_points(tool, tip, shaft, geom)
    assert 1 <= len(negs) <= 3
    for p in negs:
        assert tool[int(p.y), int(p.x)] and p.label == 0
        assert math.hypot(p.x - tip[0], p.y - tip[1]) >= 1.5 * shaft.width


def test_sector_negatives_respect_constraints():
    fov, geom, tool, entry, tip = setup_scene()
    shaft = pg.estimate_shaft(tool, tip, geom)
    cfg = pg.PromptConfig()
    pos, _ = pg.generate_positive_points(tool, tip, fov, geom, shaft,
                                         blank_quality(), cfg)
    positive = pos[0].point
    negs, skipped = pg.sector_negative_points(
        positive, tip, tool, fov, geom, blank_quality(), cfg)
    assert negs
    excluded = {positive.region, pg.assign_region(tip[0], tip[1], fov, geometry=geom)}
    keepout = pg.dilate(tool, cfg.neg_tool_margin_frac * geom.radius)
    regions = [p.region for p in negs]
    assert len(regions) == len(set(regions))
    dists = [math.hypot(p.x - positive.x, p.y - positive.y) for p in negs]
    assert dists == sorted(dists, reverse=True)     # farthest first
    for p in negs:
        x, y = int(round(p.x)), int(round(p.y))
        assert p.label == 0 and p.region not in excluded
        assert fov[y, x] and not keepout[y, x]
        assert pg.assign_region(x, y, fov, geometry=geom) == p.region
        assert math.hypot(p.x - tip[0], p.y - tip[1]) >= cfg.tip_zone_frac * geom.radius
        assert pg.distance_to_region_boundary(p.x, p.y, geom) >= (
            cfg.neg_boundary_margin_frac * geom.radius)
    assert {r for r, _ in skipped} | set(regions) == set(range(1, 10))


def test_shape_mismatch_raises():
    fov, geom, tool, entry, tip = setup_scene()
    shaft = pg.estimate_shaft(tool, tip, geom)
    try:
        pg.generate_positive_points(tool, tip, fov[:-1], geom, shaft, blank_quality())
    except ValueError:
        return
    raise AssertionError("shape mismatch accepted")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # report every failure, not just the first
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
