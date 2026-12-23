import numpy as np
import pytest
import cv2
from vjepa_embeddings.constants import GRID
from vjepa_embeddings.fov import fit_circle, estimate_fov_circle, fov_from_video


def test_fit_circle_exact():
    a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    x, y = 960 + 530 * np.cos(a), 500 + 530 * np.sin(a)
    x[:5] += 80                                   # outliers are dropped
    cx, cy, r, res, n = fit_circle(x, y)
    assert abs(cx - 960) < 1e-6 and abs(cy - 500) < 1e-6 and abs(r - 530) < 1e-6
    assert n == 395


def test_estimate_on_synthetic_video(tmp_path):
    W, H, cx, cy, r = 240, 120, 140, 58, 64       # disc cut by top and bottom edges
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    if not w.isOpened():
        pytest.skip("OpenCV MP4 encoder unavailable")
    rng = np.random.default_rng(0)
    for i in range(90):
        f = np.zeros((H, W, 3), np.uint8)
        cv2.circle(f, (cx, cy), r, (int(rng.integers(90, 200)),) * 3, -1)
        w.write(f)
    w.release()
    est, mean, lit = estimate_fov_circle(path, side=H, n=20)
    assert abs(est["cx"] - cx) < 2 and abs(est["cy"] - cy) < 2 and abs(est["r"] - r) < 2
    assert est["crop_x0"] == round(est["cx"] - H / 2)
    dead = fov_from_video(path, est["crop_x0"], H)
    assert dead.shape == (GRID, GRID) and dead[0, 0] and not dead[GRID // 2, GRID // 2]
