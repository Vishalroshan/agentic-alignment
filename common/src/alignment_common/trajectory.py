"""Model-independent trajectory interchange, schema v1 (processed 30 FPS timeline)."""
from pathlib import Path
import numpy as np


def load_trajectory(path):
    with np.load(path, allow_pickle=False) as z:
        if int(z["schema_version"]) != 1 or str(z["timeline"]) != "processed_video":
            raise ValueError("Unsupported trajectory schema or timeline")
        t = np.asarray(z["timestamps_s"], dtype=np.float64)
        X = np.asarray(z["features"], dtype=np.float64)
    if (t.ndim != 1 or X.ndim != 2 or not len(t) or X.shape[0] != len(t)
            or not X.shape[1] or not np.isfinite(t).all() or not np.isfinite(X).all()
            or np.any(t < 0) or np.any(np.diff(t) <= 0)):
        raise ValueError("Invalid trajectory timestamps or features")
    norms = np.linalg.norm(X, axis=1)
    if np.any((norms > 1e-8) & (np.abs(norms - 1) > 1e-5)):
        raise ValueError("Trajectory features must be row L2-normalized (zero rows allowed)")
    return t, X


def save_trajectory(path, t, X):
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Expected .npz output")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, schema_version=np.int64(1), timeline="processed_video",
                                timestamps_s=np.asarray(t, dtype=np.float64),
                                features=np.asarray(X, dtype=np.float64))
        load_trajectory(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
