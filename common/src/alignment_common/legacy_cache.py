"""Read and validate the legacy NPZ trajectory format without importing torch."""
from pathlib import Path
import json
import numpy as np
from .constants import FPS, T_PRIME
from .timeline import unit_spans

REQUIRED_KEYS = ("traj_full", "traj_anat_toolaware", "traj_tool", "tool_frac",
                 "valid", "k_anat", "frame_idx", "real")

def verify_cache(cache_dir):
    root = Path(cache_dir)
    units = json.loads((root / "units.json").read_text())
    names = [u["name"] for u in units]
    files = {p.stem:p for p in (root / "emb").glob("*.npz")}
    if not names or len(names) != len(set(names)) or set(names) != set(files):
        raise ValueError("Cache missing units or contains unexpected/duplicate units")
    dim = None
    for u in units:
        with np.load(files[u["name"]], allow_pickle=False) as z:
            if not set(REQUIRED_KEYS) <= set(z.files):
                raise ValueError(f"Missing keys in {files[u['name']]}")
            n = len(z["valid"])
            if not n or n % T_PRIME:
                raise ValueError("Invalid trajectory length")
            for k in ("traj_full","traj_anat_toolaware","traj_tool"):
                a = z[k]
                if a.ndim != 2 or a.shape[0] != n or not np.isfinite(a).all():
                    raise ValueError(f"Bad {k} in {u['name']}")
                if dim is None:
                    dim = a.shape[1]
                if a.shape[1] != dim:
                    raise ValueError("Inconsistent embedding dimension")
            for k in ("tool_frac","valid","k_anat"):
                if z[k].shape != (n,):
                    raise ValueError(f"Bad {k} shape")
            for k in ("frame_idx","real"):
                if z[k].shape != (n * 2,):
                    raise ValueError(f"Bad {k} shape")
            fi = z["frame_idx"]
            if np.any(fi < 0) or np.any(fi >= u["n_frames"]):
                raise ValueError("Frame indices outside unit")
            if np.any(z["valid"].astype(bool) & ~z["real"].reshape(-1,2).all(1)):
                raise ValueError("Padding marked valid")
    return {"units":len(names), "dim":dim}

def load_full_scene(cache_dir):
    """Valid trajectory rows, sorted by midpoint time, L2-normalised in float64."""
    root = Path(cache_dir)
    spans, _ = unit_spans(root)
    if not spans:
        raise ValueError("No unit manifest")
    times, vecs = [], []
    for name in sorted(spans):
        path = root / "emb" / f"{name}.npz"
        with np.load(path, allow_pickle=False) as z:
            v = z["valid"].astype(bool)
            fi = z["frame_idx"].astype(np.float64).reshape(-1, 2)
            times.append((spans[name][0] + fi[v].mean(axis=1)) / FPS)
            vecs.append(z["traj_full"][v])
    t = np.concatenate(times)
    if not len(t):
        raise ValueError("No valid trajectory rows")
    o = np.argsort(t)
    X = np.concatenate(vecs).astype(np.float64)[o]
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    return t[o], X
