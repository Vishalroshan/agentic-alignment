"""Pool trajectory embeddings over arbitrary ranges on processed-video time."""
import numpy as np
def pool_ranges(t: np.ndarray, X: np.ndarray, ranges: list):
    vectors = np.zeros((len(ranges), X.shape[1]), dtype=np.float32)
    index = []
    for i, r in enumerate(ranges):
        lo = int(np.searchsorted(t, r["t_start"], side="left"))
        hi = int(np.searchsorted(t, r["t_end"], side="left"))
        n = hi - lo
        empty = n == 0
        if not empty:
            m = X[lo:hi].mean(axis=0)
            vectors[i] = (m / (np.linalg.norm(m) + 1e-8)).astype(np.float32)
        index.append({"i": i, "t_start": r["t_start"], "t_end": r["t_end"],
                      "n_rows": n, "empty": empty})
    return vectors, index


