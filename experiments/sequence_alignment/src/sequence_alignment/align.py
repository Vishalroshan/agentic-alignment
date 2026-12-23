"""Strict ordered alignment of reviewed operative-note steps to atomic video intervals (no annotations).

    aa-align --cases case_a case_b    # -> outputs/<case>/sequence_alignment/v1/{predictions.json, boundary_evidence.json}

Every reviewed step appears exactly once, in note order; consecutive steps tile the analysis video; each
step receives at least one atomic interval, so every selected boundary is a retained V-JEPA candidate.
Objective (maximised by dynamic programming over candidate boundaries):

    J = w_sem * sum_i d_i * U[i, step(i)] / T  +  sum_terms w_term * mean over the K-1 selected boundaries of term

U = within-surgery percentile rank of the Qwen compatibility score (0-4); d_i = interval duration;
T = video duration; boundary terms are within-surgery percentile ranks (V-JEPA RBF-MMD, global DINOv2
distance; 0.5 where DINO is missing). All terms lie in [0, 1]. The weights below were fixed before any
ground-truth evaluation and are not fitted.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .boundary import boundary_evidence, percentile_rank

EXPERIMENTS = {
    "E0": {"label": "uniform segmentation (K = note step count)", "uniform": True},
    "E0c": {"label": "candidate-constrained uniform (nearest candidates to uniform positions)", "uniform_cand": 1.0},
    "E1": {"label": "V-JEPA boundary ranking", "vjepa": 1.0},
    "E2": {"label": "V-JEPA + global DINO", "vjepa": 0.5, "dino": 0.5},
    "E3": {"label": "semantic compatibility + ordered alignment", "sem": 1.0},
    "E4": {"label": "semantic + V-JEPA", "sem": 0.5, "vjepa": 0.5},
    "E5": {"label": "semantic + V-JEPA + global DINO", "sem": 0.5, "vjepa": 0.25, "dino": 0.25},
}
SEMANTIC = ("E3", "E4", "E5")
SUPPORT = 3          # a step is 'supported' by an interval scoring at least this


def dp_align(d, U, B, w_sem, w_b):
    """Optimal strict ordered segmentation.

    d: (N,) interval durations; U: (N, K) per-interval step values; B: (N-1, K-1) value of using boundary j
    (between intervals j and j+1) as the k-th step boundary. Returns (starts, J) where starts[k] is the
    first interval of step k (starts[0] = 0), or (None, -inf) when K > N.
    """
    N, K = U.shape
    if K > N:
        return None, -np.inf
    T = d.sum()
    P = np.vstack([np.zeros(K), np.cumsum(d[:, None] * U, axis=0)])        # P[i, k] = sum_{i' < i} d U[:, k]
    f = np.full((K, N + 1), -np.inf)
    arg = np.zeros((K, N + 1), int)
    f[0, 1:] = w_sem * P[1:, 0] / T
    nb = max(K - 1, 1)
    for k in range(1, K):
        for b in range(k + 1, N - (K - 1 - k) + 1):
            a = np.arange(k, b)
            v = f[k - 1, a] + w_sem * (P[b, k] - P[a, k]) / T + w_b * B[a - 1, k - 1] / nb
            m = int(np.argmax(v))
            f[k, b], arg[k, b] = v[m], a[m]
    starts, b = [0] * K, N
    for k in range(K - 1, 0, -1):
        starts[k] = int(arg[k, b])
        b = starts[k]
    return starts, float(f[K - 1, N])


def run_experiments(ev, bnd, compat, steps, T):
    ivs = ev["intervals"]
    N, K = len(ivs), len(steps)
    d = np.array([iv["duration_s"] for iv in ivs])
    times = np.array([c["time_s"] for c in bnd])
    vj = np.array([c["vjepa_pct"] for c in bnd])
    di = np.array([c["dino_pct_used"] for c in bnd])
    raw = np.array(compat["matrix"], float) if compat else None
    U = percentile_rank(raw.ravel()).reshape(raw.shape) if compat else np.zeros((N, K))
    out = {}
    for name, cfg in EXPERIMENTS.items():
        if name in SEMANTIC and compat is None:
            out[name] = {**cfg, "status": "skipped: compat.json not available"}
            continue
        if cfg.get("uniform"):
            bs = [round(T * k / K, 4) for k in range(1, K)]
            segs = [{"step_id": s["step_id"], "step_name": s["step_name"], "start_s": a, "end_s": b, "interval_ids": None}
                    for s, a, b in zip(steps, [0.0] + bs, bs + [T])]
            out[name] = {**cfg, "status": "ok", "boundaries_s": bs, "boundary_candidates": None, "segments": segs,
                         "weights": {}, "components": {}}
            continue
        w = {k: cfg.get(k, 0.0) for k in ("sem", "vjepa", "dino", "uniform_cand")}
        target = np.array([T * k / K for k in range(1, K)])
        B = (w["vjepa"] * vj[:, None] + w["dino"] * di[:, None]
             - w["uniform_cand"] * np.abs(times[:, None] - target[None, :]) / T) * np.ones((1, K - 1))
        starts, J = dp_align(d, U, B, w["sem"], 1.0)
        if starts is None:
            out[name] = {**cfg, "status": f"infeasible: {K} steps > {N} atomic intervals"}
            continue
        ends = starts[1:] + [N]
        segs, flags = [], []
        for k, (a, b) in enumerate(zip(starts, ends)):
            seg = {"step_id": steps[k]["step_id"], "step_name": steps[k]["step_name"], "start_s": ivs[a]["start_s"],
                   "end_s": ivs[b - 1]["end_s"], "interval_ids": [iv["id"] for iv in ivs[a:b]]}
            if compat:
                r = raw[a:b, k]
                seg["mean_compat"] = round(float((d[a:b] * r).sum() / d[a:b].sum()), 3)
                seg["max_compat"] = int(r.max())
                if w["sem"] and r.max() < SUPPORT:
                    flags.append(f"step {steps[k]['step_id']} ({steps[k]['step_name']}): no assigned interval scores "
                                 f">= {SUPPORT}")
            segs.append(seg)
        if compat and w["sem"]:
            flat = float(np.mean([len(set(r)) == 1 for r in raw]))
            if flat >= 0.5:
                flags.append(f"semantic matrix is near-constant: {flat:.0%} of intervals score every step the same; "
                             + ("this alignment is decided by tie-breaking and the few non-constant intervals, not by distributed evidence"
                                if name == "E3" else "the semantic term barely discriminates; boundary terms dominate"))
        jb = [s - 1 for s in starts[1:]]                    # candidate index of each selected boundary
        comp = {"vjepa_mean_pct": round(float(vj[jb].mean()), 4), "dino_mean_pct": round(float(di[jb].mean()), 4)}
        if compat:
            comp["semantic"] = round(float(sum(d[a:b] @ U[a:b, k] for k, (a, b) in enumerate(zip(starts, ends))) / T), 4)
        out[name] = {**cfg, "status": "ok", "weights": {k: v for k, v in w.items() if v}, "objective": round(J, 6),
                     "components": comp, "boundaries_s": [float(times[j]) for j in jb],
                     "boundary_candidates": [{k: bnd[j][k] for k in ("time_s", "nms_rank", "raw_rbf_mmd", "vjepa_pct",
                                                                      "global_dino_distance", "dino_pct", "flags")}
                                             for j in jb],
                     "segments": segs, "flags": flags}
    return out


def align_case(case, outputs="outputs", run="v1"):
    o = Path(outputs) / case
    ev = json.load(open(o / "reasoning" / "v1" / "evidence.json"))
    steps = json.load(open(o / "note_steps" / "v1" / "steps_reviewed.json"))["steps"]
    cp = o / "reasoning" / "v1" / "compat.json"
    compat = json.load(open(cp)) if cp.exists() else None
    if compat:
        assert [iv["id"] for iv in compat["intervals"]] == [iv["id"] for iv in ev["intervals"]]
        assert compat["step_ids"] == [s["step_id"] for s in steps]
    bnd = boundary_evidence(ev["candidates"], np.load(o / "dino_embeddings" / "v1" / "features.npz"),
                            np.load(o / "dino_embeddings" / "v1" / "similarities.npz"),
                            np.load(o / "dino_embeddings" / "v2" / "similarities.npz"))
    T = ev["checks"]["analysis_video_s"][1]
    unsupported = []
    if compat:
        raw = np.array(compat["matrix"])
        unsupported = [f"step {s['step_id']} ({s['step_name']}): no interval in the surgery scores >= {SUPPORT}"
                       for k, s in enumerate(steps) if raw[:, k].max() < SUPPORT]
    res = {"case": case, "schema_version": 1, "video_s": [0.0, T], "n_steps": len(steps),
           "n_intervals": len(ev["intervals"]), "n_candidates": len(bnd),
           "steps": [{"step_id": s["step_id"], "step_name": s["step_name"]} for s in steps],
           "inputs": {"evidence": str(o / "reasoning/v1/evidence.json"), "compat": str(cp) if compat else None,
                      "compat_prompt": compat and compat["prompt_version"], "note_steps": "steps_reviewed.json"},
           "objective": __doc__.split("\n\n", 2)[2].strip(), "steps_without_visual_support": unsupported,
           "experiments": run_experiments(ev, bnd, compat, steps, T),
           "boundary_flags": {"long_gap": sum(any(f.startswith("long_gap") for f in b["flags"]) for b in bnd),
                              "missing_similarity": sum(any(f.startswith("missing") for f in b["flags"]) for b in bnd)}}
    out = o / "sequence_alignment" / run
    out.mkdir(parents=True, exist_ok=True)
    json.dump(bnd, open(out / "boundary_evidence.json", "w"), indent=1)
    json.dump(res, open(out / "predictions.json", "w"), indent=1)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v1")
    a = p.parse_args()
    for case in a.cases:
        r = align_case(case, a.outputs, a.run)
        print(f"{case}: {r['n_steps']} steps, {r['n_intervals']} intervals, {r['n_candidates']} candidates; "
              f"boundary flags {r['boundary_flags']}")
        for k, e in r["experiments"].items():
            print(f"  {k}: {e['status']}" + (f" · boundaries {e['boundaries_s']}" if e["status"] == "ok" else ""))
            for f in e.get("flags", []):
                print(f"     flag: {f}")
        for f in r["steps_without_visual_support"]:
            print(f"  unsupported: {f}")


if __name__ == "__main__":
    main()
