"""Numerical grouping of micro-clips from cached V-JEPA and DINO features.

    aa-numerical-grouping --case case_a          # -> outputs/case_a/numerical_grouping/v1/

Reads no annotations, visual descriptions or operative notes (description files are only
referenced by path in the index). No model is run.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from alignment_common.provenance import git_revision
from alignment_common.timeline import write_json

from . import group as G
from . import scores as S
from .index import load_case

FEATURES = ("full", "anatomy", "local")
DINO_PRIMARY, DINO_FALLBACK = "anatomy", "full"
VJEPA_PRIMARY = "k2"
METHODS = {"cpd": "change-point", "tchc": "constrained agglomerative", "dp": "coherence DP"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def nan_to_none(x):
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [nan_to_none(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return nan_to_none(x.item())
    return x


def compute(index, data, outputs):
    case, n = index["case"], len(index["clips"])
    t, X, rows = data["t"], data["X"], data["rows"]
    edges_s = data["starts_s"][1:]
    sigma = S.case_sigma(X)
    cos, mmd = S.vjepa_matrices(X, rows, sigma)
    vedges = S.vjepa_edge_scores(t, X, rows, edges_s, sigma, data["row_window"])

    dino = {}
    o = Path(outputs) / case / "dino_embeddings"
    sims = {"full": np.load(o / "v1" / "similarities.npz")["full"],
            "anatomy": np.load(o / "v1" / "similarities.npz")["anatomy"],
            "local": np.load(o / "v2" / "similarities.npz")["local"]}
    for f in FEATURES:
        Sm = sims[f].astype(float)
        valid = data["validity"][f]
        curve = S.gap_curve(Sm, valid, data["anchor_t"])
        mean, med, cnt, members = S.dino_clip_matrices(Sm, valid, data["anchor_clip"], n)
        dino[f] = {"curve": curve, "mean": mean, "median": med, "count": cnt,
                   "edges": S.dino_edge_scores(Sm, members, data["anchor_t"], curve)}

    # ---- per-source edge scores (larger = more different) and rank-scaled distance matrices
    v_edge = np.array([e[VJEPA_PRIMARY] for e in vedges])
    d_res = np.array([e["residual"] for e in dino[DINO_PRIMARY]["edges"]])
    d_fb = np.array([e["residual"] for e in dino[DINO_FALLBACK]["edges"]])
    fallback = ~np.isfinite(d_res) & np.isfinite(d_fb)
    d_edge = -np.where(fallback, d_fb, d_res)
    c_edge = np.nanmean(np.vstack([S.pct_rank(v_edge), S.pct_rank(d_edge)]), 0)
    Dv = S.rank_matrix(mmd)
    Dd = S.rank_matrix(1 - dino[DINO_PRIMARY]["mean"])
    with np.errstate(all="ignore"):
        Dc = np.nanmean(np.stack([Dv, Dd]), 0)
    v_obs = np.array([len(r) >= 2 for r in rows])
    d_obs = np.array([np.isfinite(dino[DINO_PRIMARY]["mean"][c]).any() for c in range(n)])
    sources = {"vjepa": (v_edge, Dv, v_obs), "dino": (d_edge, Dd, d_obs), "vjepa+dino": (c_edge, Dc, v_obs)}

    coh_mats = {"vjepa_mmd": mmd, "dino_anatomy_distance": 1 - dino[DINO_PRIMARY]["mean"]}
    clips = index["clips"]
    off = index["source_offset_frames"] / index["fps"]
    hyps, statuses = [], {}
    for src, (edge, D, obs) in sources.items():
        for m, res in (("cpd", G.change_points(edge)), ("tchc", G.agglomerative(D, obs)),
                       ("dp", G.coherence_dp(D, obs))):
            hid = f"{m}:{src}"
            statuses[hid] = res["status"]
            bset = [e for e, s in enumerate(res["status"]) if s in G.BOUNDARY]
            groups = G.groups_from_boundaries(bset, n)
            coh = {k: G.coherence(groups, M) for k, M in coh_mats.items()}
            ed = lambda e, s: {"edge": e, "time_s": float(edges_s[e]), "recording_time_s": float(edges_s[e] + off),
                               "left_clip": clips[e]["clip_id"], "right_clip": clips[e + 1]["clip_id"],
                               "status": s, "value": res["value"][e]}
            h = {"id": hid, "method": METHODS[m], "source": src, "tau": res["tau"], "median": res["median"],
                 "n_boundaries": len(bset), "n_groups": len(groups),
                 "boundaries": [ed(e, res["status"][e]) for e in bset],
                 "alternatives": [ed(e, s) for e, s in enumerate(res["status"])
                                  if s not in G.BOUNDARY + ("none",)],
                 "groups": [{"group": i, "clips": [clips[c]["clip_id"] for c in g],
                             "start_s": clips[g[0]]["start_s"], "end_s": clips[g[-1]]["end_s"],
                             "duration_s": clips[g[-1]]["end_s"] - clips[g[0]]["start_s"],
                             "coherence": {k: coh[k][i] for k in coh}} for i, g in enumerate(groups)]}
            if m == "tchc":
                h["merges"] = res["merges"]
            if m == "dp":
                h["beta"] = res["beta"]
                h["alternative_groupings"] = {f"beta_x{k}": v for k, v in res["sweep"].items()}
            hyps.append(h)
    cons = G.consensus(statuses)
    for c in cons:
        e = c["edge"]
        c.update(time_s=float(edges_s[e]), left_clip=clips[e]["clip_id"], right_clip=clips[e + 1]["clip_id"],
                 vjepa_insufficient=vedges[e]["insufficient"], window_join_within_1s=vedges[e]["window_join_within_1s"],
                 dino_bridged=dino[DINO_PRIMARY]["edges"][e]["bridged"], dino_fallback_full=bool(fallback[e]))

    variants = [f"k{k}" for k in S.CONTEXT_CLIPS] + [f"d{int(d)}" for d in S.CONTEXT_SECONDS] + ["frozen16_biased"]
    corr = {a: {b: S.spearman([e[a] for e in vedges], [e[b] for e in vedges]) for b in variants} for a in variants}
    corr_sources = {"vjepa_vs_dino_edge": S.spearman(v_edge, d_edge),
                    "vjepa_edge_vs_window_join": S.spearman(v_edge, [e["window_join_within_1s"] for e in vedges])}
    groupings = {"schema_version": 1, "case": case, "time_axis": index["time_axis"],
                 "inputs_read": ["V-JEPA rows", "DINO anchor similarities"],
                 "rules": {"tau": "median + MAD of the source's adjacent-clip values",
                           "vjepa_edge": f"unbiased RBF-MMD^2, {VJEPA_PRIMARY} (2 clips each side), sigma={sigma:.6g}",
                           "dino_edge": f"-(sim - e(gap)) of final/initial <= {S.EDGE_ANCHORS} anchors, {DINO_PRIMARY} "
                                        f"(fallback {DINO_FALLBACK})",
                           "combined_edge": "mean of within-case percentile ranks",
                           "distance_matrices": "within-case percentile ranks of V-JEPA unbiased MMD^2 and "
                                                f"1 - mean {DINO_PRIMARY} cosine; combined = their mean",
                           "missing_evidence": "clips without evidence join the preceding clip; edges inside are "
                                               "'unobservable'",
                           "boundary_statuses": list(G.BOUNDARY)},
                 "hypotheses": hyps, "edge_consensus": cons}
    return {"sigma": sigma, "cos": cos, "mmd": mmd, "vedges": vedges, "dino": dino, "groupings": groupings,
            "corr": corr, "corr_sources": corr_sources, "sources": sources, "fallback": fallback}


def save(index, res, out):
    out.mkdir(parents=True, exist_ok=True)
    write_json(nan_to_none(index), out / "microclip_index.json")
    np.savez_compressed(out / "vjepa_similarity.npz", clip_id=[c["clip_id"] for c in index["clips"]],
                        cosine_mean_pooled=res["cos"], mmd2_unbiased=res["mmd"], sigma=res["sigma"],
                        n_rows=[c["vjepa"]["n_rows"] for c in index["clips"]])
    write_csv(res["vedges"], out / "vjepa_edge_scores.csv")
    d = res["dino"]
    np.savez_compressed(out / "dino_similarity.npz", clip_id=[c["clip_id"] for c in index["clips"]],
                        **{f"{f}_{k}": d[f][k] for f in FEATURES for k in ("mean", "median", "count")})
    rows = []
    for e in range(len(res["vedges"])):
        r = {"edge": e, "time_s": res["vedges"][e]["time_s"]}
        for f in FEATURES:
            for k, v in d[f]["edges"][e].items():
                if k != "edge":
                    r[f"{f}_{k}"] = v
        rows.append(r)
    write_csv(rows, out / "dino_edge_scores.csv")
    write_json({f: d[f]["curve"] for f in FEATURES}, out / "dino_gap_curve.json")
    write_json(nan_to_none(res["groupings"]), out / "groupings.json")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--case", default="case_a")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v1")
    a = p.parse_args(argv)
    out = Path(a.outputs) / a.case / "numerical_grouping" / a.run
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; choose a new --run")
    index, data = load_case(a.case, a.outputs)
    res = compute(index, data, a.outputs)
    save(index, res, out)
    from .report import write_report
    write_report(index, res, out)
    o = Path(a.outputs) / a.case
    inputs = [Path(a.outputs) / "timeline_checks" / "v1" / f"{a.case}.json", o / "vjepa" / "v1" / "timeline.json",
              Path(index["vjepa"]["npz"]), o / "anchor_frames" / "v1" / "anchors.json"] + \
             [o / "dino_embeddings" / v / f for v in ("v1", "v2") for f in ("features.npz", "similarities.npz")]
    write_json({"command": " ".join(["aa-numerical-grouping"] + (argv if argv is not None else sys.argv[1:])),
                "case": a.case, "run": a.run, "git_revision": git_revision(Path(__file__).resolve().parent),
                "inputs": {str(f): sha256(f) for f in inputs},
                "not_read": ["ground truth", "visual-observation contents", "operative notes", "evaluation outputs"],
                "parameters": {"sigma": res["sigma"], "sigma_multiplier": S.SIGMA_MULTIPLIER, "min_rows": S.MIN_ROWS,
                               "context_clips": S.CONTEXT_CLIPS, "context_seconds": S.CONTEXT_SECONDS,
                               "edge_anchors": S.EDGE_ANCHORS, "beta_sweep": G.BETA_SWEEP,
                               "uncertain_band": G.UNCERTAIN_BAND, "vjepa_primary": VJEPA_PRIMARY,
                               "dino_primary": DINO_PRIMARY, "dino_fallback": DINO_FALLBACK},
                "frozen_predictions": {"file": "groupings.json", "sha256": sha256(out / "groupings.json")}},
               out / "manifest.json")
    print(f"{a.case}: {len(index['clips'])} clips; checks {index['checks']}")
    for h in res["groupings"]["hypotheses"]:
        print(f"  {h['id']:<16} {h['n_groups']:>3} groups  tau={h['tau']:.4g}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
