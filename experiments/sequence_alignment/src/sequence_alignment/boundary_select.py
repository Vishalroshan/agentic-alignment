"""Candidate ranking and boundary selection with semantic boundary verification (no annotations).

    aa-boundary-select --cases case_a case_b   # -> outputs/<case>/sequence_alignment/boundary_verify_v1/predictions.json

Per candidate, all in [0, 1] with 0.5 as neutral:
- vjepa: within-surgery percentile rank of the raw RBF-MMD;
- dino: percentile rank of the global DINOv2 distance between the nearest valid anchors either side (0.5 if missing);
- sem: Qwen intervention-change score / 4 (reasoning/boundary_v1); 0.5 when the evidence is 'none' or the score
  was assigned neutrally, so insufficient evidence is never read as continuation.
Methods are fixed weighted sums. Ranking = descending score; ties broken by a fixed random permutation
(seed 0), never by time. Selection keeps the top K-1 candidates, with K-1 the alignment_v1 boundary count;
with boundary-only terms this equals the strict ordered alignment of alignment_v1.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .boundary import boundary_evidence, percentile_rank

METHODS = {
    "vjepa": {"vjepa": 1.0},
    "dino": {"dino": 1.0},
    "semantic": {"sem": 1.0},
    "vjepa+dino": {"vjepa": 0.5, "dino": 0.5},
    "vjepa+semantic": {"vjepa": 0.5, "sem": 0.5},
    "vjepa+dino+semantic": {"vjepa": 1 / 3, "dino": 1 / 3, "sem": 1 / 3},
}
SEED = 0


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = percentile_rank(a[ok]), percentile_rank(b[ok])
    return round(float(np.corrcoef(ra, rb)[0, 1]), 3) if ok.sum() > 2 and ra.std() and rb.std() else None


def select_case(case, outputs="outputs", run="boundary_verify_v1"):
    o = Path(outputs) / case
    ev = json.load(open(o / "reasoning" / "v1" / "evidence.json"))
    sc = json.load(open(o / "reasoning" / "boundary_v1" / "scores.json"))
    k = json.load(open(o / "sequence_alignment" / "v1" / "predictions.json"))["n_steps"] - 1
    bnd = boundary_evidence(ev["candidates"], np.load(o / "dino_embeddings" / "v1" / "features.npz"),
                            np.load(o / "dino_embeddings" / "v1" / "similarities.npz"),
                            np.load(o / "dino_embeddings" / "v2" / "similarities.npz"))
    assert [c["time_s"] for c in sc["candidates"]] == [b["time_s"] for b in bnd]
    neutral = lambda c: c["evidence"] == "none" or c["source"].startswith("neutral")
    sem = np.array([0.5 if neutral(c) else c["change"] / 4 for c in sc["candidates"]])
    terms = {"vjepa": np.array([b["vjepa_pct"] for b in bnd]), "dino": np.array([b["dino_pct_used"] for b in bnd]),
             "sem": sem}
    times = np.array([b["time_s"] for b in bnd])
    tie = np.random.default_rng(SEED).permutation(len(times))
    methods = {}
    for name, w in METHODS.items():
        s = sum(v * terms[t] for t, v in w.items())
        order = np.lexsort((tie, -s))                  # primary: score desc; secondary: fixed permutation
        methods[name] = {"weights": w, "scores": [round(float(x), 4) for x in s],
                         "ranking_s": [float(times[i]) for i in order],
                         "selected_s": sorted(float(times[i]) for i in order[:k]),
                         "ties_at_cutoff": int(np.sum(s == s[order[k - 1]]))}
    cands = [{"time_s": b["time_s"], "nms_rank": b["nms_rank"], "raw_rbf_mmd": b["raw_rbf_mmd"], "vjepa_pct": b["vjepa_pct"],
              "global_dino_distance": b["global_dino_distance"], "dino_pct_used": b["dino_pct_used"], "boundary_flags": b["flags"],
              "semantic_change": c["change"], "semantic_evidence": c["evidence"], "semantic_term": float(s),
              "semantic_source": c["source"], "support": c.get("support"), "alternative": c.get("alternative")}
             for b, c, s in zip(bnd, sc["candidates"], sem)]
    ch = [c["change"] for c in sc["candidates"]]
    res = {"case": case, "schema_version": 1, "n_candidates": len(bnd), "n_selected": k, "video_s": ev["checks"]["analysis_video_s"],
           "rules": __doc__.split("\n\n", 2)[2].strip(), "semantic_scores": str(o / "reasoning/boundary_v1/scores.json"),
           "semantic_distribution": {"change": {v: ch.count(v) for v in range(5)},
                                     "evidence": {e: sum(c["evidence"] == e for c in sc["candidates"])
                                                  for e in ("none", "limited", "moderate", "strong", None)},
                                     "neutralised": int(sum(map(neutral, sc["candidates"])))},
           "spearman": {"semantic~vjepa": spearman(ch, [b["raw_rbf_mmd"] for b in bnd]),
                        "semantic~dino": spearman(ch, [np.nan if b["global_dino_distance"] is None else b["global_dino_distance"] for b in bnd]),
                        "vjepa~dino": spearman([b["raw_rbf_mmd"] for b in bnd],
                                               [np.nan if b["global_dino_distance"] is None else b["global_dino_distance"] for b in bnd])},
           "candidates": cands, "methods": methods}
    out = o / "sequence_alignment" / run
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "predictions.json", "w"), indent=1)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--outputs", default="outputs")
    a = p.parse_args()
    for case in a.cases:
        r = select_case(case, a.outputs)
        print(f"{case}: semantic {r['semantic_distribution']} · spearman {r['spearman']}")
        for m, v in r["methods"].items():
            print(f"  {m}: {v['selected_s']} (ties at cutoff {v['ties_at_cutoff']})")


if __name__ == "__main__":
    main()
