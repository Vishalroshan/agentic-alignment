"""Consecutive-anchor DINOv2 distances vs ground-truth steps. EVALUATION ONLY.

    aa-evaluate-anchors                 # cases marked verified in the alignment config

Reads outputs/<case>/dino_embeddings/v1/consecutive_similarity.csv (label-free) and
ground_truth/steps.json. Each anchor gets the step instance containing its recording
time (recording_frame / 30). Each consecutive pair is
  within_event   same event clip, same step
  across_event   different event clips, same step
  boundary       the two anchors lie in different steps (crosses >= 1 verified boundary)
Pairs with an anchor outside every step are counted as unassigned. Reported per case and
pooled: counts, median / IQR distance and time gap, ROC-AUC of the distance for
between-step (boundary) vs within-step (within_event + across_event) pairs, the same AUC
for the time gap alone, Spearman correlation of distance with time gap inside steps, and
AUC within time-gap tertiles (tertile edges from all pairs, no labels). No threshold is
chosen.
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

from .ground_truth import FPS, read_steps

REPS = ("full", "anatomy")
CATS = ("within_event", "across_event", "boundary")


def step_of(t, steps):
    for k, s in enumerate(steps):
        if s["start_s"] <= t < s["end_s"] or (k == len(steps) - 1 and t == s["end_s"]):
            return k
    return None


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie): ROC-AUC with larger values meaning 'between steps'."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    return float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))


def q(x):
    x = np.asarray(x, float)
    if not len(x):
        return {"n": 0}
    a, m, b = np.percentile(x, [25, 50, 75])
    return {"n": int(len(x)), "median": float(m), "q25": float(a), "q75": float(b), "iqr": float(b - a)}


def label_pairs(rows, steps, reps=REPS):
    out = []
    for r in rows:
        sa = step_of(int(r["recording_frame_a"]) / FPS, steps)
        sb = step_of(int(r["recording_frame_b"]) / FPS, steps)
        if sa is None or sb is None:
            cat = "unassigned"
        elif sa != sb:
            cat = "boundary"
        else:
            cat = "within_event" if r["clip_a"] == r["clip_b"] else "across_event"
        out.append({"pair": int(r["pair"]), "anchor_a": r["anchor_a"], "anchor_b": r["anchor_b"],
                    "category": cat, "step_a": sa, "step_b": sb, "dt_s": float(r["dt_s"]),
                    **{f"{k}_distance": float(r[f"{k}_distance"]) if r[f"{k}_distance"] else None
                       for k in reps}})
    return out


def summarise(pairs, reps=REPS):
    res = {"n_pairs": len(pairs), "n_unassigned": sum(p["category"] == "unassigned" for p in pairs)}
    dts = np.array([p["dt_s"] for p in pairs])
    edges = np.percentile(dts, [100 / 3, 200 / 3]) if len(dts) else [0, 0]
    res["dt_tertile_edges_s"] = [float(e) for e in edges]
    res["dt_s"] = {c: q([p["dt_s"] for p in pairs if p["category"] == c]) for c in CATS}
    within = [p for p in pairs if p["category"] in ("within_event", "across_event")]
    between = [p for p in pairs if p["category"] == "boundary"]
    res["auc_dt_only"] = auc([p["dt_s"] for p in between], [p["dt_s"] for p in within])
    for k in reps:
        key = f"{k}_distance"
        ok = [p for p in pairs if p[key] is not None]
        r = {"pairs_available": len(ok), "pairs_missing": len(pairs) - len(ok),
             "distance": {c: q([p[key] for p in ok if p["category"] == c]) for c in CATS},
             "auc_within_vs_between": auc([p[key] for p in ok if p["category"] == "boundary"],
                                          [p[key] for p in ok if p["category"] in ("within_event", "across_event")])}
        w = [p for p in ok if p["category"] in ("within_event", "across_event")]
        r["spearman_dt_distance_within_step"] = (
            float(spearmanr([p["dt_s"] for p in w], [p[key] for p in w]).statistic) if len(w) > 2 else None)
        bins = np.digitize([p["dt_s"] for p in ok], edges)
        r["auc_by_dt_tertile"] = [
            {"tertile": b, "n_within": sum(1 for p, x in zip(ok, bins) if x == b and p["category"] != "boundary"
                                            and p["category"] != "unassigned"),
             "n_between": sum(1 for p, x in zip(ok, bins) if x == b and p["category"] == "boundary"),
             "auc": auc([p[key] for p, x in zip(ok, bins) if x == b and p["category"] == "boundary"],
                        [p[key] for p, x in zip(ok, bins) if x == b and p["category"] in ("within_event", "across_event")])}
            for b in range(3)]
        res[k] = r
    return res


def evaluate_case(case, outputs, data, alignment, run="v1"):
    status = json.load(open(alignment))["cases"].get(case, {}).get("status", "missing")
    if status != "verified":
        return {"case": case, "metrics_reported": False, "alignment_status": status}, []
    rows = list(csv.DictReader(open(os.path.join(outputs, case, "dino_embeddings", run,
                                                 "consecutive_similarity.csv"))))
    feats = np.load(os.path.join(outputs, case, "dino_embeddings", run, "features.npz"))
    pairs = label_pairs(rows, read_steps(os.path.join(data, case, "ground_truth", "steps.json")))
    res = {"case": case, "metrics_reported": True, "alignment_status": status,
           "anchors": int(len(feats["anchor_id"])), "full_feature_missing": int((~feats["full_valid"]).sum()),
           "anatomy_feature_missing": int((~feats["anatomy_valid"]).sum()), **summarise(pairs)}
    out = os.path.join(outputs, case, "evaluation", f"anchor_similarity_{run}")
    os.makedirs(out, exist_ok=True)
    json.dump(dict(res, pairs=pairs), open(os.path.join(out, "evaluation.json"), "w"), indent=1)
    return res, pairs


def fit_logistic(X, y, l2=1.0):
    """Logistic regression, fixed L2 on the weights (not tuned); returns [bias, w...]."""
    from scipy.optimize import minimize
    Xb = np.c_[np.ones(len(X)), X]

    def f(w):
        z = Xb @ w
        g = Xb.T @ (1 / (1 + np.exp(-z)) - y)
        g[1:] += l2 * w[1:]
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * l2 * np.sum(w[1:] ** 2), g
    return minimize(f, np.zeros(Xb.shape[1]), jac=True, method="L-BFGS-B").x


def loso(pairs_by_case, models):
    """Leave-one-surgery-out: standardise and fit on the other surgeries, score the held-out one.
    pairs must be within-step or boundary and carry every feature the models use."""
    res = {}
    for name, cols in models.items():
        heldout, oof_s, oof_y = {}, [], []
        for c in pairs_by_case:
            tr = [p for k, ps in pairs_by_case.items() if k != c for p in ps]
            X = np.array([[p[k] for k in cols] for p in tr], float)
            y = np.array([p["category"] == "boundary" for p in tr], float)
            mu, sd = X.mean(0), X.std(0) + 1e-12
            w = fit_logistic((X - mu) / sd, y)
            Xt = (np.array([[p[k] for k in cols] for p in pairs_by_case[c]], float) - mu) / sd
            s = w[0] + Xt @ w[1:]
            yt = np.array([p["category"] == "boundary" for p in pairs_by_case[c]])
            heldout[c] = {"auc": auc(s[yt], s[~yt]), "n_between": int(yt.sum()), "n_within": int((~yt).sum()),
                          "standardised_weights": [round(float(v), 3) for v in w[1:]]}
            oof_s += list(s)
            oof_y += list(yt)
        oof_s, oof_y = np.array(oof_s), np.array(oof_y)
        res[name] = {"features": list(cols), "heldout": heldout, "pooled_out_of_fold_auc": auc(oof_s[oof_y], oof_s[~oof_y])}
    return res


LOCAL_REPS = ("full", "anatomy", "local")


def evaluate_local(cases, outputs, data, alignment, run="v2", base_run="v1"):
    """v2: global (v1 full), anatomy (v1) and local (v2) distances on common valid pairs, plus
    leave-one-surgery-out logistic models. Writes <case>/dino_embeddings/<run>/evaluation_summary.json
    per verified case and returns the pooled summary."""
    cfg = json.load(open(alignment))["cases"]
    cases = [c for c in cases if cfg.get(c, {}).get("status") == "verified"]
    by_case, coverage = {}, {}
    for c in cases:
        d1, d2 = (os.path.join(outputs, c, "dino_embeddings", r) for r in (base_run, run))
        r1 = list(csv.DictReader(open(os.path.join(d1, "consecutive_similarity.csv"))))
        r2 = list(csv.DictReader(open(os.path.join(d2, "consecutive_similarity.csv"))))
        assert [(a["anchor_a"], a["anchor_b"]) for a in r1] == [(b["anchor_a"], b["anchor_b"]) for b in r2]
        rows = [dict(a, local_distance=b["local_distance"]) for a, b in zip(r1, r2)]
        by_case[c] = [p for p in label_pairs(rows, read_steps(os.path.join(data, c, "ground_truth", "steps.json")),
                                             LOCAL_REPS) if p["category"] != "unassigned"]
        f = np.load(os.path.join(d2, "features.npz"))
        src = dict(zip(f["anchor_id"], f["local_source"]))
        for p in by_case[c]:
            p["local_sources"] = "+".join(sorted((src[p["anchor_a"]], src[p["anchor_b"]])))
        coverage[c] = {"anchors": int(len(f["anchor_id"])), "local_valid": int(f["local_valid"].sum()),
                       "local_source": {s: int((f["local_source"] == s).sum()) for s in ("history", "anchor_tip", "none")},
                       "local_missing_reason": {s: int((f["local_reason"] == s).sum())
                                                for s in sorted(set(f["local_reason"]) - {""})},
                       "pairs": len(by_case[c]),
                       **{f"pairs_with_{k}": sum(p[f"{k}_distance"] is not None for p in by_case[c]) for k in LOCAL_REPS}}
    has = lambda p, ks: all(p[f"{k}_distance"] is not None for k in ks)
    subsets = {"all_pairs": ("full",), "full_and_anatomy": ("full", "anatomy"), "common": LOCAL_REPS}
    models = {"all_pairs": {"dt": ("dt_s",), "full": ("full_distance",), "dt+full": ("dt_s", "full_distance")},
              "full_and_anatomy": {"dt": ("dt_s",), "dt+full": ("dt_s", "full_distance"),
                                   "dt+anatomy": ("dt_s", "anatomy_distance")},
              "common": {"dt": ("dt_s",), "full": ("full_distance",), "anatomy": ("anatomy_distance",),
                         "local": ("local_distance",), "dt+full": ("dt_s", "full_distance"),
                         "dt+anatomy": ("dt_s", "anatomy_distance"), "dt+local": ("dt_s", "local_distance")}}
    pooled = {"cases": cases, "coverage": coverage, "subsets": {}}
    per = {c: {"case": c, "coverage": coverage[c], "subsets": {}} for c in cases}
    for name, ks in subsets.items():
        sub = {c: [p for p in ps if has(p, ks)] for c, ps in by_case.items()}
        lo = loso(sub, models[name])
        allp = [p for ps in sub.values() for p in ps]
        pooled["subsets"][name] = {"representations": list(ks), "summary": summarise(allp, ks), "loso": lo}
        if name == "common":
            hh = [p for p in allp if p["local_sources"] == "history+history"]
            pooled["subsets"][name]["local_auc_history_pairs_only"] = {
                "n_between": sum(p["category"] == "boundary" for p in hh), "n_within": sum(p["category"] != "boundary" for p in hh),
                **{k: auc([p[f"{k}_distance"] for p in hh if p["category"] == "boundary"],
                          [p[f"{k}_distance"] for p in hh if p["category"] != "boundary"]) for k in LOCAL_REPS}}
        for c in cases:
            per[c]["subsets"][name] = {"summary": summarise(sub[c], ks),
                                       "loso_heldout_auc": {m: v["heldout"][c]["auc"] for m, v in lo.items()}}
    for c in cases:
        json.dump(per[c], open(os.path.join(outputs, c, "dino_embeddings", run, "evaluation_summary.json"), "w"),
                  indent=1)
    return pooled


def main_local():
    p = argparse.ArgumentParser(description=evaluate_local.__doc__)
    p.add_argument("cases", nargs="*", default=["case_b", "case_c", "case_a", "case_d"])
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--data", default="data")
    p.add_argument("--alignment", default="configs/ground_truth_alignment.json")
    p.add_argument("--run", default="v2")
    a = p.parse_args()
    res = evaluate_local(a.cases, a.outputs, a.data, a.alignment, a.run)
    path = os.path.join(a.outputs, f"anchor_similarity_evaluation_{a.run}.json")
    json.dump(res, open(path, "w"), indent=1)
    print(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*", default=["case_b", "case_c", "case_a", "case_d"])
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--data", default="data")
    p.add_argument("--alignment", default="configs/ground_truth_alignment.json")
    p.add_argument("--run", default="v1")
    a = p.parse_args()
    pooled, per = [], {}
    for c in a.cases:
        per[c], pairs = evaluate_case(c, a.outputs, a.data, a.alignment, a.run)
        pooled += pairs
    res = {"cases": per, "pooled_verified": summarise(pooled) if pooled else None}
    path = os.path.join(a.outputs, f"anchor_similarity_evaluation_{a.run}.json")
    json.dump(res, open(path, "w"), indent=1)
    print(path)


if __name__ == "__main__":
    main()
