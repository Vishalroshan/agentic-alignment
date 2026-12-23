"""Ground-truth evaluation of blind-workspace predictions (admin side; never write results into a workspace).

    conda run -n tis_seg python experiments/blind_segmentation/evaluate_blind.py case_B A1_semantic A2_note_guided
    -> outputs/<case>/evaluation/blind_v1/{evaluation.json, report.md}

Boundaries: optimal one-to-one matching at +/-1/3/5/10 s (alignment_evaluation.metrics.match), per-GT nearest
prediction, per-prediction nearest GT. Segments: GT-step composition and purity of every predicted segment.
Note labels (A2 only): the note steps the agent assigned to each segment, mapped to GT anatomy classes with the
name rule fixed before evaluation (alignment_evaluation.alignment.note_class); strict = first listed step,
lenient = any listed step, with posterior ethmoid steps (5-7) also accepted for the basal lamella.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from alignment_evaluation.alignment import GT_CLASS, note_class
from alignment_evaluation.ground_truth import read_steps, step_boundaries
from alignment_evaluation.metrics import TOLERANCES, match

BLIND = Path("agentic_segmentation_blind")
ALIAS = Path("agentic_segmentation_blind_admin/alias_map.json")


def boundary_scores(pred, true):
    out = {}
    for t in TOLERANCES:
        m = match(pred, true, t)
        p, r = len(m) / len(pred), len(m) / len(true)
        out[f"{t:g}s"] = {"tp": len(m), "precision": round(p, 3), "recall": round(r, 3),
                          "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}
    return out


def gt_at(gt, t):
    return next((s["step"] for s in gt if s["start_s"] <= t < s["end_s"]), gt[-1]["step"])


def composition(gt, a, b, grid):
    sel = grid[(grid >= a) & (grid < b)]
    steps = [gt_at(gt, t) for t in sel]
    names = sorted(set(steps), key=steps.index)
    comp = {n: round(steps.count(n) / len(steps), 3) for n in names}
    return comp, max(comp.values())


def note_sets(seg_text, steps):
    """Note step numbers named in an agent's note_correspondence text, in order; 'preparation' if mentioned."""
    seg_text = re.sub(r"[\d/]+ not placed", "", seg_text)      # e.g. "8/9 not placed" is not an assignment
    nums = []
    for m in re.finditer(r"steps? (\d+)(?:\s*[-–]\s*(\d+))?", seg_text):
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        nums += [n for n in range(lo, hi + 1) if n not in nums]
    for m in re.finditer(r"\((\d+)\?\)|/ ?(\d+)\b", seg_text):
        n = int(m.group(1) or m.group(2))
        if 1 <= n <= len(steps) and n not in nums:
            nums.append(n)
    classes = [note_class(steps[n - 1]) for n in nums]
    if "preparation" in seg_text.lower():
        classes.append("preparation")
    return nums, classes


def evaluate(case, config, gt, true, T, steps):
    out = {}
    grid = np.arange(0, T, 0.1)
    for kind in ("fixed", "unconstrained"):
        d = json.load(open(BLIND / config / "predictions" / case / f"{case}_{kind}.json"))
        pred = [float(x) for x in d["boundaries_s"]]
        conf = {float(b["time_s"]): b.get("confidence") for b in d.get("boundaries", [])}
        m5 = {i: (j, dist) for i, j, dist in match(pred, true, 5.0)}
        per_pred = [{"time_s": t, "confidence": conf.get(t), "nearest_gt_s": float(true[int(np.argmin(np.abs(np.array(true) - t)))]),
                     "offset_s": round(t - true[int(np.argmin(np.abs(np.array(true) - t)))], 2),
                     "match_5s": i in m5, "inside_gt_step": gt_at(gt, t)} for i, t in enumerate(pred)]
        hit = {j: pred[i] for i, (j, _) in m5.items()}
        per_gt = [{"time_s": g, "transition": f"{gt[k]['step']} -> {gt[k + 1]['step']}",
                   "nearest_pred_s": float(pred[int(np.argmin(np.abs(np.array(pred) - g)))]),
                   "offset_s": round(pred[int(np.argmin(np.abs(np.array(pred) - g)))] - g, 2),
                   "matched_5s": j in hit} for j, (k, g) in enumerate(zip(range(len(true)), true))]
        edges = [0.0, *pred, T]
        segs = []
        for k, (a, b) in enumerate(zip(edges, edges[1:])):
            comp, purity = composition(gt, a, b, grid)
            s = {"segment": k + 1, "start_s": a, "end_s": b, "gt_composition": comp, "purity": purity}
            if "segments" in d and k < len(d["segments"]) and "note_correspondence" in d["segments"][k]:
                txt = str(d["segments"][k]["note_correspondence"])
                nums, classes = note_sets(txt, steps)
                s.update(note_correspondence=txt, note_steps=nums, note_classes=classes)
            segs.append(s)
        conf_pairs = [(p["confidence"], p["match_5s"]) for p in per_pred if p["confidence"] is not None]
        res = {"n_boundaries": len(pred), "boundaries_s": pred, "metrics": boundary_scores(pred, true),
               "median_abs_gt_to_nearest_pred_s": round(float(np.median([abs(x["offset_s"]) for x in per_gt])), 2),
               "per_prediction": per_pred, "per_gt_boundary": per_gt, "segments": segs,
               "mean_purity_time_weighted": round(sum(s["purity"] * (s["end_s"] - s["start_s"]) for s in segs) / T, 3),
               "confidence_vs_hit": {"matched_mean_conf": round(float(np.mean([c for c, h in conf_pairs if h])), 3) if any(h for _, h in conf_pairs) else None,
                                     "unmatched_mean_conf": round(float(np.mean([c for c, h in conf_pairs if not h])), 3) if any(not h for _, h in conf_pairs) else None}}
        if all("note_classes" in s for s in segs):
            gt_cls = [GT_CLASS.get(gt_at(gt, t), "unmapped") for t in grid]
            lenient_extra = {"basal_lamella": {"unmapped_posterior_ethmoid"}}
            strict = lenient = 0
            for t, c in zip(grid, gt_cls):
                s = next(x for x in segs if x["start_s"] <= t < x["end_s"]) if t < segs[-1]["end_s"] else segs[-1]
                cl = s["note_classes"]
                strict += bool(cl) and cl[0] == c
                ok = c in cl or (c == "basal_lamella" and any(n in (5, 6, 7) for n in s["note_steps"]))
                lenient += ok
            res["note_label_accuracy"] = {"strict_first_listed": round(strict / len(grid), 3),
                                          "lenient_any_listed": round(lenient / len(grid), 3),
                                          "rule": "note_class() name mapping; lenient also accepts note steps 5-7 for basal lamella"}
        out[kind] = res
    return out


def main():
    case, configs = sys.argv[1], sys.argv[2:]
    real = json.load(open(ALIAS))["alias_to_case"][case]
    gt = read_steps(Path("data") / real / "ground_truth" / "steps.json")
    true = [b["time_s"] for b in step_boundaries(gt)[0]]
    T = gt[-1]["end_s"]
    note = json.load(open(BLIND / "A2_note_guided" / case / "operative_note" / "steps_from_note.json"))
    steps = [s.get("name") or s.get("step_name") for s in note["steps"]]
    res = {"case_alias": case, "case": real, "gt_steps": gt, "gt_boundaries_s": true, "video_s": T,
           "configs": {c: evaluate(case, c, gt, true, T, steps) for c in configs}}
    out = Path("outputs") / real / "evaluation" / "blind_v1"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "evaluation.json", "w"), indent=1)
    L = [f"# Blind segmentation vs ground truth: {case} ({real})", "",
         f"GT: {len(gt)} steps, {len(true)} internal boundaries at " + ", ".join(f"{x:.1f}" for x in true) + " s.", ""]
    L += ["| config | set | n | P/R/F1 @1s | @3s | @5s | @10s | median GT->pred (s) | purity |", "|---|---|---|---|---|---|---|---|---|"]
    for c, r in res["configs"].items():
        for k, v in r.items():
            m = v["metrics"]
            L.append(f"| {c} | {k} | {v['n_boundaries']} | " + " | ".join(
                f"{m[t]['precision']:.2f}/{m[t]['recall']:.2f}/{m[t]['f1']:.2f}" for t in ("1s", "3s", "5s", "10s"))
                + f" | {v['median_abs_gt_to_nearest_pred_s']} | {v['mean_purity_time_weighted']} |")
    open(out / "report.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
