"""Evaluate frozen micro-clip grouping hypotheses against annotated step boundaries.

    aa-evaluate-numerical-grouping case_a    # -> outputs/<case>/evaluation/microclip_grouping_v1/

Run only after `aa-numerical-grouping` has written groupings.json and its manifest; the
SHA-256 scored is checked against the manifest's frozen hash and recorded. Nothing is
written back to the grouping run. Metrics are withheld unless the case is `verified` and
the automatic timeline checks pass.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from alignment_common.timeline import write_json

from .ground_truth import read_steps, step_boundaries, timeline_checks
from .metrics import TOLERANCES, match, nearest


def prf(pred, true, tol):
    tp = len(match(pred, true, tol))
    p = tp / len(pred) if len(pred) else 0.0
    r = tp / len(true) if len(true) else 0.0
    return {"tp": tp, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def evaluate(case, outputs="outputs", data="data", alignment="configs/ground_truth_alignment.json", run="v1"):
    o = Path(outputs)
    g_dir = o / case / "numerical_grouping" / run
    gpath = g_dir / "groupings.json"
    sha = hashlib.sha256(gpath.read_bytes()).hexdigest()
    frozen = json.load(open(g_dir / "manifest.json"))["frozen_predictions"]["sha256"]
    if sha != frozen:
        raise SystemExit("groupings.json differs from the hash frozen in its manifest")
    groupings = json.load(open(gpath))
    index = json.load(open(g_dir / "microclip_index.json"))
    off = index["source_offset_frames"] / index["fps"]
    rec_frames = round(index["clips"][-1]["end_s"] * index["fps"]) + index["source_offset_frames"]
    steps = read_steps(Path(data) / case / "ground_truth" / "steps.json")
    cs = Path(data) / case / "ground_truth" / "clip_steps.csv"
    tc = o / "timeline_checks" / "v1" / f"{case}.json"
    ok, checks = timeline_checks(steps, rec_frames, str(cs) if cs.exists() else None,
                                 str(tc) if tc.exists() else None)
    status = json.load(open(alignment))["cases"][case]["status"]
    res = {"case": case, "groupings": str(gpath), "groupings_sha256": sha, "annotation_status": status,
           "timeline_checks": checks}
    if status != "verified" or not ok:
        res["metrics"] = None
        res["withheld_because"] = f"status={status}, timeline checks ok={ok}"
        return res
    gt = np.array([b["time_s"] for b in step_boundaries(steps)[0]])
    edges = np.array([c["start_s"] + off for c in index["clips"][1:]])
    n_match = {tol: len(match(edges, gt, tol)) for tol in TOLERANCES}
    hyps = []
    for h in groupings["hypotheses"]:
        pred = np.array([b["recording_time_s"] for b in h["boundaries"]])
        cand = np.array([b["recording_time_s"] for b in h["boundaries"] + h["alternatives"]
                         if b["status"] != "unobservable"])
        near = nearest(pred, gt) if len(pred) else []
        hyps.append({"id": h["id"], "n_boundaries": len(pred), "n_groups": h["n_groups"],
                     "scores": {str(t): prf(pred, gt, t) for t in TOLERANCES},
                     "recall_with_alternatives": {str(t): prf(cand, gt, t)["recall"] for t in TOLERANCES},
                     "median_gt_to_nearest_s": float(np.median([x["abs_distance_s"] for x in near])) if near else None,
                     # best F1 any choice of the same number of clip edges could reach
                     "oracle_f1_same_count": {str(t): 2 * min(len(pred), n_match[t]) / (len(pred) + len(gt))
                                              for t in TOLERANCES}})
    cons = groupings["edge_consensus"]
    by_class = {}
    for cls in ("consensus", "ambiguous", "minority", "none"):
        ts = np.array([c["time_s"] + off for c in cons if c["class"] == cls])
        by_class[cls] = {"n_edges": len(ts), **{f"near_gt_{t:g}s": int(sum(np.min(np.abs(gt - x)) <= t for x in ts))
                                                for t in (1.0, 3.0)}}
    res["metrics"] = {
        "gt_boundaries_recording_s": gt.tolist(),
        "oracle_clip_edges": {"n_edges": len(edges),
                              "recall": {str(t): n_match[t] / len(gt) for t in TOLERANCES},
                              "nearest_edge": nearest(edges, gt)},
        "hypotheses": hyps, "consensus_classes": by_class}
    return res


def markdown(res):
    m = res["metrics"]
    if m is None:
        return f"# {res['case']}: metrics withheld ({res['withheld_because']})\n"
    lines = [f"# Micro-clip grouping evaluation: {res['case']}", "",
             f"Scored `groupings.json` SHA-256 `{res['groupings_sha256']}` (equal to the frozen manifest hash). "
             f"{len(m['gt_boundaries_recording_s'])} GT boundaries: "
             + ", ".join(f"{x:.1f}" for x in m["gt_boundaries_recording_s"]) + " s.", "",
             "## Oracle: clip edges only", "",
             "| tol | " + " | ".join(f"{t:g} s" for t in TOLERANCES) + " |", "|---" * (len(TOLERANCES) + 1) + "|",
             "| recall | " + " | ".join(f"{m['oracle_clip_edges']['recall'][str(t)]:.2f}" for t in TOLERANCES) + " |", "",
             "Nearest clip edge per GT boundary (s): "
             + ", ".join(f"{x['abs_distance_s']:.2f}" for x in m["oracle_clip_edges"]["nearest_edge"]), "",
             "## Hypotheses (P/R/F1; one-to-one matching)", "",
             "| hypothesis | groups | boundaries | " + " | ".join(f"@{t:g} s" for t in TOLERANCES)
             + " | recall incl. alternatives @3 s | oracle F1 same count @3 s | median GT→nearest s |",
             "|---" * (6 + len(TOLERANCES)) + "|"]
    for h in m["hypotheses"]:
        cells = " | ".join("{precision:.2f}/{recall:.2f}/{f1:.2f}".format(**h["scores"][str(t)]) for t in TOLERANCES)
        med = h["median_gt_to_nearest_s"]
        lines.append(f"| {h['id']} | {h['n_groups']} | {h['n_boundaries']} | {cells} | "
                     f"{h['recall_with_alternatives']['3.0']:.2f} | {h['oracle_f1_same_count']['3.0']:.2f} | "
                     f"{'' if med is None else f'{med:.1f}'} |")
    lines += ["", "## Consensus classes (edges within 1 / 3 s of any GT boundary)", "",
              "| class | edges | ≤1 s | ≤3 s |", "|---|---|---|---|"]
    for k, v in m["consensus_classes"].items():
        lines.append(f"| {k} | {v['n_edges']} | {v['near_gt_1s']} | {v['near_gt_3s']} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cases", nargs="+")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--data", default="data")
    p.add_argument("--alignment", default="configs/ground_truth_alignment.json")
    p.add_argument("--run", default="v1")
    a = p.parse_args()
    for case in a.cases:
        res = evaluate(case, a.outputs, a.data, a.alignment, a.run)
        out = Path(a.outputs) / case / "evaluation" / f"microclip_grouping_{a.run}"
        os.makedirs(out, exist_ok=True)
        write_json(res, out / "evaluation.json")
        (out / "evaluation.md").write_text(markdown(res))
        print(markdown(res))


if __name__ == "__main__":
    main()
