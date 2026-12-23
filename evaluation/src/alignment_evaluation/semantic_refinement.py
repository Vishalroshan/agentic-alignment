"""Evaluate frozen semantic refinements against annotated step boundaries, next to their numerical starts.

    aa-evaluate-semantic-refinement case_a    # -> outputs/<case>/evaluation/semantic_refinement_v1/

Run only after `aa-semantic-refinement` has frozen refined_groupings.json (hash checked against its manifest).
Per start: P/R/F1 of the original and refined boundaries, and the effect of each revision applied alone to
the original boundaries. Nothing is written back. Metrics are withheld unless the case is verified and
the timeline checks pass.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from alignment_common.timeline import write_json

from .ground_truth import read_steps, step_boundaries, timeline_checks
from .metrics import TOLERANCES
from .numerical_grouping import prf


def scores(pred, gt):
    return {str(t): prf(np.array(sorted(pred)), gt, t) for t in TOLERANCES}


def evaluate(case, outputs="outputs", data="data", alignment="configs/ground_truth_alignment.json", run="v1"):
    o = Path(outputs)
    d = o / case / "semantic_refinement" / run
    path = d / "refined_groupings.json"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != json.load(open(d / "manifest.json"))["frozen_predictions"]["sha256"]:
        raise SystemExit("refined_groupings.json differs from the hash frozen in its manifest")
    doc = json.load(open(path))
    index = json.load(open(o / case / "numerical_grouping" / "v1" / "microclip_index.json"))
    rec_frames = round(index["clips"][-1]["end_s"] * index["fps"]) + index["source_offset_frames"]
    steps = read_steps(Path(data) / case / "ground_truth" / "steps.json")
    cs = Path(data) / case / "ground_truth" / "clip_steps.csv"
    tc = o / "timeline_checks" / "v1" / f"{case}.json"
    ok, checks = timeline_checks(steps, rec_frames, str(cs) if cs.exists() else None, str(tc) if tc.exists() else None)
    status = json.load(open(alignment))["cases"][case]["status"]
    res = {"case": case, "refined_groupings": str(path), "sha256": sha, "annotation_status": status,
           "timeline_checks": checks}
    if status != "verified" or not ok:
        res.update(metrics=None, withheld_because=f"status={status}, timeline checks ok={ok}")
        return res
    gt = np.array([b["time_s"] for b in step_boundaries(steps)[0]])
    starts = []
    for s in doc["starts"]:
        orig = {b["edge"]: b["recording_time_s"] for b in s["original"]["boundaries"]}
        ref = [b["recording_time_s"] for b in s["refined"]["boundaries"]]
        base = scores(orig.values(), gt)
        revs = []
        for r in s["revisions"]:
            alone = dict(orig)
            if r["kind"] == "merge":
                alone.pop(r["edge"], None)
            else:
                alone[r["edge"]] = r["recording_time_s"]
            sc = scores(alone.values(), gt)
            revs.append({"id": r["id"], "kind": r["kind"], "iteration": r["iteration"], "time_s": r["recording_time_s"],
                         "edge_in_original": r["edge"] in orig,
                         "nearest_gt_s": float(np.min(np.abs(gt - r["recording_time_s"]))),
                         "delta_f1_alone": {t: sc[t]["f1"] - base[t]["f1"] for t in sc}})
        starts.append({"start": s["start"], "original": {"n_boundaries": len(orig), "scores": base},
                       "refined": {"n_boundaries": len(ref), "scores": scores(ref, gt)}, "revisions": revs})
    res["metrics"] = {"gt_boundaries_recording_s": gt.tolist(), "starts": starts}
    return res


def markdown(res):
    m = res["metrics"]
    if m is None:
        return f"# {res['case']}: metrics withheld ({res['withheld_because']})\n"
    f = lambda s: "{precision:.2f}/{recall:.2f}/{f1:.2f}".format(**s)
    lines = [f"# Semantic grouping evaluation: {res['case']}", "",
             f"Scored `refined_groupings.json` SHA-256 `{res['sha256']}` (equal to the frozen manifest hash). "
             f"{len(m['gt_boundaries_recording_s'])} GT boundaries: "
             + ", ".join(f"{x:.1f}" for x in m["gt_boundaries_recording_s"]) + " s.", "",
             "## Original vs refined (P/R/F1, one-to-one matching)", "",
             "| start | version | boundaries | " + " | ".join(f"@{t:g} s" for t in TOLERANCES) + " |",
             "|---" * (3 + len(TOLERANCES)) + "|"]
    for s in m["starts"]:
        for v in ("original", "refined"):
            lines.append(f"| {s['start']} | {v} | {s[v]['n_boundaries']} | "
                         + " | ".join(f(s[v]["scores"][str(t)]) for t in TOLERANCES) + " |")
    for s in m["starts"]:
        lines += ["", f"## {s['start']}: each revision applied alone to the original", "",
                  "| id | round | kind | time s | nearest GT s | ΔF1 @1 s | ΔF1 @3 s | ΔF1 @5 s |", "|---" * 8 + "|"]
        for r in s["revisions"]:
            d = r["delta_f1_alone"]
            lines.append(f"| {r['id']} | {r['iteration']} | {r['kind']} | {r['time_s']:.1f} | {r['nearest_gt_s']:.1f} | "
                         f"{d['1.0']:+.3f} | {d['3.0']:+.3f} | {d['5.0']:+.3f} |")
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
        out = Path(a.outputs) / case / "evaluation" / f"semantic_refinement_{a.run}"
        os.makedirs(out, exist_ok=True)
        write_json(res, out / "evaluation.json")
        (out / "evaluation.md").write_text(markdown(res))
        print(markdown(res))


if __name__ == "__main__":
    main()
