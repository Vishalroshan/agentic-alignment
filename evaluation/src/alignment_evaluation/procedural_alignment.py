"""Evaluate frozen procedural alignments: boundaries next to numerical and semantic groupings, and step assignments.

    aa-evaluate-procedural-alignment case_a    # -> outputs/<case>/evaluation/procedural_alignment_v1/

Run only after `aa-procedural-alignment` has frozen its predictions (every frozen file's SHA-256 is checked against
its manifest). Gated like aa-evaluate. Step assignments are scored only where an annotation label maps to note
steps in configs/procedural_step_map.json (written after the freeze; unmapped labels are reported, not guessed).
Nothing is written back.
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
from .semantic_refinement import scores

GRID_S = 0.5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def step_scores(groups, steps, mapping, total_s):
    """Time-weighted step agreement on a GRID_S grid over the annotated recording time."""
    t = np.arange(GRID_S / 2, total_s, GRID_S)
    gt = [next((s["step"] for s in steps if s["start_s"] <= x < s["end_s"]), None) for x in t]
    pred = [next((g["step"] for g in groups if g["recording_start_s"] <= x < g["recording_end_s"]), None) for x in t]
    ok = [m is not None and mapping.get(m) for m in gt]
    n_map = sum(bool(o) for o in ok)
    hit = sum(bool(o) and p in mapping[m] for o, p, m in zip(ok, pred, gt))
    assigned = sum(bool(o) and p is not None for o, p in zip(ok, pred))
    return {"mapped_time_frac": n_map / len(t), "accuracy_on_mapped": hit / n_map if n_map else None,
            "assigned_frac_on_mapped": assigned / n_map if n_map else None,
            "accuracy_on_assigned": hit / assigned if assigned else None}


def evaluate(case, outputs="outputs", data="data", alignment="configs/ground_truth_alignment.json",
             step_map="configs/procedural_step_map.json", run="v1"):
    o = Path(outputs)
    d = o / case / "procedural_alignment" / run
    frozen = json.load(open(d / "manifest.json"))["frozen_predictions"]
    for f, h in frozen.items():
        if sha(d / f) != h:
            raise SystemExit(f"{f} differs from the hash frozen in its manifest")
    seg = json.load(open(d / "final_segmentation.json"))
    ref = {c["id"]: c for c in json.load(open(d / "refinements.json"))["configs"]}
    sem = {s["start"]: s for s in json.load(open(o / case / "semantic_refinement" / "v1" / "refined_groupings.json"))["starts"]}
    index = json.load(open(o / case / "numerical_grouping" / "v1" / "microclip_index.json"))
    rec_frames = round(index["clips"][-1]["end_s"] * index["fps"]) + index["source_offset_frames"]
    steps = read_steps(Path(data) / case / "ground_truth" / "steps.json")
    cs = Path(data) / case / "ground_truth" / "clip_steps.csv"
    tc = o / "timeline_checks" / "v1" / f"{case}.json"
    ok, checks = timeline_checks(steps, rec_frames, str(cs) if cs.exists() else None, str(tc) if tc.exists() else None)
    status = json.load(open(alignment))["cases"][case]["status"]
    res = {"case": case, "frozen_predictions": frozen, "annotation_status": status, "timeline_checks": checks}
    if status != "verified" or not ok:
        res.update(metrics=None, withheld_because=f"status={status}, timeline checks ok={ok}")
        return res
    gt = np.array([b["time_s"] for b in step_boundaries(steps)[0]])
    smap = json.load(open(step_map))["cases"].get(case, {}).get("labels", {})
    mapping = {k: v for k, v in smap.items() if v}
    labels = list(dict.fromkeys(s["step"] for s in steps))
    note_steps = [s["step_id"] for s in json.load(open(o / case / "note_steps" / "v1" / "steps_reviewed.json"))["steps"]]
    total = steps[-1]["end_s"]
    rows = []
    for st, s in sem.items():
        for name, g in (("numerical", s["original"]), ("semantic", s["refined"])):
            b = [x["recording_time_s"] for x in g["boundaries"]]
            rows.append({"start": st, "version": name, "n_boundaries": len(b), "scores": scores(b, gt)})
    configs = []
    for c in seg["configs"]:
        r = ref.get(c["id"], {"applied": []})      # "+fixed" configs: no refinement round
        init = {x["edge"]: x["recording_time_s"] for x in c["initial"]["boundaries"]}
        fin = [x["recording_time_s"] for x in c["final"]["boundaries"]]
        variants = {}
        for kind in ("merge", "split"):          # only this kind of revision applied to the initial boundaries
            b = dict(init)
            for a in r["applied"]:
                if a["kind"] == kind:
                    if kind == "merge":
                        b.pop(a["edge"], None)
                    else:
                        b[a["edge"]] = a["recording_time_s"]
            variants[f"{kind}s_only"] = {"n_boundaries": len(b), "scores": scores(b.values(), gt)}
        base = scores(init.values(), gt)
        revs = []
        for a in r["applied"]:
            b = dict(init)
            b.pop(a["edge"], None) if a["kind"] == "merge" else b.__setitem__(a["edge"], a["recording_time_s"])
            sc = scores(b.values(), gt)
            revs.append({"kind": a["kind"], "time_s": a["recording_time_s"],
                         "nearest_gt_s": float(np.min(np.abs(gt - a["recording_time_s"]))),
                         "delta_f1_alone": {t: sc[t]["f1"] - base[t]["f1"] for t in sc}})
        configs.append({"id": c["id"], "start": c["start"], "notes": c["notes"],
                        "initial": {"n_boundaries": len(init), "scores": base,
                                    "steps": step_scores(c["initial"]["groups"], steps, mapping, total)},
                        "final": {"n_boundaries": len(fin), "scores": scores(fin, gt),
                                  "steps": step_scores(c["final"]["groups"], steps, mapping, total)},
                        **variants, "revisions": revs})
    res["metrics"] = {"gt_boundaries_recording_s": gt.tolist(), "baselines": rows, "configs": configs,
                      "step_map": {"file": step_map, "sha256": sha(step_map), "labels": labels,
                                   "mapped": {k: mapping[k] for k in labels if k in mapping},
                                   "unmapped": [k for k in labels if k not in mapping],
                                   "note_steps_without_label": sorted(set(note_steps) - {x for v in mapping.values() for x in v})}}
    return res


def markdown(res):
    m = res["metrics"]
    if m is None:
        return f"# {res['case']}: metrics withheld ({res['withheld_because']})\n"
    f = lambda s: "{precision:.2f}/{recall:.2f}/{f1:.2f}".format(**s)
    pc = lambda x: "—" if x is None else f"{x:.2f}"
    hdr = " | ".join(f"@{t:g} s" for t in TOLERANCES)
    L = [f"# Procedural alignment evaluation: {res['case']}", "",
         "Scored frozen predictions (SHA-256 equal to the manifest): "
         + ", ".join(f"`{k}` `{v[:12]}`" for k, v in res["frozen_predictions"].items()) + ".",
         f"{len(m['gt_boundaries_recording_s'])} GT boundaries.", "",
         "## Boundaries (P/R/F1, one-to-one matching)", "", f"| grouping | boundaries | {hdr} |", "|---" * (2 + len(TOLERANCES)) + "|"]
    for r in m["baselines"]:
        L.append(f"| {r['start']} {r['version']} | {r['n_boundaries']} | " + " | ".join(f(r["scores"][str(t)]) for t in TOLERANCES) + " |")
    for c in m["configs"]:
        for v in ("final", "merges_only", "splits_only"):
            L.append(f"| {c['id']} {v} | {c[v]['n_boundaries']} | " + " | ".join(f(c[v]["scores"][str(t)]) for t in TOLERANCES) + " |")
    sm = m["step_map"]
    L += ["", "(initial alignment boundaries = the semantic grouping of the same start.)", "",
          "## Step assignments (time-weighted, 0.5 s grid)", "",
          f"Mapped annotation labels: {len(sm['mapped'])}/{len(sm['labels'])}. Unmapped: "
          + (", ".join(sm["unmapped"]) or "none") + f". Note steps with no annotation label: {sm['note_steps_without_label']}.", "",
          "| config | phase | mapped time | assigned (of mapped) | accuracy (of mapped) | accuracy (of assigned) |", "|---" * 6 + "|"]
    for c in m["configs"]:
        for ph in ("initial", "final"):
            s = c[ph]["steps"]
            L.append(f"| {c['id']} | {ph} | {pc(s['mapped_time_frac'])} | {pc(s['assigned_frac_on_mapped'])} | "
                     f"{pc(s['accuracy_on_mapped'])} | {pc(s['accuracy_on_assigned'])} |")
    for c in m["configs"]:
        if c["revisions"]:
            L += ["", f"## {c['id']}: each revision applied alone to the initial boundaries", "",
                  "| kind | time s | nearest GT s | ΔF1 @1 s | ΔF1 @3 s | ΔF1 @5 s |", "|---" * 6 + "|"]
            for r in c["revisions"]:
                d = r["delta_f1_alone"]
                L.append(f"| {r['kind']} | {r['time_s']:.1f} | {r['nearest_gt_s']:.1f} | {d['1.0']:+.3f} | {d['3.0']:+.3f} | {d['5.0']:+.3f} |")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cases", nargs="+")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--data", default="data")
    p.add_argument("--alignment", default="configs/ground_truth_alignment.json")
    p.add_argument("--step-map", default="configs/procedural_step_map.json")
    p.add_argument("--run", default="v1")
    a = p.parse_args()
    for case in a.cases:
        res = evaluate(case, a.outputs, a.data, a.alignment, a.step_map, a.run)
        out = Path(a.outputs) / case / "evaluation" / f"procedural_alignment_{a.run}"
        os.makedirs(out, exist_ok=True)
        write_json(res, out / "evaluation.json")
        (out / "evaluation.md").write_text(markdown(res))
        print(markdown(res))


if __name__ == "__main__":
    main()
