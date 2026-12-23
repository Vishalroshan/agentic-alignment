"""Atomic-interval evidence from cached visual observations (no models, no annotations).

    aa-evidence --cases case_a case_b   # -> outputs/<case>/reasoning/v1/evidence.json

Atomic intervals are cut at every retained V-JEPA candidate boundary plus the video start and end.
Frame observations go to the interval containing their timestamp. A temporal claim goes to an interval
only when its supporting frames, and the comparison context it needs, lie inside it; claims that cross
a candidate boundary are kept as transition evidence for each boundary they cross. Event-level
summaries (progression, interaction region, camera movement, uncertainties) are attached to an interval
only when the whole observed event lies inside it. Original observation records are never modified:
invalid records whose only errors are missing tissue_observable fields enter a derived representation
with tissue_observable = "unknown"; any other invalid or failed record is reported as unresolved.
"""
import argparse
import csv
import json
import re
from pathlib import Path

FPS = 30.0
TOL = 1e-6
COMPARATIVE = ("observed_changes", "possible_explanations", "persistent_structures")   # need >= 2 frames
FRAME_FIELDS = ("tissue", "cavities_openings", "instrument", "blood", "visibility", "tissue_observable",
                "change_from_previous")
MISSING_TO = re.compile(r"^F\d+: missing \['tissue_observable'\]$")


def read_candidates(case, outputs):
    d = Path(outputs) / case / "boundary_proposals" / "v1"
    man = json.load(open(d / "inference_manifest.json"))
    rows = [r for r in csv.DictReader(open(d / "boundary_peaks.csv")) if r["selected"] == "1"]
    off = man["source_offset_frames"] / FPS                   # processed -> recording seconds
    cands = sorted(({"time_s": round(float(r["time_s"]) + off, 4), "raw_rbf_mmd": float(r["raw_rbf_mmd"]),
                     "nms_rank": int(r["rank"])} for r in rows), key=lambda c: c["time_s"])
    return cands, man


def derive_records(recs):
    """(usable records, derived notes, unresolved) without modifying the originals."""
    usable, derived, unresolved = [], [], []
    for r in recs:
        if r["status"] == "ok":
            usable.append(r)
            continue
        errs = [e for b in r.get("batches", []) for e in b.get("errors", [])]
        if r["status"] == "invalid" and errs and all(MISSING_TO.match(e) for e in errs) and r.get("frame_observations"):
            fixed = []
            for f in r["frame_observations"]:
                f = dict(f)
                if f.get("tissue_observable") is None:
                    f["tissue_observable"] = "unknown"
                    f["derived"] = "tissue_observable missing in the model response; set to 'unknown'"
                fixed.append(f)
            usable.append({**r, "frame_observations": fixed})
            derived.append({"clip": r["clip"], "errors": errs,
                            "frames_set_unknown": [f["label"] for f in fixed if f.get("derived")]})
        else:
            unresolved.append({"clip": r["clip"], "status": r["status"], "errors": errs, "error": r.get("error")})
    return usable, derived, unresolved


def claims_of(rec):
    """Every temporal claim of one event with its supporting span (surgery seconds) and weakness."""
    meta = {f["label"]: f for f in rec["frames"]}
    order = [f["label"] for f in rec["frames"]]
    out = []

    def span(labels, comparative):
        labels = [l for l in labels if l in meta]
        if not labels:
            return None
        idx = sorted(order.index(l) for l in labels)
        weak = None
        if comparative and len(idx) < 2:
            weak = "comparative claim citing one frame"
            if idx[0] > 0:                                    # its comparison context is the previous frame
                idx = [idx[0] - 1] + idx
        return {"frames": [order[i] for i in idx], "start_s": meta[order[idx[0]]]["surgery_time_s"],
                "end_s": meta[order[idx[-1]]]["surgery_time_s"], "weak": weak}

    for t in rec["temporal_observations"]:
        for kind in COMPARATIVE:
            for c in t.get(kind) or []:
                if not isinstance(c, dict):
                    continue
                s = span(c.get("frames") or [], True)
                text = c.get("description") or c.get("explanation")
                if kind == "possible_explanations":
                    text = f"[{c.get('type')}] {text}"
                if s:
                    out.append({"kind": kind, "text": text, **s})
        act = t.get("activity") or {}
        for a in act.get("actions") or []:
            if isinstance(a, dict):
                s = span(a.get("frames") or [], False)
                if s:
                    out.append({"kind": "action", "text": f"{a.get('action')} ({a.get('certainty')})", **s})
        lo, hi = t["surgery_interval_s"]
        summary = {k: act.get(k) for k in ("interaction_region", "progression", "same_structure_focus")}
        summary["camera_movement"] = t.get("camera_movement")
        out.append({"kind": "event_summary", "text": json.dumps(summary), "frames": t["labels"], "start_s": lo,
                    "end_s": hi, "weak": None})
        for u in t.get("uncertainties") or []:
            out.append({"kind": "uncertainty", "text": u, "frames": t["labels"], "start_s": lo, "end_s": hi,
                        "weak": None})
    prev = None
    for f in rec["frame_observations"]:                     # change_from_previous compares with the previous frame
        c = f.get("change_from_previous")
        if prev is not None and c and str(c).strip().lower() not in ("first frame", "none", "n/a"):
            out.append({"kind": "change_from_previous", "text": c, "frames": [prev["label"], f["label"]],
                        "start_s": prev["surgery_time_s"], "end_s": f["surgery_time_s"], "weak": None})
        prev = f
    for c in out:
        c["clip"] = rec["clip"]
    return out


def interval_index(bounds, t):
    """Index of the half-open interval [b_i, b_i+1) containing t (the last interval is closed)."""
    for i in range(len(bounds) - 1):
        if bounds[i] - TOL <= t < bounds[i + 1] - TOL:
            return i
    return len(bounds) - 2 if abs(t - bounds[-1]) <= 0.5 else None


def build(case, outputs="outputs"):
    o = Path(outputs)
    cands, man = read_candidates(case, outputs)
    tl = json.load(open(o / case / "vjepa" / "v1" / "timeline.json"))
    T = round(tl["duration_s"] + tl["source_offset_frames"] / FPS, 4)
    recs = [json.loads(l) for l in open(o / case / "qwen_descriptions" / "v1" / "observations.jsonl")]
    vman = json.load(open(o / case / "qwen_descriptions" / "v1" / "manifest.json"))
    anchors = json.load(open(o / case / "anchor_frames" / "v1" / "anchors.json"))["anchors"]
    steps = json.load(open(o / case / "note_steps" / "v1" / "steps_reviewed.json"))

    checks = {
        "timeline": "recording seconds of data/<case>/raw/<case>.mp4 (30 fps)",
        "vjepa_timeline": tl["timeline"], "vjepa_source_offset_frames": tl["source_offset_frames"],
        "boundary_manifest_uses_vjepa_timeline": Path(man["timeline_source"]).resolve()
        == (o / case / "vjepa" / "v1" / "timeline.json").resolve(),
        "boundary_duration_matches_timeline": abs(man["video_duration_s"] - tl["duration_s"]) < 0.01,
        "analysis_video_s": [0.0, T],
        "candidates_within_video": all(0 < c["time_s"] < T for c in cands),
        "observation_frames_within_video": all(0 <= f["surgery_time_s"] <= T for r in recs for f in r["frames"]),
        "observation_times_match_frames": all(abs(f["surgery_time_s"] - f["surgery_frame"] / FPS) < 1e-3
                                              for r in recs for f in r["frames"]),
        "anchor_times_match_recording_frames": all(abs(a["surgery_time_s"] - a["recording_frame"] / FPS) < 1e-3
                                                   for a in anchors),
        "anchors_within_video": all(0 <= a["surgery_time_s"] <= T for a in anchors),
        "observation_prompt": vman["prompt"]["version"],
        "note_steps": {"file": "steps_reviewed.json", "status": steps["status"], "n": len(steps["steps"]),
                       "provenance": steps["provenance"]["type"]},
        "observed_events": len(recs), "events_in_case": vman["coverage"]["events_in_case"],
    }
    checks["ok"] = all(checks[k] for k in ("boundary_manifest_uses_vjepa_timeline", "boundary_duration_matches_timeline",
                                           "candidates_within_video", "observation_frames_within_video",
                                           "observation_times_match_frames", "anchor_times_match_recording_frames",
                                           "anchors_within_video")) \
        and checks["observation_prompt"] == "observe_v2" and steps["status"] == "ok"

    usable, derived, unresolved = derive_records(recs)
    bounds = [0.0] + [c["time_s"] for c in cands] + [T]
    ivs = [{"id": f"I{i:03d}", "start_s": bounds[i], "end_s": bounds[i + 1],
            "duration_s": round(bounds[i + 1] - bounds[i], 4), "frames": [], "claims": [], "weak_claims": []}
           for i in range(len(bounds) - 1)]
    trans = [{"candidate_s": c["time_s"], "left": ivs[i]["id"], "right": ivs[i + 1]["id"], "claims": []}
             for i, c in enumerate(cands)]
    for r in usable:
        meta = {f["label"]: f for f in r["frames"]}
        for f in r["frame_observations"]:
            i = interval_index(bounds, f["surgery_time_s"])
            m = meta[f["label"]]
            ivs[i]["frames"].append({"clip": r["clip"], "label": f["label"], "frame_id": f["frame_id"],
                                     "source": f["source"], "time_s": f["surgery_time_s"], "usable": m["usable"],
                                     **{k: f.get(k) for k in FRAME_FIELDS},
                                     **({"derived": f["derived"]} if f.get("derived") else {})})
        for c in claims_of(r):
            a, b = interval_index(bounds, c["start_s"]), interval_index(bounds, c["end_s"])
            if a == b:
                ivs[a]["weak_claims" if c["weak"] else "claims"].append(c)
            else:                                            # crosses candidates a .. b-1: transition evidence
                for j in range(a, b):
                    trans[j]["claims"].append(c)
    for iv in ivs:
        iv["frames"].sort(key=lambda f: f["time_s"])
        fr = [f for f in iv["frames"] if f["usable"] and f.get("tissue_observable") != "no"]
        state = lambda f: {k: f.get(k) for k in ("time_s", "clip", "label", "tissue", "cavities_openings")}
        iv["initial_state"] = state(fr[0]) if fr else None
        iv["final_state"] = state(fr[-1]) if len(fr) > 1 else None
        covered = sum(max(0.0, min(r["event"]["end_s"], iv["end_s"]) - max(r["event"]["start_s"], iv["start_s"]))
                      for r in usable)
        iv["coverage"] = {"frames": len(iv["frames"]), "usable_frames": sum(f["usable"] for f in iv["frames"]),
                          "evidence_frames": len(fr),
                          "tissue_observable": {v: sum(f.get("tissue_observable") == v for f in iv["frames"])
                                                for v in ("yes", "partly", "no", "unknown")},
                          "observed_event_fraction": round(min(1.0, covered / iv["duration_s"]), 3),
                          "claims": len(iv["claims"]), "weak_claims": len(iv["weak_claims"])}
        iv["has_usable_evidence"] = bool(fr)
        iv["flags"] = ([] if fr else ["no usable frame observation (missing evidence, not evidence of absence)"]) + \
            (["contains derived tissue_observable=unknown"] if any(f.get("derived") for f in iv["frames"]) else [])
    return {"case": case, "schema_version": 1, "checks": checks, "candidates": cands, "intervals": ivs,
            "transitions": trans, "derived_records": derived, "unresolved_records": unresolved,
            "rules": __doc__.split("\n\n", 2)[2].strip(),
            "coverage": {"intervals": len(ivs), "with_usable_evidence": sum(i["has_usable_evidence"] for i in ivs),
                         "without_usable_evidence": [i["id"] for i in ivs if not i["has_usable_evidence"]],
                         "frames": sum(len(i["frames"]) for i in ivs),
                         "interval_claims": sum(len(i["claims"]) for i in ivs),
                         "weak_claims": sum(len(i["weak_claims"]) for i in ivs),
                         "transition_claims": sum(len(t["claims"]) for t in trans)}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v1")
    a = p.parse_args()
    for case in a.cases:
        ev = build(case, a.outputs)
        out = Path(a.outputs) / case / "reasoning" / a.run
        out.mkdir(parents=True, exist_ok=True)
        json.dump(ev, open(out / "evidence.json", "w"), indent=1)
        print(f"{case}: checks ok={ev['checks']['ok']} · {json.dumps(ev['coverage'])} · derived "
              f"{[d['clip'] for d in ev['derived_records']]} · unresolved {ev['unresolved_records']}")


if __name__ == "__main__":
    main()
