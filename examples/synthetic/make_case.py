"""Write an entirely synthetic case: the inputs semantic refinement, procedural alignment and evaluation read.

    python examples/synthetic/make_case.py work/synthetic

Nothing here comes from a patient, a video or a model. The case has 12 clips of 10 s, in three planted
"steps" (regions alpha, beta, gamma: clips 1-4, 5-8, 9-12). The numerical grouping is planted over-segmented
(extra boundaries after clips 2 and 10), so the scripted model in run_example.py has merges to make.
Layout written (the same as a real case; schemas in docs/data_formats.md):

    <root>/outputs/synthetic_case/numerical_grouping/v1/{microclip_index.json, groupings.json,
                                                         vjepa_edge_scores.csv, dino_edge_scores.csv}
    <root>/outputs/synthetic_case/qwen_descriptions/v1/observations.jsonl
    <root>/outputs/synthetic_case/note_steps/v1/steps_reviewed.json
    <root>/data/synthetic_case/ground_truth/steps.json         (evaluation only)
    <root>/configs/{ground_truth_alignment.json, procedural_step_map.json}
"""
import csv
import json
import sys
from pathlib import Path

CASE = "synthetic_case"
FPS = 30.0
CLIP_S = 10.0
REGIONS = ["alpha"] * 4 + ["beta"] * 4 + ["gamma"] * 4      # planted step of each clip
NUMERICAL_EDGES = [1, 3, 7, 9]                              # edge e = junction after clip e (0-based); true: 3, 7
STEPS = [(1, "alpha"), (2, "beta"), (3, "gamma")]


def dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def observation(i, region):
    clip, t0 = f"{CASE}_clip_{i + 1:03d}", i * CLIP_S
    labels, times = ["F1", "F2", "F3"], [t0 + 1, t0 + 5, t0 + 9]
    frames = [{"label": l, "surgery_time_s": t, "usable": True, "frame_id": f"{clip}_{l}"} for l, t in zip(labels, times)]
    fo = [{"label": l, "frame_id": f"{clip}_{l}", "source": "synthetic", "surgery_time_s": t,
           "tissue": f"synthetic tissue of region {region}", "cavities_openings": "none",
           "instrument": {"entry": "synthetic", "interaction_region": f"region {region}"}, "blood": "none",
           "visibility": "clear", "tissue_observable": "yes",
           "change_from_previous": "first frame" if l == "F1" else f"region {region} slightly changed"}
          for l, t in zip(labels, times)]
    to = [{"labels": labels, "surgery_interval_s": [times[0], times[-1]],
           "observed_changes": [{"description": f"region {region} changes gradually", "frames": ["F1", "F3"]}],
           "persistent_structures": [{"description": f"region {region}", "frames": labels}],
           "possible_explanations": [], "camera_movement": "stable", "uncertainties": [],
           "activity": {"interaction_region": f"region {region}", "progression": "continuous",
                        "same_structure_focus": "yes",
                        "actions": [{"action": f"contact with region {region}", "certainty": "clear", "frames": ["F2"]}]}}]
    return {"case": CASE, "clip": clip, "status": "ok", "frames": frames, "frame_observations": fo,
            "temporal_observations": to, "batches": []}


def main(root):
    root = Path(root)
    o = root / "outputs" / CASE
    clips = [{"index": i, "clip_id": f"{CASE}_clip_{i + 1:03d}",
              "recording_start_frame": round(i * CLIP_S * FPS), "recording_end_frame": round((i + 1) * CLIP_S * FPS),
              "start_frame": round(i * CLIP_S * FPS), "end_frame": round((i + 1) * CLIP_S * FPS),
              "start_s": i * CLIP_S, "end_s": (i + 1) * CLIP_S, "duration_s": CLIP_S,
              "observations": {"file": "qwen_descriptions/v1/observations.jsonl", "line": i + 1, "status": "ok"}}
             for i in range(len(REGIONS))]
    mc = o / "numerical_grouping" / "v1"
    dump({"schema_version": 1, "case": CASE, "fps": FPS, "time_axis": "processed seconds (synthetic)",
          "recording_offset_frames": 0, "source_offset_frames": 0, "clips": clips}, mc / "microclip_index.json")
    cuts = [0] + [e + 1 for e in NUMERICAL_EDGES] + [len(clips)]
    groups = [{"group": k, "clips": [c["clip_id"] for c in clips[a:b]]} for k, (a, b) in enumerate(zip(cuts, cuts[1:]))]
    bounds = [{"edge": e, "time_s": (e + 1) * CLIP_S, "recording_time_s": (e + 1) * CLIP_S,
               "left_clip": clips[e]["clip_id"], "right_clip": clips[e + 1]["clip_id"], "status": "boundary"}
              for e in NUMERICAL_EDGES]
    dump({"schema_version": 1, "case": CASE, "hypotheses": [
        {"id": "dp:vjepa+dino", "method": "dp", "source": "vjepa+dino", "n_boundaries": len(bounds),
         "n_groups": len(groups), "boundaries": bounds, "alternatives": [], "groups": groups}]}, mc / "groupings.json")
    n_edges = len(clips) - 1
    with open(mc / "vjepa_edge_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["edge", "time_s", "k2", "insufficient"])
        for e in range(n_edges):
            w.writerow([e, (e + 1) * CLIP_S, 0.9 if e in NUMERICAL_EDGES else 0.1 + 0.01 * e, False])
    with open(mc / "dino_edge_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["edge", "time_s", "full_residual", "full_observable", "anatomy_residual", "anatomy_observable",
                    "anatomy_bridged"])
        for e in range(n_edges):
            r = -0.3 if REGIONS[e] != REGIONS[e + 1] else 0.01 * e
            w.writerow([e, (e + 1) * CLIP_S, r, True, r, True, False])
    obs = o / "qwen_descriptions" / "v1" / "observations.jsonl"
    obs.parent.mkdir(parents=True, exist_ok=True)
    obs.write_text("".join(json.dumps(observation(i, r)) + "\n" for i, r in enumerate(REGIONS)))
    dump({"case": CASE, "steps": [
        {"step_id": s, "step_name": f"Synthetic step {r}", "anatomical_target": f"region {r}",
         "description": f"Work on region {r}.", "actions": [f"contact with region {r}"], "instruments": [],
         "expected_anatomical_change": f"region {r} changes", "spatial_details": []} for s, r in STEPS]},
         o / "note_steps" / "v1" / "steps_reviewed.json")
    step_of = {r: s for s, r in STEPS}
    dump({"clips": [{"step": f"Synthetic step {r}", "phase": None, "start_seconds": REGIONS.index(r) * CLIP_S,
                     "end_seconds": (len(REGIONS) - REGIONS[::-1].index(r)) * CLIP_S} for _, r in STEPS]},
         root / "data" / CASE / "ground_truth" / "steps.json")
    dump({"schema_version": 1, "cases": {CASE: {"status": "verified"}}}, root / "configs" / "ground_truth_alignment.json")
    dump({"schema_version": 1, "cases": {CASE: {"labels": {f"Synthetic step {r}": [step_of[r]] for _, r in STEPS}}}},
         root / "configs" / "procedural_step_map.json")
    print(f"synthetic case written to {root}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "work/synthetic")
