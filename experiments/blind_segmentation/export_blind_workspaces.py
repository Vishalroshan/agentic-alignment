"""Export isolated, evidence-only workspaces for a blind agentic segmentation experiment.

    python experiments/blind_segmentation/export_blind_workspaces.py --cases case_a case_b \
        --out agentic_segmentation_blind --admin agentic_segmentation_blind_admin

Writes A0_numerical/, A1_semantic/ and A2_note_guided/ (each self-contained: README.md, DATA_DICTIONARY.md,
case_<X>/, analysis/, predictions/) and, OUTSIDE them, the admin directory: alias map, source provenance
with SHA-256, validation results and sandbox instructions. Only the allowlisted artifacts below are read;
annotations, evaluations, predictions, compatibility scores and alignment code are never read or copied.
Case names (which contain the surgery date) are replaced by aliases in every ID. Run with the repository
root as the working directory, in an environment with NumPy (tis_seg).
"""
import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common" / "src"))
from alignment_common.legacy_cache import load_full_scene  # noqa: E402

ALIAS_SEED = 20261208
FIXED_BOUNDARIES = 10
CONFIGS = {"A0_numerical": ("numerical",), "A1_semantic": ("numerical", "semantic"),
           "A2_note_guided": ("numerical", "semantic", "note")}
ALLOW = {   # (source path relative to outputs/<case>/ unless absolute-from-repo, evidence group)
    "boundary_proposals/v1/boundary_peaks.csv": "numerical",
    "boundary_proposals/v1/boundary_scores.csv": "numerical",
    "boundary_proposals/v1/inference_manifest.json": "numerical",
    "vjepa/v1/timeline.json": "numerical",
    "vjepa/v1/units.json": "numerical",
    "vjepa/v1/emb": "numerical",
    "anchor_frames/v1/anchors.json": "numerical",
    "dino_embeddings/v1/features.npz": "numerical",
    "dino_embeddings/v1/similarities.npz": "numerical",
    "dino_embeddings/v1/consecutive_similarity.csv": "numerical",
    "dino_embeddings/v2/features.npz": "numerical",
    "dino_embeddings/v2/similarities.npz": "numerical",
    "dino_embeddings/v2/consecutive_similarity.csv": "numerical",
    "qwen_descriptions/v1/observations.jsonl": "semantic",
    "qwen_descriptions/v1/manifest.json": "semantic",
    "note_steps/v1/steps_reviewed.json": "note",
}
REPO_ALLOW = {"qwen_descriptions/prompts/observe_v2.md": "semantic"}
FORBIDDEN_TOKENS = ("ground_truth", "groundtruth", "steps.json", "clip_steps", "event_clips", "evaluation",
                    "alignment_v1", "boundary_verify", "compat", "/home/", Path.home().name, "tissue_segmentation",
                    "agentic_alignment", "case_e", "case_b", "case_c", "case_a", "case_d")
MISSING_TISSUE = re.compile(r"^F\d+: missing \['tissue_observable'\]$")
VJEPA_MODEL = {"model": "V-JEPA 2.1 ViT-L/16, 384 px", "sampling": "4 FPS, 64-frame windows, 2-frame tubelets",
               "token_handling": "static field-of-view token removal, BF16", "trajectory": "full-scene mean-pooled embedding per tubelet, L2-normalised"}
DINO_MODEL = {"model": "DINOv2 ViT-B/14 with registers (dinov2_vitb14_reg)", "input": "square crop of the view circle, 644 px, 46x46 patches",
              "global": "mean of patch tokens >= 50% inside the field of view", "anatomy": "same, excluding patches >= 30% covered by the instrument mask",
              "local": "patches inside an activity region of interest around the instrument tip (registered tip history, else the anchor's own tip)"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def anon(obj, case, alias):
    """Replace the case name in every string (IDs carry it); works on nested JSON-like objects."""
    if isinstance(obj, str):
        return obj.replace(case, alias)
    if isinstance(obj, list):
        return [anon(x, case, alias) for x in obj]
    if isinstance(obj, dict):
        return {k: anon(v, case, alias) for k, v in obj.items()}
    return obj


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def npz_anon(src, dst, case, alias, rename=None):
    z = np.load(src, allow_pickle=False)
    out = {}
    for k in z.files:
        a = z[k]
        if a.dtype.kind == "U":
            a = np.array([s.replace(case, alias) for s in a.ravel()]).reshape(a.shape) if a.ndim else np.array(str(a).replace(case, alias))
        out[k] = a
    for k, v in (rename or {}).items():
        out[k] = np.array(v)
    np.savez_compressed(dst, **out)


def derived_observations(recs):
    """Validated downstream view: invalid records whose only errors are missing tissue_observable get
    tissue_observable = 'unknown' (provenance noted); other records unchanged; raw responses dropped."""
    out = []
    for r in recs:
        errs = [e for b in r.get("batches", []) for e in b.get("errors", [])]
        derived = r["status"] == "invalid" and errs and all(MISSING_TISSUE.match(e) for e in errs)
        fo = []
        for f in r.get("frame_observations", []):
            f = dict(f)
            if derived and f.get("tissue_observable") is None:
                f["tissue_observable"] = "unknown"
                f["derived"] = "tissue_observable missing in the model response; set to 'unknown' downstream"
            fo.append(f)
        out.append({
            "event_id": r["clip"], "status": r["status"],
            "downstream_status": "ok" if r["status"] == "ok" else ("ok (derived: tissue_observable unknown)" if derived else r["status"]),
            "event": r["event"], "coverage": r["coverage"],
            "frames": [{k: v for k, v in f.items() if k not in ("image", "video")} for f in r["frames"]],
            "frame_observations": fo, "temporal_observations": r.get("temporal_observations", []),
            "validation": [{"labels": b["labels"], "json": b.get("json"), "errors": b.get("errors", []),
                            "warnings": b.get("warnings", []), "hit_max_tokens": b.get("hit_max_tokens")}
                           for b in r.get("batches", [])]})
    return out


def collect(case, outputs, repo):
    """Read allowlisted sources for one case -> (evidence dict by group, provenance)."""
    o = Path(outputs) / case
    prov = {}
    for rel in ALLOW:
        p = o / rel
        prov[rel] = {"sha256": sha(p)} if p.is_file() else {"files": sorted(x.name for x in p.iterdir())}
    # provenance checks: no allowlisted source manifest refers to annotation artifacts
    texts = [(o / r).read_text() for r in ALLOW if r.endswith((".json", ".jsonl"))]
    hits = [t for t in ("ground_truth", "clip_steps", "event_clips") for x in texts if t in x]
    if hits:
        raise SystemExit(f"{case}: allowlisted sources mention annotation artifacts {sorted(set(hits))}; refusing to export")
    man = json.load(open(o / "boundary_proposals/v1/inference_manifest.json"))
    tl = json.load(open(o / "vjepa/v1/timeline.json"))
    if tl["source_offset_frames"] or man["source_offset_frames"]:
        raise SystemExit(f"{case}: processed video is not the recording; timestamps would need an offset")
    t_emb, X = load_full_scene(o / "vjepa/v1")
    vman = json.load(open(o / "qwen_descriptions/v1/manifest.json"))
    return {"o": o, "man": man, "tl": tl, "t_emb": t_emb, "X": X.astype(np.float32),
            "peaks": list(csv.DictReader(open(o / "boundary_proposals/v1/boundary_peaks.csv"))),
            "scores": list(csv.DictReader(open(o / "boundary_proposals/v1/boundary_scores.csv"))),
            "anchors": json.load(open(o / "anchor_frames/v1/anchors.json")),
            "obs": [json.loads(l) for l in open(o / "qwen_descriptions/v1/observations.jsonl")], "vman": vman,
            "steps": json.load(open(o / "note_steps/v1/steps_reviewed.json")),
            "prompt": (Path(repo) / "qwen_descriptions/prompts/observe_v2.md").read_text()}, prov


def export_case(ev, case, alias, groups, d):
    o, T = ev["o"], round(ev["tl"]["duration_s"], 4)
    for sub in ("vjepa", "anchors", "dino") + (("observations",) if "semantic" in groups else ()) + (("operative_note",) if "note" in groups else ()):
        (d / sub).mkdir(parents=True, exist_ok=True)
    # V-JEPA
    peaks = sorted(ev["peaks"], key=lambda r: int(r["rank"]))
    write_csv(d / "vjepa/candidates.csv", [{"candidate_id": f"K{int(r['rank']):03d}", **r} for r in peaks],
              ["candidate_id", "rank", "time_s", "frame", "raw_rbf_mmd", "percentile", "n_left", "n_right"])
    write_csv(d / "vjepa/change_scores.csv", ev["scores"], ["time_s", "frame", "rbf_mmd", "n_left", "n_right", "support_fraction"])
    np.savez_compressed(d / "vjepa/embeddings.npz", time_s=ev["t_emb"], embedding=ev["X"])
    m = ev["man"]
    json.dump({**VJEPA_MODEL, "timeline": "seconds from the start of the video (30 FPS)", "video_start_s": 0.0, "video_end_s": T,
               "n_frames": ev["tl"]["n_frames"], "fps": ev["tl"]["fps"],
               "boundary_proposals": {k: m[k] for k in ("score", "window_seconds", "bandwidth_multiplier", "case_median_distance", "sigma",
                                                        "nms_seconds", "min_support_fraction", "grid_seconds", "traj_dt",
                                                        "expected_samples_per_side", "required_samples_per_side", "n_candidates",
                                                        "n_scored", "n_nms_peaks")},
               "candidates_note": "candidates.csv lists every NMS peak of the dense score (all retained); rank orders them by raw_rbf_mmd; percentile is the peak's percentile among all scored grid points"},
              open(d / "vjepa/settings.json", "w"), indent=1)
    # anchors and events
    f1 = np.load(o / "dino_embeddings/v1/features.npz")
    f2 = np.load(o / "dino_embeddings/v2/features.npz")
    ids = [a["anchor_id"] for a in ev["anchors"]["anchors"]]
    assert list(f1["anchor_id"]) == ids == list(f2["anchor_id"])
    usable = {f["frame_id"]: f["usable"] for r in ev["obs"] for f in r["frames"]}
    anchors = []
    for i, a in enumerate(ev["anchors"]["anchors"]):
        t = a["tracking"]
        anchors.append(anon({"anchor_index": i, "anchor_id": a["anchor_id"], "event_id": a["clip"], "surgery_time_s": a["surgery_time_s"],
                             "event_time_s": a["clip_time_s"], "event_frame": a["clip_frame"], "proxy_frame": a["proxy_frame"], "proxy_fps": a["proxy_fps"],
                             "frame_usable": usable.get(a["anchor_id"]), "tool_mask_status": a["tool_mask_status"],
                             "feature_valid": {"global": bool(f1["full_valid"][i]), "anatomy": bool(f1["anatomy_valid"][i]), "local": bool(f2["local_valid"][i])},
                             "local_feature_source": str(f2["local_source"][i]), "local_feature_reason": str(f2["local_reason"][i]) or None,
                             "selection_reason": a["selection_reason"], "segment": a["segment"], "case_segment_group": a["case_segment_group"],
                             "tracking": {k: t.get(k) for k in ("ref_index", "base", "base_err_px", "link", "frame_status")},
                             "run_c_reference": a["run_c_reference"], "problems": a["problems"]}, case, alias))
    json.dump({"order": "anchor_index = row in every DINO array and matrix; time order", "anchors": anchors,
               "events_without_anchors": ev["anchors"]["clips_without_anchors"]}, open(d / "anchors/anchors.json", "w"), indent=1)
    nanc = {}
    for a in anchors:
        nanc[a["event_id"]] = nanc.get(a["event_id"], 0) + 1
    events = [{"event_id": r["clip"], "start_s": r["event"]["start_s"], "end_s": round(r["event"]["end_s"] + 1 / 30, 4),
               "duration_s": round(r["event"]["n_frames"] / 30, 4), "n_frames": r["event"]["n_frames"], "n_anchors": nanc.get(r["clip"], 0)} for r in ev["obs"]]
    write_csv(d / "anchors/events.csv", events, list(events[0]))
    # DINO
    npz_anon(o / "dino_embeddings/v1/features.npz", d / "dino/v1_features.npz", case, alias)
    npz_anon(o / "dino_embeddings/v1/similarities.npz", d / "dino/v1_similarities.npz", case, alias)
    npz_anon(o / "dino_embeddings/v2/features.npz", d / "dino/v2_features.npz", case, alias, {"global_features": "v1_features.npz"})
    npz_anon(o / "dino_embeddings/v2/similarities.npz", d / "dino/v2_similarities.npz", case, alias)
    for v in ("v1", "v2"):
        rows = [anon(r, case, alias) for r in csv.DictReader(open(o / f"dino_embeddings/{v}/consecutive_similarity.csv"))]
        write_csv(d / f"dino/{v}_consecutive.csv", rows, list(rows[0]))
    # observations
    obs_n = 0
    if "semantic" in groups:
        obs = anon(derived_observations(ev["obs"]), case, alias)
        with open(d / "observations/observations.jsonl", "w") as fh:
            for r in obs:
                fh.write(json.dumps(r) + "\n")
        obs_n = len(obs)
        (d / "observations/observe_v2_prompt.md").write_text(ev["prompt"])
    # operative note
    if "note" in groups:
        st = ev["steps"]
        keep = ("step_id", "step_name", "anatomical_target", "description", "actions", "instruments", "spatial_details",
                "expected_anatomical_change", "endoscope_angle_degrees", "uncertainties")
        json.dump({"source": "steps extracted from the dictated operative note and manually reviewed against its text",
                   "fact_vs_inference": "actions, instruments, spatial details and endoscope angles are documented in the note; step names, "
                                        "anatomical targets and expected changes are concise interpretations; 'uncertainties' records "
                                        "presumed transcription errors and uncertain grouping",
                   "steps": [{k: s[k] for k in keep} for s in st["steps"]],
                   "excluded_preparation": st["excluded_preparation"], "global_uncertainties": st["global_uncertainties"]},
                  open(d / "operative_note/steps_from_note.json", "w"), indent=1)
    # chronological index
    idx = [{"time_s": 0.0, "kind": "video_start", "id": "", "detail": ""}, {"time_s": T, "kind": "video_end", "id": "", "detail": ""}]
    idx += [{"time_s": e["start_s"], "kind": "event_start", "id": e["event_id"], "detail": f"n_anchors={e['n_anchors']}"} for e in events]
    idx += [{"time_s": e["end_s"], "kind": "event_end", "id": e["event_id"], "detail": ""} for e in events]
    idx += [{"time_s": a["surgery_time_s"], "kind": "anchor", "id": a["anchor_id"], "detail": f"anchor_index={a['anchor_index']};event={a['event_id']}"} for a in anchors]
    idx += [{"time_s": float(r["time_s"]), "kind": "candidate", "id": f"K{int(r['rank']):03d}", "detail": f"rank={r['rank']};raw_rbf_mmd={float(r['raw_rbf_mmd']):.4f}"} for r in peaks]
    if "semantic" in groups:
        idx += [{"time_s": f["surgery_time_s"], "kind": "observed_frame", "id": f["frame_id"],
                 "detail": f"event={r['event_id']};label={f['label']};source={f['source']};usable={f['usable']}"} for r in obs for f in r["frames"]]
    order = {"video_start": 0, "event_start": 1, "candidate": 2, "anchor": 3, "observed_frame": 4, "event_end": 5, "video_end": 6}
    idx.sort(key=lambda r: (r["time_s"], order[r["kind"]]))
    write_csv(d / "chronological_index.csv", [anon(r, case, alias) for r in idx], ["time_s", "kind", "id", "detail"])
    # manifest
    st = {s: sum(r["status"] == s for r in ev["obs"]) for s in ("ok", "invalid", "failed")}
    src = {}
    for r in ev["obs"]:
        for f in r["frames"]:
            src[f["source"]] = src.get(f["source"], 0) + 1
    files = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
    man = {"case_id": alias, "video_start_s": 0.0, "video_end_s": T, "duration_s": T, "fps": 30.0,
           "n_events": len(events), "n_anchors": len(anchors), "n_candidate_boundaries": len(peaks),
           "n_vjepa_embedding_rows": int(len(ev["t_emb"])), "evidence_types": sorted(groups),
           "coverage": {"events_without_anchors": len(ev["anchors"]["clips_without_anchors"]),
                        "dino_valid": {"global": int(f1["full_valid"].sum()), "anatomy": int(f1["anatomy_valid"].sum()), "local": int(f2["local_valid"].sum())},
                        **({"observations": {"events": obs_n, "status": st, "frames_by_source": src,
                                             "frames_not_usable": sum(not f["usable"] for r in ev["obs"] for f in r["frames"])}} if "semantic" in groups else {}),
                        **({"note_steps": len(ev["steps"]["steps"])} if "note" in groups else {})},
           "settings": {"vjepa": "vjepa/settings.json", "dino": DINO_MODEL,
                        **({"observations": {"model": "Qwen3.5-9B (INT8 language model, greedy, thinking off)", "prompt": "observations/observe_v2_prompt.md",
                                             "frames_per_request_max": 12, "image_resolution": "1280x720 frames (supplementary/fallback decoded and resized)"}} if "semantic" in groups else {})},
           "known_limitations": [
               "Event clips are the pre-cut video segments on which anchors and observations were extracted; how their cut points were chosen is not documented.",
               "Anchors exist only where the upstream tracker selected references; some events have none (events_without_anchors).",
               "DINO features are missing (NaN, valid=false) where no tool mask (anatomy) or no reliable tip (local) was available.",
               "V-JEPA candidates lie on a 2 s grid after 8 s non-maximum suppression.",
           ] + (["Observations are automatic descriptions of a few frames per event and may be imprecise; two events have frames whose "
                 "tissue_observable was missing in the model response and is set to 'unknown' (see downstream_status)."] if "semantic" in groups else []),
           "experiment": {"fixed_count_target_internal_boundaries": FIXED_BOUNDARIES,
                          "fixed_count_note": "experimental prediction budget; it is NOT the true number of boundaries",
                          "unconstrained_prediction_permitted": True},
           "files_sha256": {f: sha(d / f) for f in files}}
    json.dump(man, open(d / "manifest.json", "w"), indent=1)
    return man


def readme(config, groups):
    ev = {"numerical": "V-JEPA change scores, candidate boundaries and embeddings; anchor metadata; DINOv2 anchor features and similarity matrices",
          "semantic": "structured visual observations of every event (frame descriptions and temporal claims)",
          "note": "steps extracted from the operative note, in documented order"}
    return f"""# Blind surgical video segmentation: {config}

Two endoscopic sinus surgery videos, `case_A` and `case_B`. Task: segment each video into surgical steps by
predicting the timestamps of the boundaries between consecutive steps, using only the evidence in this directory.

Evidence provided:
{chr(10).join(f'- {ev[g]}' for g in groups)}

No video, images or annotations are provided. See `DATA_DICTIONARY.md` for every file, array and convention.

## Predictions

For each case write two files to `predictions/`:
- `<case>_fixed.json`: exactly {FIXED_BOUNDARIES} internal boundaries. This is an experimental prediction budget,
  not the true number of boundaries.
- `<case>_unconstrained.json`: as many boundaries as the evidence supports.

Format: `{{"case_id": "case_A", "boundaries_s": [t1, t2, ...], "notes": "..."}}` with times in seconds from the
start of the video, strictly increasing, inside (0, video_end_s). Optional extra keys (per-boundary confidence,
segment descriptions, evidence used) are welcome.

Use `analysis/` for scripts and intermediate results. Input directories are read-only. Develop your own analysis;
nothing here recommends a method or a candidate.
"""


def dictionary(groups):
    s = """# Data dictionary

All times are **seconds from the start of the video** (30 FPS; frame = round(time x 30)). Each case directory is
independent; IDs never repeat across cases. Missing values are NaN in arrays and empty cells in CSV; they are never
replaced by zeros. `manifest.json` lists every file with its SHA-256, counts, coverage and extraction settings.

## chronological_index.csv
`time_s, kind, id, detail`, sorted by time. kinds: `video_start`, `video_end`, `event_start`, `event_end`,
`candidate` (V-JEPA candidate boundary), `anchor` (reference frame with DINO features)""" + (", `observed_frame` (frame described in observations)" if "semantic" in groups else "") + """.

## vjepa/
- `change_scores.csv`: dense change score on a 2 s grid. `rbf_mmd` = RBF maximum mean discrepancy between the
  V-JEPA embeddings in the 16 s before and after `time_s` (empty where either side had too few valid samples);
  `n_left`, `n_right` = samples used; `support_fraction` = share of the expected samples present.
- `candidates.csv`: every local maximum kept by 8 s non-maximum suppression (all retained, none removed).
  `candidate_id` (K###, by rank), `rank` (1 = largest `raw_rbf_mmd`), `time_s`, `frame`, `raw_rbf_mmd`,
  `percentile` (among all scored grid points), `n_left`, `n_right`.
- `embeddings.npz`: `time_s` float64 (N,), the midpoint time of each valid tubelet; `embedding` float32 (N, 1024),
  L2-normalised V-JEPA full-scene vectors (the representation the change score uses).
- `settings.json`: model, sampling and change-score parameters; `video_start_s`, `video_end_s`.

## anchors/
- `anchors.json`: `anchors` in time order. `anchor_index` is the row of this anchor in every DINO array and matrix.
  Fields: `anchor_id`, `event_id`, `surgery_time_s`, `event_time_s` (seconds from the event start), `event_frame`,
  `proxy_frame`/`proxy_fps` (15 FPS proxy the frame came from), `frame_usable` (brightness/sharpness check; null if
  not checked), `tool_mask_status` (`present`, `no_mask_at_frame`, `no_mask_cache_for_clip`), `feature_valid`
  (global / anatomy / local), `local_feature_source` (`history` = region from the registered tip history,
  `anchor_tip` = from this frame's own tip, `none`), `local_feature_reason`, and upstream tracker metadata:
  `selection_reason`, `segment` (reference segment within the event), `case_segment_group` (group of events the
  tracker linked as the same view; null if none), `tracking` (reference index, base frame, registration error in
  px, link, frame status) and `run_c_reference` (the tracker's reference-selection scores). `events_without_anchors`.
- `events.csv`: `event_id, start_s, end_s, duration_s, n_frames, n_anchors`. Events tile the video in order;
  `end_s` is the end of the event's last frame.

## dino/
DINOv2 features of the anchor frames (see `manifest.json` settings). Row i of every array = `anchor_index` i.
- `v1_features.npz`: `anchor_id` (N,), `clip` (event_id), `surgery_time_s`, `recording_frame`, `full` (N, 768)
  global feature, `anatomy` (N, 768) instrument-excluded feature, `full_valid`, `anatomy_valid` (bool),
  `n_fov_patches`, `n_tool_patches` (-1 = no mask), `tool_mask_status`. Invalid rows are NaN.
- `v1_similarities.npz`: `anchor_id`, `full` and `anatomy` (N, N) cosine similarity between every pair of anchors
  (distance = 1 - cosine), NaN rows/columns for invalid anchors; `full_valid`, `anatomy_valid`.
- `v2_features.npz`: `local` (N, 768) activity-region feature, `local_valid`, `local_source`, `local_reason`,
  `n_tips`, `n_roi_patches`, `roi_frac_of_view_radius`, `global_features` (= v1_features.npz).
- `v2_similarities.npz`: `local` (N, N) cosine similarity, `local_valid`.
- `v1_consecutive.csv` / `v2_consecutive.csv`: one row per adjacent anchor pair: anchor IDs, events, `same_clip`
  (same event), times, `dt_s` (time gap), cosine and distance per feature (empty where unavailable).
Cosine similarity of L2-normalised features: 1 = identical, lower = less similar; the matrices let you measure the
coherence of any set of anchors, not only neighbours.
"""
    if "semantic" in groups:
        s += """
## observations/
- `observations.jsonl`: one line per event, in time order. `event_id`, `status` (as extracted), `downstream_status`
  (`ok`, or `ok (derived: tissue_observable unknown)` where missing values were set to `unknown`; such frames carry
  a `derived` note), `event` (start/end frame and seconds), `coverage`, and:
  - `frames`: the frames described, labelled F1..Fn in time order: `label`, `frame_id` (= `anchor_id` when `source`
    is `run_c_anchor`), `source` (`run_c_anchor`; `supplementary_start`/`supplementary_end` = first/last usable event
    frame added when the nearest anchor was > 1 s away; `fallback` = 5 evenly spread usable frames for events
    without anchors), `clip_frame`, `clip_time_s`, `surgery_frame`, `surgery_time_s`, `usable`, `anchor_problems`.
  - `frame_observations`: per frame `tissue`, `cavities_openings`, `instrument` (`entry`, `interaction_region`, or
    null), `blood` (none/minor/moderate/heavy), `visibility`, `tissue_observable` (yes/partly/no/unknown),
    `change_from_previous` (compared with the previous frame of the same event), `batch`.
  - `temporal_observations`: one per request (events with > 12 frames were split into requests sharing one frame;
    `labels`, `frame_ids`, `interval_s` (event-relative) and `surgery_interval_s` give each request's support).
    `observed_changes`, `possible_explanations` (typed hypotheses: camera_movement, displacement, removal,
    creation, bleeding, instrument_occlusion, other), `persistent_structures`, `camera_movement`, `activity`
    (`interaction_region`, `actions` with type and certainty, `progression`, `same_structure_focus`),
    `uncertainties`, and `supporting_evidence` (every claim with its cited frames, frame IDs and intervals).
  - `validation`: per request, JSON parse mode, errors and warnings (e.g. values outside the listed enums).
  Citations: a claim's `frames` are labels of that event's `frames`; resolve them to `frame_id` and
  `surgery_time_s` there. Observed changes and persistent structures citing a single frame have little temporal
  support. Observed descriptions and inferred explanations are separate fields. A missing observation is not
  evidence that something did not happen.
- `observe_v2_prompt.md`: the instructions the describing model received (field definitions and enums).
"""
    if "note" in groups:
        s += """
## operative_note/
- `steps_from_note.json`: `steps` in documented order (`step_id`, `step_name`, `anatomical_target`, `description`, `actions`,
  `instruments`, `spatial_details`, `expected_anatomical_change`, `endoscope_angle_degrees`, `uncertainties`),
  `excluded_preparation` (documented preparatory activities) and `global_uncertainties`. `fact_vs_inference` says
  which fields are documented and which interpret. The note describes the operation; the video may not show every
  step, and may show activity the note does not list.
"""
    return s


def validate(root, cases_alias, src):
    """Programmatic checks of the exported workspaces -> list of (check, ok, detail)."""
    res = []
    add = lambda name, ok, detail="": res.append({"check": name, "ok": bool(ok), "detail": detail})
    for config, groups in CONFIGS.items():
        cd = root / config
        add(f"{config}: no symlinks", not any(p.is_symlink() for p in cd.rglob("*")))
        for alias in cases_alias:
            d, ev = cd / alias, src[alias]
            man = json.load(open(d / "manifest.json"))
            T = man["video_end_s"]
            idx = list(csv.DictReader(open(d / "chronological_index.csv")))
            add(f"{config}/{alias}: index times within video", all(0 <= float(r["time_s"]) <= T + 1e-6 for r in idx))
            cand = sorted(float(r["time_s"]) for r in csv.DictReader(open(d / "vjepa/candidates.csv")))
            add(f"{config}/{alias}: candidates match source", cand == sorted(float(r["time_s"]) for r in ev["peaks"]), f"{len(cand)} candidates")
            add(f"{config}/{alias}: candidates within video", all(0 < t < T for t in cand))
            emb = np.load(d / "vjepa/embeddings.npz")
            add(f"{config}/{alias}: embeddings time-indexed within video", emb["time_s"].shape[0] == emb["embedding"].shape[0]
                and 0 <= emb["time_s"].min() and emb["time_s"].max() <= T, str(emb["embedding"].shape))
            an = json.load(open(d / "anchors/anchors.json"))["anchors"]
            f1, s1 = np.load(d / "dino/v1_features.npz"), np.load(d / "dino/v1_similarities.npz")
            f2, s2 = np.load(d / "dino/v2_features.npz"), np.load(d / "dino/v2_similarities.npz")
            ids = [a["anchor_id"] for a in an]
            add(f"{config}/{alias}: anchor IDs match feature and matrix order",
                ids == list(f1["anchor_id"]) == list(s1["anchor_id"]) == list(f2["anchor_id"]) == list(s2["anchor_id"]) and [a["anchor_index"] for a in an] == list(range(len(an))))
            n = len(ids)
            for k, m in (("full", s1["full"]), ("anatomy", s1["anatomy"]), ("local", s2["local"])):
                ok = m.shape == (n, n) and np.allclose(m, m.T, atol=1e-5, equal_nan=True)
                add(f"{config}/{alias}: {k} matrix {n}x{n} symmetric", ok)
            src_f1 = np.load(ev["o"] / "dino_embeddings/v1/features.npz")
            src_f2 = np.load(ev["o"] / "dino_embeddings/v2/features.npz")
            add(f"{config}/{alias}: validity flags and NaNs preserved",
                (f1["full_valid"] == src_f1["full_valid"]).all() and (f1["anatomy_valid"] == src_f1["anatomy_valid"]).all()
                and (f2["local_valid"] == src_f2["local_valid"]).all() and np.array_equal(np.isnan(f1["anatomy"]), np.isnan(src_f1["anatomy"]))
                and np.array_equal(np.isnan(f2["local"]), np.isnan(src_f2["local"])))
            add(f"{config}/{alias}: anchor times within video", all(0 <= a["surgery_time_s"] <= T for a in an))
            has_obs, has_note = (d / "observations").exists(), (d / "operative_note").exists()
            add(f"{config}/{alias}: permitted evidence only", has_obs == ("semantic" in groups) and has_note == ("note" in groups),
                f"observations={has_obs} operative_note={has_note}")
            if has_obs:
                obs = [json.loads(l) for l in open(d / "observations/observations.jsonl")]
                anchor_ids = set(ids)
                bad_cite, bad_src = 0, 0
                for r in obs:
                    labels = {f["label"]: f for f in r["frames"]}
                    for f in r["frames"]:
                        if (f["source"] == "run_c_anchor") != (f["frame_id"] in anchor_ids):
                            bad_src += 1
                        if not 0 <= f["surgery_time_s"] <= T:
                            bad_cite += 1
                    for t in r["temporal_observations"]:
                        for c in t.get("supporting_evidence", []):
                            bad_cite += sum(l not in labels for l in c["frames"])
                            bad_cite += sum(labels[l]["frame_id"] != fid for l, fid in zip(c["frames"], c["frame_ids"]) if l in labels)
                    bad_cite += sum(f["label"] not in labels for f in r["frame_observations"])
                add(f"{config}/{alias}: frame and claim citations resolve", bad_cite == 0, f"{bad_cite} unresolved")
                add(f"{config}/{alias}: anchor vs supplementary/fallback frames distinguishable", bad_src == 0)
                add(f"{config}/{alias}: no raw model responses", not any("raw_response" in json.dumps(r) for r in obs))
        # prohibited content in every file of the configuration
        bad = []
        for p in cd.rglob("*"):
            if not p.is_file():
                continue
            if any(t in p.name for t in ("ground", "evaluation", "predictions.json", "compat", "report")):
                bad.append(f"name:{p.relative_to(cd)}")
            text = p.read_bytes()
            if p.suffix == ".npz":
                z = np.load(p)
                text = " ".join(str(z[k]) for k in z.files if z[k].dtype.kind == "U").encode()
            for tok in FORBIDDEN_TOKENS:
                if tok.encode() in text:
                    bad.append(f"{p.relative_to(cd)}:{tok}")
            if config != "A2_note_guided" and any(k in text for k in (b"step_name", b"anatomical_target", b"operative note", b"Operative note")):
                bad.append(f"{p.relative_to(cd)}:note field")
            if config == "A0_numerical" and any(k in text for k in (b"frame_observations", b"cavities_openings", b"tissue_observable")):
                bad.append(f"{p.relative_to(cd)}:semantic field")
        add(f"{config}: no prohibited files, tokens or fields", not bad, "; ".join(bad[:20]))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", default=["case_a", "case_b"])
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--out", type=Path, default=Path("agentic_segmentation_blind"))
    p.add_argument("--admin", type=Path, default=Path("agentic_segmentation_blind_admin"))
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty")
    letters = [f"case_{chr(65 + i)}" for i in range(len(a.cases))]
    shuffled = list(a.cases)
    random.Random(ALIAS_SEED).shuffle(shuffled)
    alias = dict(zip(shuffled, letters))
    src, prov = {}, {}
    for case in a.cases:
        ev, pv = collect(case, a.outputs, ".")
        src[alias[case]], prov[case] = ev, pv
    mans = {}
    for config, groups in CONFIGS.items():
        cd = a.out / config
        for sub in ("analysis", "predictions"):
            (cd / sub).mkdir(parents=True, exist_ok=True)
        (cd / "README.md").write_text(readme(config, groups))
        (cd / "DATA_DICTIONARY.md").write_text(dictionary(groups))
        for case in a.cases:
            mans[(config, alias[case])] = export_case(src[alias[case]], case, alias[case], groups, cd / alias[case])
    checks = validate(a.out, sorted(alias.values()), src)
    a.admin.mkdir(parents=True, exist_ok=True)
    json.dump({"alias_to_case": {v: k for k, v in alias.items()}, "seed": ALIAS_SEED}, open(a.admin / "alias_map.json", "w"), indent=1)
    json.dump({"allowlist": {**ALLOW, **REPO_ALLOW}, "sources": prov,
               "excluded_by_design": ["data/<case>/ground_truth/*", "configs/ground_truth_alignment.json", "outputs/<case>/evaluation/*",
                                      "outputs/<case>/sequence_alignment/*", "outputs/<case>/reasoning/*", "outputs/*evaluation*",
                                      "dino_embeddings/v2/evaluation_summary.json", "dino_embeddings/*/*.png|jpg", "anchor_frames frames and tool masks",
                                      "raw videos, clips, operative-note PDF and note.txt", "qwen_descriptions raw responses",
                                      "all module source code, prompts other than observe_v2, git metadata"]},
              open(a.admin / "provenance.json", "w"), indent=1)
    json.dump({"checks": checks, "all_ok": all(c["ok"] for c in checks)}, open(a.admin / "validation_results.json", "w"), indent=1)
    for c in checks:
        print(("OK  " if c["ok"] else "FAIL") + f" {c['check']} {c['detail']}")
    print("all checks passed" if all(c["ok"] for c in checks) else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
