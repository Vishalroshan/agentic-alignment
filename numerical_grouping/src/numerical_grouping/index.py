"""Unified micro-clip index over existing caches, with timestamp cross-checks.

Times: recording frame r (raw video, 30 FPS); clip_001 starts at the image-verified
`global_offset_frames`; processed (V-JEPA / "surgery") frame = r - source_offset_frames.
Every `*_s` field below is processed time unless named `recording_*`.
"""
import json
from pathlib import Path

import numpy as np
from alignment_common.constants import FPS
from alignment_common.legacy_cache import load_full_scene
from alignment_common.timeline import load_timeline, read_jsonl, unit_spans

from .scores import MIN_ROWS, VJEPA_WINDOW_S, clip_rows, context_outside_frac

ROWS_PER_WINDOW = 32        # 64 frames / tubelet 2
TOL_S = 1.5 / FPS


class TimelineMismatch(ValueError):
    pass


def check(cond, msg, checks, key):
    checks[key] = bool(cond)
    if not cond:
        raise TimelineMismatch(msg)


def load_case(case, outputs="outputs"):
    o = Path(outputs)
    checks = {}
    tc = json.load(open(o / "timeline_checks" / "v1" / f"{case}.json"))
    cache = o / case / "vjepa" / "v1"
    tl = load_timeline(cache / "timeline.json")
    off_rec, off_proc = int(tc["global_offset_frames"]), int(tl["source_offset_frames"])
    names = [Path(p["clip"]).stem for p in tc["per_clip"]]
    lens = np.array([int(p["decoded_frames"]) for p in tc["per_clip"]])
    rec_start = off_rec + np.concatenate([[0], np.cumsum(lens)[:-1]])
    proc_start = rec_start - off_proc
    check(off_rec + lens.sum() - off_proc == int(tl["n_frames"]),
          "clip spans do not tile the V-JEPA timeline", checks, "clips_tile_vjepa_timeline")
    starts_s, ends_s = proc_start / FPS, (proc_start + lens) / FPS

    # ---- V-JEPA rows: keep indices into the cached npz, never copies of the arrays
    spans, _ = unit_spans(str(cache))
    check(len(spans) == 1, "expected a single whole-video V-JEPA unit", checks, "vjepa_single_unit")
    unit = next(iter(spans))
    npz = cache / "emb" / f"{unit}.npz"
    with np.load(npz) as z:
        valid = z["valid"].astype(bool)
        fi = z["frame_idx"].astype(np.float64).reshape(-1, 2)
    t, X = load_full_scene(str(cache))
    row_index = np.flatnonzero(valid)
    t_check = (spans[unit][0] + fi[valid].mean(1)) / FPS
    check(np.all(np.diff(t_check) > 0) and np.allclose(t_check, t),
          "V-JEPA row times do not match the cache order", checks, "vjepa_row_times")
    clip_of_row = np.searchsorted(starts_s, t, "right") - 1
    clip_of_row[(t < starts_s[0]) | (t >= ends_s[-1])] = -1
    frames_clip = np.searchsorted(proc_start, fi[valid], "right") - 1
    straddling = int((frames_clip[:, 0] != frames_clip[:, 1]).sum())
    row_window = row_index // ROWS_PER_WINDOW
    rows = clip_rows(clip_of_row, len(names))
    checks["vjepa_rows_outside_clips"] = int((clip_of_row < 0).sum())
    checks["vjepa_rows_straddling_clip_edge"] = straddling
    ctx = context_outside_frac(t, row_window, rows, starts_s, ends_s, tl["n_frames"] / FPS)

    # ---- anchors and DINO features (rows of the dino_embeddings npz, same order)
    adir = o / case / "anchor_frames" / "v1"
    anchors = json.load(open(adir / "anchors.json"))["anchors"]
    f1 = np.load(o / case / "dino_embeddings" / "v1" / "features.npz")
    f2 = np.load(o / case / "dino_embeddings" / "v2" / "features.npz")
    ids = [a["anchor_id"] for a in anchors]
    check(list(f1["anchor_id"]) == ids and list(f2["anchor_id"]) == ids,
          "DINO feature order differs from anchors.json", checks, "dino_order_matches_anchors")
    name_idx = {n: i for i, n in enumerate(names)}
    anchor_clip = np.array([name_idx[a["clip"]] for a in anchors])
    rf = np.array([a["recording_frame"] for a in anchors])
    check(np.all((rf >= rec_start[anchor_clip]) & (rf < rec_start[anchor_clip] + lens[anchor_clip])),
          "an anchor lies outside its clip", checks, "anchors_inside_clips")
    a_t = np.array([a["surgery_time_s"] for a in anchors])
    check(np.allclose(a_t, (rf - off_proc) / FPS, atol=TOL_S), "anchor surgery time != recording frame",
          checks, "anchor_times_consistent")
    validity = {"full": f1["full_valid"], "anatomy": f1["anatomy_valid"], "local": f2["local_valid"]}

    # ---- references to descriptions (never read for grouping; only spans are checked)
    obs_path = o / case / "qwen_descriptions" / "v1" / "observations.jsonl"
    obs = {}
    if obs_path.exists():
        for line, r in enumerate(read_jsonl(obs_path)):
            c = name_idx[r["clip"]]
            ev = r["event"]
            ok = abs(ev["start_frame"] - proc_start[c]) <= 1 and abs(ev["n_frames"] - lens[c]) <= 1
            check(ok, f"observation span of {r['clip']} differs from the clip span", checks,
                  "observation_spans_match")
            obs[c] = {"file": str(obs_path), "line": line, "status": r["status"],
                      "frame_ids": [f["frame_id"] for f in r["frames"]]}
        checks["observation_records"] = len(obs)

    clips = []
    for c, n in enumerate(names):
        r = rows[c]
        a = np.flatnonzero(anchor_clip == c)
        clips.append({
            "index": c, "clip_id": n,
            "recording_start_frame": int(rec_start[c]), "recording_end_frame": int(rec_start[c] + lens[c]),
            "start_frame": int(proc_start[c]), "end_frame": int(proc_start[c] + lens[c]),
            "start_s": float(starts_s[c]), "end_s": float(ends_s[c]), "duration_s": float(lens[c] / FPS),
            "vjepa": {"npz_rows": [int(row_index[r[0]]), int(row_index[r[-1]]) + 1] if len(r) else None,
                      "n_rows": int(len(r)),
                      "first_row_s": float(t[r[0]]) if len(r) else None,
                      "last_row_s": float(t[r[-1]]) if len(r) else None,
                      "windows": sorted({int(w) for w in row_window[r]}),
                      "context_outside_frac": ctx[c], "short": bool(len(r) < MIN_ROWS)},
            "anchors": [{"anchor_id": ids[i], "surgery_time_s": float(a_t[i]), "feature_row": int(i),
                         **{f"{k}_valid": bool(v[i]) for k, v in validity.items()},
                         "image": str(adir / anchors[i]["image"])} for i in a],
            "observations": obs.get(c),
        })
    index = {"schema_version": 1, "case": case, "fps": FPS,
             "time_axis": "processed (V-JEPA) seconds unless prefixed recording_",
             "recording_offset_frames": off_rec, "source_offset_frames": off_proc,
             "vjepa": {"cache": str(cache), "npz": str(npz), "rows_per_window": ROWS_PER_WINDOW,
                       "window_s": VJEPA_WINDOW_S, "row_dt_s": 0.5},
             "dino": {"v1": str(o / case / "dino_embeddings" / "v1"),
                      "v2": str(o / case / "dino_embeddings" / "v2")},
             "checks": checks, "clips": clips}
    data = {"t": t, "X": X, "rows": rows, "row_window": row_window, "starts_s": starts_s, "ends_s": ends_s,
            "anchor_clip": anchor_clip, "anchor_t": a_t, "validity": validity}
    return index, data
