"""Import the existing Run C reference frames (tissue_segmentation) as anchors.

    aa-anchor-frames                      # every case in data/ that has Run C results
    aa-anchor-frames case_b case_d --legacy $ANCHOR_TRACKING_ROOT/results

No model is run and no reference is selected or added: a Run C reference (references.csv
row, the same frame as in tracks.json "refs") becomes one anchor. Per anchor this writes
the proxy frame as decoded (frames/<id>.png, no overlay), the step-1 SAM3 fused instrument
mask at that proxy frame when the cache has one (tool_masks/<id>.png), and a record in
anchors.json pointing at Run C's own tissue masks, CoTracker tracks, camera transforms and
segment links, which stay where they are.

Timing: proxy frame f of clip k is clip frame 2f (proxies keep every 2nd 30 FPS frame),
recording frame = clip_001 offset + frames of clips before k + 2f (offset and clip lengths
from microclips/verify_timelines.py), V-JEPA frame = recording frame - source_offset_frames
of outputs/<case>/vjepa/v1/timeline.json. Ground truth is never read.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from alignment_common.timeline import load_timeline

FPS = 30.0
PROXY_FPS = 15.0
STRIDE = 2
MATCH_RADIUS = 4          # native frames searched around 2f when checking a proxy frame
TRACKING_ARTIFACTS = {
    "per_clip_run_dir": {
        "tracks.npz": "T: per-proxy-frame 2x3 camera transforms; ref_index, segment: per-frame "
                      "reference/segment; r<i>_tracks, r<i>_vis, r<i>_pts, r<i>_owner: CoTracker "
                      "tracks of reference i; r<i>_masks: its anchor tissue masks (packed, order "
                      "= tissue_mask_names); r<i>_base_T: transform to the segment base",
        "tracks.json": "refs (reason, segment, base, link), per-frame status",
        "references.csv": "selection scores (copied into run_c_reference)",
        "registration.csv": "per-frame registration to the reference",
        "reference_links.csv": "transforms between references of the clip",
    },
    "per_case": {"case_segments.json": "cross-clip links and segment groups",
                 "clip_links.csv": "link test between consecutive clips"},
}


def num(v):
    if v in ("", None):
        return None
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return {"True": True, "False": False}.get(v, v)


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def decode(path, wanted):
    """{index: BGR frame} for the wanted indices, by sequential decoding (no seeking)."""
    out, cap, i, last = {}, cv2.VideoCapture(str(path)), 0, max(wanted, default=-1)
    while i <= last:
        ok, f = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = f
        i += 1
    cap.release()
    return out


def thumb(img):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (96, 54),
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def segment_groups(path):
    """(clip, segment) -> case-level group id from Run C case_segments.json."""
    if not os.path.exists(path):
        return {}
    return {(m["clip"], int(m["segment"])): g["id"]
            for g in json.load(open(path))["groups"] for m in g["members"]}


def import_case(case, legacy, data, outputs, run="v1"):
    legacy, data, outputs = Path(legacy), Path(data), Path(outputs)
    run_c = legacy / "footprints_C_spread_clips_b" / case
    proxies = legacy / "clips_b" / case / "proxy"
    masks = legacy / "clips_b" / case / "tool_masks"
    if not run_c.is_dir() or not proxies.is_dir():
        return {"case": case, "status": "unavailable", "reason": f"no Run C results or proxies for {case}"}
    out = outputs / case / "anchor_frames" / run
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; use a new run id")
    tc_path = outputs / "timeline_checks" / "v1" / f"{case}.json"
    tl_path = outputs / case / "vjepa" / "v1" / "timeline.json"
    tc, tl = json.load(open(tc_path)), load_timeline(tl_path)
    clips = [os.path.splitext(c["clip"])[0] for c in tc["per_clip"]]
    lengths = [int(c["decoded_frames"]) for c in tc["per_clip"]]
    starts = tc["global_offset_frames"] + np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int)
    off, n_tl = int(tl["source_offset_frames"]), int(tl["n_frames"])
    issues = []
    run_c_clips = sorted(p.name for p in run_c.glob("clip_[0-9][0-9][0-9]") if p.is_dir())
    if run_c_clips != clips:
        issues.append(f"Run C clip dirs differ from the clip timeline: {sorted(set(run_c_clips) ^ set(clips))}")
    spans = {s["clip"][:-4]: s["start_frame"] for s in tl.get("provenance", {}).get("clip_spans", [])}
    groups = segment_groups(run_c / "case_segments.json")
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "tool_masks").mkdir(exist_ok=True)
    anchors, without, frame_check, n_csv, n_trk = [], [], [], 0, 0
    for clip, start, n in zip(clips, starts, lengths):
        d = run_c / clip
        if spans and spans.get(clip) != start - off:
            issues.append(f"{clip}: processed start {start - off} != reconstruction span {spans.get(clip)}")
        cap = cv2.VideoCapture(str(proxies / f"{clip}.mp4"))
        n_proxy, pfps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if n_proxy != math.ceil(n / STRIDE) or abs(pfps - PROXY_FPS) > 0.01:
            issues.append(f"{clip}: proxy {n_proxy} frames at {pfps} FPS, expected {math.ceil(n / STRIDE)} at 15")
        tracks = json.load(open(d / "tracks.json")) if (d / "tracks.json").exists() else {"refs": [], "status": []}
        rows = {int(r["reference"]): r for r in read_csv(d / "references.csv")} if (d / "references.csv").exists() else {}
        n_csv, n_trk = n_csv + len(rows), n_trk + len(tracks["refs"])
        if sorted(rows) != sorted(r["f"] for r in tracks["refs"]):
            issues.append(f"{clip}: references.csv {sorted(rows)} != tracks.json refs")
        if not tracks["refs"]:
            without.append(clip)
            continue
        fs = {r["f"] for r in tracks["refs"]}
        img = decode(proxies / f"{clip}.mp4", fs)
        native = decode(data / case / "clips" / f"{clip}.mp4",
                        {g for f in fs for g in range(max(0, STRIDE * f - MATCH_RADIUS), STRIDE * f + MATCH_RADIUS + 1)})
        fused_path = masks / f"{clip}_masks_fused.npz"
        fused = np.load(fused_path, allow_pickle=False) if fused_path.exists() else None
        for ref in tracks["refs"]:
            f = int(ref["f"])
            aid = f"{case}_{clip}_f{f:04d}"
            rec = int(start + STRIDE * f)
            proc = rec - off
            problems = []
            if not (0 <= proc < n_tl and STRIDE * f < n and f < n_proxy):
                problems.append("invalid_timestamp")
            image = None
            if f in img:
                image = f"frames/{aid}.png"
                cv2.imwrite(str(out / image), img[f])
                cand = {g: float(np.abs(thumb(native[g]) - thumb(img[f])).mean())
                        for g in native if abs(g - STRIDE * f) <= MATCH_RADIUS}
                best = min(cand, key=cand.get) if cand else None
                frame_check.append(best == STRIDE * f)
                if best != STRIDE * f:
                    problems.append(f"proxy_frame_best_matches_clip_frame_{best}")
            else:
                problems.append("reference_frame_not_decodable")
            if fused is None:
                mask, mstatus = None, "no_mask_cache_for_clip"
            elif str(f) not in fused.files:
                mask, mstatus = None, "no_mask_at_frame"
            else:
                m = fused[str(f)]
                if f in img and m.shape != img[f].shape[:2]:
                    problems.append(f"mask_shape_{m.shape}")
                mask, mstatus = f"tool_masks/{aid}.png", "present"
                cv2.imwrite(str(out / mask), m.astype(np.uint8) * 255)
            seg = int(ref["seg"])
            anchors.append({
                "anchor_id": aid, "clip": clip, "proxy_frame": f, "proxy_fps": PROXY_FPS,
                "clip_frame": STRIDE * f, "clip_time_s": round(STRIDE * f / FPS, 4),
                "recording_frame": rec, "surgery_frame": proc, "surgery_time_s": round(proc / FPS, 4),
                "image": image, "tool_mask": mask, "tool_mask_status": mstatus,
                "selection_reason": ref.get("reason"), "segment": seg,
                "case_segment_group": groups.get((clip, seg)),
                "tracking": {"run_dir": str(d), "ref_index": int(ref["i"]),
                             "tissue_mask_names": ref.get("names", []), "base": ref.get("base"),
                             "base_err_px": ref.get("base_err"), "link": ref.get("link"),
                             "frame_status": tracks["status"][f] if f < len(tracks["status"]) else None},
                "run_c_reference": {k: num(v) for k, v in rows.get(f, {}).items()},
                "problems": problems})
    anchors.sort(key=lambda a: (a["recording_frame"], a["anchor_id"]))
    result = {
        "schema_version": 1, "case": case,
        "sources": {"run_c": str(run_c), "proxies": str(proxies), "tool_masks": str(masks),
                    "clips": str((data / case / "clips").resolve()), "timeline_check": str(tc_path.resolve()),
                    "vjepa_timeline": str(tl_path.resolve()),
                    "case_segments_json": str(run_c / "case_segments.json"),
                    "clip_links_csv": str(run_c / "clip_links.csv")},
        "timing": {"proxy_fps": PROXY_FPS, "proxy_stride": STRIDE, "fps": FPS,
                   "clip_001_recording_frame": int(tc["global_offset_frames"]),
                   "vjepa_source_offset_frames": off, "vjepa_n_frames": n_tl,
                   "surgery_frame": "recording_frame - vjepa_source_offset_frames (V-JEPA timeline)"},
        "tracking_artifacts": TRACKING_ARTIFACTS,
        "anchors": anchors,
        "clips_without_anchors": without,
        "validation": {"run_c_references_csv": n_csv, "run_c_tracks_refs": n_trk,
                       "imported": len(anchors), "counts_match": n_csv == n_trk == len(anchors),
                       "proxy_frames_checked": len(frame_check), "proxy_frames_matched": sum(frame_check),
                       "missing_tool_masks": sum(a["tool_mask"] is None for a in anchors),
                       "invalid_timestamps": [a["anchor_id"] for a in anchors if "invalid_timestamp" in a["problems"]],
                       "anchors_with_problems": [a["anchor_id"] for a in anchors if a["problems"]],
                       "issues": issues}}
    with open(out / "anchors.json", "w") as fh:
        json.dump(result, fh, indent=1)
    v = result["validation"]
    return {"case": case, "status": "imported", "anchors": len(anchors), "clips": len(clips),
            "clips_without_anchors": len(without), "missing_tool_masks": v["missing_tool_masks"],
            "counts_match": v["counts_match"], "proxy_frames_matched": f"{v['proxy_frames_matched']}/{v['proxy_frames_checked']}",
            "invalid_timestamps": len(v["invalid_timestamps"]), "issues": len(issues)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*", help="default: every case directory under --data")
    p.add_argument("--legacy", default=os.environ.get(
        "TS_RESULTS", os.path.join(os.environ.get("ANCHOR_TRACKING_ROOT", "."), "results")),
        help="tissue_segmentation results directory (read only)")
    p.add_argument("--data", default="data")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v1")
    a = p.parse_args()
    cases = a.cases or sorted(d.name for d in Path(a.data).iterdir() if d.is_dir())
    for c in cases:
        print(json.dumps(import_case(c, a.legacy, a.data, a.outputs, a.run)), flush=True)


if __name__ == "__main__":
    main()
