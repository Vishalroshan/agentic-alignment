#!/usr/bin/env python
"""Rebuild one continuous processed video from complete event clips (lossless).

    python microclips/reconstruct_from_clips.py case_d [--offset-frames 10]

Writes data/<case>/processed/<case>.mp4 (ffmpeg concat demuxer, stream copy, no audio)
and data/<case>/processed/timeline.json (alignment_common timeline v1), then verifies:
  - container: 30 FPS, frame count == sum of clips, every packet readable,
    constant packet spacing;
  - content: decodes the output and every clip in lockstep; every frame must be
    bit-identical (stream copy);
  - clip junctions: grey-thumbnail jump across each junction relative to the median
    consecutive-frame change in the 30 frames around it (a cut/gap shows as a spike).
`--offset-frames` (processed frame 0 = that frame of the original recording) must come
from an independent check such as microclips/verify_timelines.py. Reads no annotations.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common", "src"))
from alignment_common.timeline import make_timeline  # noqa: E402


def probe(path, entries, count=False):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries,
           "-of", "json"] + (["-count_packets"] if count else []) + [path]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def thumb(f):
    return cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54),
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case")
    p.add_argument("--data", default="data")
    p.add_argument("--offset-frames", type=int, default=10)
    a = p.parse_args()
    clips = sorted(glob.glob(os.path.join(a.data, a.case, "clips", "clip_*.mp4")))
    out_dir = os.path.join(a.data, a.case, "processed")
    out = os.path.join(out_dir, f"{a.case}.mp4")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; remove it to rebuild")
    os.makedirs(out_dir, exist_ok=True)
    info = []
    for c in clips:
        s = probe(c, "stream=r_frame_rate,avg_frame_rate,nb_frames,nb_read_packets,codec_name,width,height",
                  count=True)["streams"][0]
        info.append({"clip": os.path.basename(c), "n_frames": int(s["nb_frames"]),
                     "readable": int(s["nb_read_packets"]), "r_frame_rate": s["r_frame_rate"],
                     "codec": s["codec_name"], "size": [s["width"], s["height"]]})
    assert all(i["n_frames"] == i["readable"] for i in info), "a clip has unreadable packets"
    assert {i["r_frame_rate"] for i in info} == {"30/1"}, "non-30 FPS clip"
    assert len({(i["codec"], tuple(i["size"])) for i in info}) == 1, "mixed codec/size"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        for c in clips:
            fh.write(f"file '{os.path.abspath(c)}'\n")
        lst = fh.name
    subprocess.run(["ffmpeg", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-map", "0:v:0", "-c", "copy", "-an", out], check=True)
    os.unlink(lst)

    total = sum(i["n_frames"] for i in info)
    s = probe(out, "stream=r_frame_rate,nb_frames,nb_read_packets", count=True)["streams"][0]
    pts = probe(out, "packet=pts_time")["packets"]
    pt = np.sort([float(x["pts_time"]) for x in pts])
    dpts = np.diff(pt)
    container = {"r_frame_rate": s["r_frame_rate"], "nb_frames": int(s["nb_frames"]),
                 "readable_packets": int(s["nb_read_packets"]), "expected_frames": total,
                 "pts_step_min": float(dpts.min()), "pts_step_max": float(dpts.max())}

    # Lockstep decode: output vs clips, frame by frame.
    cat = cv2.VideoCapture(out)
    mism, n_cmp, junction = [], 0, []
    prev_t, diffs = None, []
    for k, c in enumerate(clips):
        cap = cv2.VideoCapture(c)
        j = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            ok2, g = cat.read()
            if not ok2 or hashlib.md5(f.tobytes()).digest() != hashlib.md5(g.tobytes()).digest():
                mism.append([os.path.basename(c), j])
            t = thumb(f)
            if prev_t is not None:
                diffs.append(float(np.abs(t - prev_t).mean()))
                if j == 0:
                    junction.append({"after": os.path.basename(clips[k - 1]),
                                     "before": os.path.basename(c), "idx": len(diffs) - 1})
            prev_t = t
            j += 1
            n_cmp += 1
        cap.release()
    extra = cat.read()[0]
    cat.release()
    diffs = np.array(diffs)
    for jn in junction:
        i = jn.pop("idx")
        around = np.r_[diffs[max(0, i - 15):i], diffs[i + 1:i + 16]]
        jn.update(jump=round(float(diffs[i]), 3), local_median=round(float(np.median(around)), 3),
                  ratio=round(float(diffs[i] / (np.median(around) + 1e-6)), 2))

    spans, off = [], 0
    for i in info:
        spans.append({"clip": i["clip"], "start_frame": off, "n_frames": i["n_frames"],
                      "source_start_frame": off + a.offset_frames})
        off += i["n_frames"]
    report = {"case": a.case, "n_clips": len(clips), "container": container,
              "frames_compared": n_cmp, "frame_mismatches": mism[:20],
              "n_frame_mismatches": len(mism), "output_has_extra_frames": bool(extra),
              "junctions_max_ratio": max(j["ratio"] for j in junction),
              "junctions_ratio_gt_3": [j for j in junction if j["ratio"] > 3],
              "junctions": junction}
    ok = (container["nb_frames"] == total == container["readable_packets"] == n_cmp
          and container["r_frame_rate"] == "30/1" and not mism and not extra
          and abs(container["pts_step_max"] - container["pts_step_min"]) < 1e-3)
    report["verified"] = bool(ok)
    tl = make_timeline([{"name": a.case, "n_frames": total, "path": os.path.abspath(out)}],
                       a.offset_frames,
                       provenance={"reconstructed_from": os.path.abspath(os.path.join(a.data, a.case, "clips")),
                                   "method": "ffmpeg concat demuxer, -c copy, video only",
                                   "clip_spans": spans,
                                   "offset_check": "microclips/verify_timelines.py"})
    json.dump(tl, open(os.path.join(out_dir, "timeline.json"), "w"), indent=1)
    json.dump(report, open(os.path.join(out_dir, "reconstruction_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "junctions"}, indent=1))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
