#!/usr/bin/env python
"""Image-based check that data/<case>/clips/ tile data/<case>/raw/<case>.mp4.

    python microclips/verify_timelines.py [--out outputs/timeline_checks/v1] case_e case_b ...

Reads no annotations. Per case it decodes every clip and every decodable raw frame to
small grey thumbnails, then reports:
  - clip naming order (clip_001..clip_N contiguous), per-clip FPS and frame counts
    (container count vs decoded count), raw decodable vs declared frames;
  - the global clip->raw offset: the shift s minimising thumbnail error between the
    concatenated clips and raw[s:] (expected 10 frames);
  - per clip boundary, the best local shift of each clip's first and last frames
    (a gap or overlap between clips shows up as a shift other than the global one);
  - frame-count arithmetic: offset + sum(clip frames) == raw declared frames.
Boundaries past the last decodable raw frame cannot be image-checked and are listed.
"""
import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

THUMB = (96, 54)
MAX_SHIFT = 30
LOCAL = 5


def thumbs(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), THUMB,
                              interpolation=cv2.INTER_AREA))
    cap.release()
    arr = np.stack(out).astype(np.int16) if out else np.zeros((0, THUMB[1], THUMB[0]), np.int16)
    return arr, fps, declared


def err(a, b):
    return np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=(1, 2))


def check_case(root, case):
    clips = sorted(glob.glob(os.path.join(root, case, "clips", "clip_*.mp4")))
    names = [os.path.basename(p) for p in clips]
    nums = [int(re.match(r"clip_(\d+)\.mp4$", n).group(1)) for n in names]
    rep = {"case": case, "n_clips": len(clips),
           "clip_names_contiguous": nums == list(range(1, len(clips) + 1))}
    per, cat = [], []
    for p in clips:
        a, fps, declared = thumbs(p)
        per.append({"clip": os.path.basename(p), "fps": fps, "declared_frames": declared,
                    "decoded_frames": int(len(a))})
        cat.append(a)
    starts = np.cumsum([0] + [len(a) for a in cat])[:-1]
    cat = np.concatenate(cat)
    raw, raw_fps, raw_declared = thumbs(os.path.join(root, case, "raw", f"{case}.mp4"))
    rep.update(clip_fps=sorted({round(c["fps"], 3) for c in per}),
               clips_with_decode_shortfall=[c["clip"] for c in per
                                            if c["decoded_frames"] != c["declared_frames"]],
               clip_frames_total=int(len(cat)), raw_fps=raw_fps,
               raw_declared_frames=raw_declared, raw_decoded_frames=int(len(raw)))
    # Global shift over the decodable overlap, every 5th frame.
    m = min(len(cat), len(raw) - MAX_SHIFT)
    idx = np.arange(0, m, 5)
    scores = [float(err(cat[idx], raw[idx + s]).mean()) for s in range(MAX_SHIFT + 1)]
    s0 = int(np.argmin(scores))
    rep.update(global_offset_frames=s0, global_offset_error=scores[s0],
               second_best_error=float(sorted(scores)[1]),
               frame_arithmetic_ok=bool(s0 + len(cat) == raw_declared))
    ok_err = err(cat[:m], raw[s0:s0 + m])
    rep.update(aligned_frame_error_median=float(np.median(ok_err)),
               aligned_frame_error_p99=float(np.percentile(ok_err, 99)),
               aligned_frame_error_max=float(ok_err.max()),
               aligned_frames_checked=int(m))
    bad, unchecked = [], []
    for k, (st, c) in enumerate(zip(starts, per)):
        n = c["decoded_frames"]
        for which, local in (("first", 0), ("last", n - 1)):
            g = st + local                       # index in concatenated clips
            lo, hi = g + s0 - LOCAL, g + s0 + LOCAL
            if lo < 0 or hi >= len(raw):
                unchecked.append(f"{c['clip']}:{which}")
                continue
            e = err(np.repeat(cat[g:g + 1], hi - lo + 1, 0), raw[lo:hi + 1])
            best = int(np.argmin(e)) + lo - g
            if best != s0:
                bad.append({"clip": c["clip"], "frame": which, "best_shift": best,
                            "error_at_global": float(e[LOCAL]), "error_best": float(e.min())})
    rep.update(boundary_shift_mismatches=bad, boundaries_not_image_checked=unchecked,
               per_clip=per)
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*", default=["case_e", "case_b", "case_c", "case_a", "case_d"])
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="outputs/timeline_checks/v1")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with ProcessPoolExecutor(len(a.cases)) as ex:
        for rep in ex.map(check_case, [a.data] * len(a.cases), a.cases):
            json.dump(rep, open(os.path.join(a.out, f"{rep['case']}.json"), "w"), indent=1)
            short = {k: v for k, v in rep.items() if k != "per_clip"}
            short["boundaries_not_image_checked"] = len(rep["boundaries_not_image_checked"])
            print(json.dumps(short), flush=True)


if __name__ == "__main__":
    sys.exit(main())
