#!/usr/bin/env python
"""Build the V-JEPA "masks run" input for one full surgery video (anchors.jsonl, meta.json, masks/, fov_mask.npy).

    aa-vjepa-prepare --case case_a --video data/case_a/raw/case_a.mp4 --clips-dir data/case_a/clips \
        --tracking-root <ANCHOR_TRACKING_ROOT> --out outputs/case_a/vjepa/masks_run --cache outputs/case_a/vjepa/v1
    aa-vjepa --masks-run outputs/case_a/vjepa/masks_run --out-dir outputs/case_a/vjepa/v1 ...

Port of the preparation step that produced the legacy V-JEPA inputs (tissue_segmentation experiments/vjepa/prepare.py);
the logic is unchanged, paths are arguments, and the ground-truth conversion it also did was removed (inference code
never reads annotations; evaluation has its own readers). The input is the full video as ONE clip, hence one unit:
64-frame 4 fps windows tile the whole surgery and V-JEPA time = full-video time.

  anchors.jsonl  {"clip": "<case>.mp4", "n_frames": full-video frames}
  meta.json      clips_dir = the video's folder; square crop rows 0:1080, columns x0:x0+1080 centred on the field of
                 view (median view circle of the anchor-tracking run, x 1.5 from 720p)
  masks/<case>/  instrument masks of the anchor-tracking step 1 (SAM3, status tool / no_rim, as
                 04_footprint_cotracker.load_clip reads them) for each frame V-JEPA samples, from the clip covering it
                 (clip k covers full frames [clip_start + offset_k, ... + n_k); proxy frame = local // 2), upscaled
                 and cropped. They affect only the tool / anatomy streams and timestep validity, not traj_full.
  <cache>/fov_mask.npy  dead-cell mask from 18 frames spread over the video (tokens.fov_mask_from_frames).

Needs the anchor-tracking outputs (anchor_frames/tracking: `clips_b_v2_4.py step1` and the Run C footprints) under
--tracking-root. A truncated video (fewer decodable packets than declared frames) is refused.
"""
import argparse
import glob
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from alignment_common.timeline import build_units, locate

from .constants import GRID
from .tokens import fov_mask_from_frames, sample_windows

SIDE = 1080
NATIVE = (1920, 1080)
TRACKING_CODE = Path(os.environ.get("ANCHOR_TRACKING_CODE", Path(__file__).resolve().parents[3] / "anchor_frames" / "tracking"))


def frame_count(p):
    return int(cv2.VideoCapture(p).get(cv2.CAP_PROP_FRAME_COUNT))


def readable_packets(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", p],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return int(out[-1]) if out else 0


def crop_x0(run_c_dir):
    cx = [json.load(open(p))["cx"] for p in glob.glob(os.path.join(run_c_dir, "clip_*", "view_circle.json"))]
    x0 = int(round(np.median(cx) * NATIVE[0] / 1280 - SIDE / 2))
    return int(np.clip(x0, 0, NATIVE[0] - SIDE)), float(np.median(cx))


def clip_spans(clips_dir, clip_start):
    """[(clip stem, first full-video frame, n frames)] of the ordered clips, laid end to end from clip_start."""
    out, off = [], clip_start
    for p in sorted(glob.glob(os.path.join(clips_dir, "clip_*.mp4"))):
        n = frame_count(p)
        out.append((os.path.splitext(os.path.basename(p))[0], off, n))
        off += n
    return out


def write_fov(cache, video, n_full, x0, n=18):
    out = os.path.join(cache, "fov_mask.npy")
    if os.path.exists(out):
        return
    cap = cv2.VideoCapture(video)
    grays = []
    for fi in np.linspace(0, n_full - 1, n + 2)[1:-1].astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, f = cap.read()
        if ok:
            grays.append(cv2.cvtColor(f[0:SIDE, x0:x0 + SIDE], cv2.COLOR_BGR2GRAY))
    cap.release()
    dead, _ = fov_mask_from_frames(grays)
    os.makedirs(cache, exist_ok=True)
    np.save(out, dead)
    print(f"FOV mask from {len(grays)} frames, {int(dead.sum())}/{GRID * GRID} dead cells")


def prepare(a):
    case, video = a.case, os.path.abspath(a.video)
    n_full, n_read = frame_count(video), readable_packets(video)
    if n_read < n_full:
        print(f"{case}: SKIPPED, {video} is truncated ({n_read}/{n_full} frames readable)")
        return False
    spans = clip_spans(a.clips_dir, a.clip_start_frame)
    end = spans[-1][1] + spans[-1][2]
    if end != n_full:
        print(f"{case}: SKIPPED, clips end at frame {end} but the video has {n_full}")
        return False
    tr = os.path.abspath(a.tracking_root)
    step1 = os.path.join(tr, "results", "clips_b", case)
    run = os.path.abspath(a.out)
    os.makedirs(os.path.join(run, "masks", case), exist_ok=True)
    with open(os.path.join(run, "anchors.jsonl"), "w") as f:
        f.write(json.dumps({"clip": f"{case}.mp4", "n_frames": n_full}) + "\n")
    x0, cx = crop_x0(os.path.join(tr, "results", "footprints_C_spread_clips_b", case))
    json.dump({"clips_dir": os.path.dirname(video), "video": video, "n_frames": n_full, "crop_x0": x0,
               "crop_side": SIDE, "fov_cx_720p": cx,
               "tool_masks": "step-1 SAM3 of the clip proxies (status tool/no_rim), "
                             f"clip k at full frames {a.clip_start_frame}+offset_k.., proxy frame local//2"},
              open(os.path.join(run, "meta.json"), "w"), indent=1)
    write_fov(os.path.abspath(a.cache), video, n_full, x0)

    want = set()                                     # full-video frames the extractor samples
    for u in build_units(run):
        for idx, _ in sample_windows(u["n_frames"], 30.0, 4.0):
            want.update(locate(u, g)[1] for g in idx)
    os.environ["ANCHOR_TRACKING_ROOT"] = tr          # data root of the vendored tracking code
    os.chdir(tr)                                     # its step-1 modules use relative paths
    sys.path.insert(0, str(TRACKING_CODE))
    import _project  # noqa: F401  (puts the tracking code folders on sys.path)
    step4 = importlib.import_module("04_footprint_cotracker")
    d = os.path.join(run, "masks", case)
    n_png = 0
    for stem, first, n in spans:
        mine = sorted(f for f in want if first <= f < first + n)
        if not mine or os.path.exists(os.path.join(d, f"_done_{stem}")):
            continue
        clip = step4.load_clip(os.path.join(step1, "proxy", f"{stem}.mp4"), os.path.join(step1, "tool_masks"),
                               tip_quality=False)
        for f in mine:
            m = clip.present.get(min((f - first) // 2, clip.n - 1))
            if m is None or not m.any():
                continue
            big = cv2.resize(m.astype(np.uint8) * 255, NATIVE, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(d, f"{f:06d}.png"), big[0:SIDE, x0:x0 + SIDE])
            n_png += 1
        open(os.path.join(d, f"_done_{stem}"), "w").close()
        del clip
    print(f"{case}: full video {n_full} frames, crop x0={x0}, {len(want)} sampled frames, {n_png} new mask PNGs")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--case", required=True)
    p.add_argument("--video", required=True, help="full surgery video")
    p.add_argument("--clips-dir", required=True, help="the case's ordered clip_NNN.mp4 files")
    p.add_argument("--tracking-root", required=True, help="data root of the anchor-tracking run (ANCHOR_TRACKING_ROOT)")
    p.add_argument("--out", required=True, help="masks-run folder to write")
    p.add_argument("--cache", required=True, help="V-JEPA cache folder (receives fov_mask.npy)")
    p.add_argument("--clip-start-frame", type=int, default=10,
                   help="full-video frame of clip_001's first frame (10 for the clips used here)")
    sys.exit(0 if prepare(p.parse_args()) else 1)


if __name__ == "__main__":
    main()
