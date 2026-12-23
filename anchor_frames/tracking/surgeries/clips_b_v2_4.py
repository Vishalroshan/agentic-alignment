#!/usr/bin/env python
"""Step 4 v2.4 on the clips_b surgeries: 15 fps 720p proxies, step-1 SAM3
masks, then 04_footprint_cotracker on every clip.

    python clips_b_v2_4.py step1 case_d [--clips 1-5]       # proxies + step-1 masks
    python clips_b_v2_4.py footprints case_d [--clips 1-5]  # v2.4 on every clip
    nohup bash run_v2_4_clips_b.sh > results/footprints_v2.4_clips_b/logs/run.log 2>&1 &

media/clips_b/<surgery>/clip_NNN.mp4 are 30 fps 1920x1080. Step 1 and v2.4
were tuned on 15 fps 1280x720 clips, so each clip gets a proxy: every 2nd
frame, scaled to 1280x720 (results/clips_b/<surgery>/proxy/clip_NNN.mp4).

  step1       step 1 (01_tool_mask.analyze_clip: two SAM3 runs merged,
              statuses, fused masks, tool intervals) on each proxy, cached in
              results/clips_b/<surgery>/tool_masks/. SAM3 holds every frame,
              so a proxy longer than 400 frames runs in 300-frame chunks with
              30 frames of overlap (chunks/), each frame's mask taken from the
              chunk whose interior it lies in (chunk_plan, stitch_chunks), as
              clip_generation does. case_a's clips are media/case_a.mp4 cut in
              consecutive pieces, and clip_generation already has SAM3 masks
              for that video's 15 fps 720p proxy: each clip's masks are sliced
              from them (read only) once its offset is confirmed by comparing
              frames (reuse_masks), else SAM3 runs.
  footprints  04_footprint_cotracker.main on each proxy, the models loaded
              once per process (its loaders memoized here), outputs in
              results/footprints_v2.4_clips_b/<surgery>/clip_NNN/ and one row
              per clip in <surgery>/summary.csv, with the nine-region grid's
              circle and how far the view's visible edge lies from it
              (grid_check "check" when 10% of rays are over 3 px off), and
              <surgery>/grids.jpg: every clip's grid.png in clip order.

Resumable: a clip with step-1 masks, or with v2.4's stabilized.mp4 (written
last), is skipped. One clip's error is logged
(results/footprints_v2.4_clips_b/logs/<surgery>/) and the run goes on.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _project import ROOT  # noqa: E402  project root; puts every code folder on sys.path
import argparse
import contextlib
import csv
import functools
import gc
import importlib
import json
import math
import os
import shlex
import shutil
import sys
import time
import traceback

import cv2
import numpy as np

HERE = ROOT
CLIPS_DIR = os.path.join(HERE, "media", "clips_b")
WORK_DIR = os.path.join(HERE, "results", "clips_b")
OUT_DIR = os.path.join(HERE, "results", "footprints_v2.4_clips_b")
SURGERIES = ("case_d", "case_a", "case_c", "case_b")
PROXY_FPS = 15.0
PROXY_SIZE = (1280, 720)
CHUNK, OVERLAP = 300, 30            # proxy frames; a 450-frame SAM3 run peaked at 14 GB RAM
# Full surgery videos whose 15 fps 720p proxy already has SAM3 masks
# (clip_generation, read only): surgery -> (video, cache folder).
REUSE = {"case_a": (os.path.join(HERE, "media", "case_a.mp4"),
                    os.path.join(HERE, "..", "clip_generation", "results", "tool_masks", "case_a"))}
MATCH_DIFF = 3.0                    # mean abs grey difference of a matching frame
GRID_P90_PX = 3.0                   # the view's edge further from the grid's circle on 10% of rays,
GRID_MIN_RAYS = 120                 # or fewer clear rays: summary says "check" for the grid
SHEET_COLS, SHEET_TILE = 10, 160    # grids.jpg: clips in order, 10 per row
SEARCH = 60                         # the first clip starts within this many frames

tool_mask = importlib.import_module("01_tool_mask")


def parse_clips(text):
    """'1-5,8' -> {1, 2, 3, 4, 5, 8}; None -> None (all)."""
    if not text:
        return None
    out = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def clip_paths(surgery, clips=None, clips_dir=CLIPS_DIR):
    paths = sorted(p for p in os.listdir(os.path.join(clips_dir, surgery)) if p.endswith(".mp4"))
    paths = [os.path.join(clips_dir, surgery, p) for p in paths]
    if clips is not None:
        paths = [p for p in paths if int(os.path.splitext(os.path.basename(p))[0].split("_")[-1])
                 in clips]
    return paths


def frame_count(path):
    return int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT))


def write_proxy(src, dst, fps_out=PROXY_FPS, size=PROXY_SIZE):
    """Every stride-th frame of src (stride = round(fps / fps_out)), scaled to
    size, as dst (written to a temporary name, then moved). Returns the
    number of proxy frames; an existing dst is kept."""
    if os.path.exists(dst):
        return frame_count(dst)
    cap = cv2.VideoCapture(src)
    stride = max(1, int(round(cap.get(cv2.CAP_PROP_FPS) / fps_out)))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst[:-4] + ".partial.mp4"
    w = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, size)
    i = n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % stride == 0:
            w.write(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
            n += 1
        i += 1
    w.release()
    os.replace(tmp, dst)
    return n


def chunk_plan(n, chunk=CHUNK, overlap=OVERLAP):
    """Overlapping chunks of n proxy frames, as clip_generation's plan_proxy:
    one chunk up to chunk + chunk // 3 frames, a shorter tail joins the last
    chunk; each overlap is split in the middle, so every frame is owned by
    exactly one chunk."""
    spans = []
    if n <= chunk + chunk // 3:
        spans.append((0, n - 1))
    else:
        s = 0
        while True:
            e = s + chunk - 1
            if e >= n - 1 or n - 1 - e < chunk // 3:
                spans.append((s, n - 1))
                break
            spans.append((s, e))
            s = e + 1 - overlap
    chunks = [{"index": c, "first": a, "last": b} for c, (a, b) in enumerate(spans)]
    for c, ch in enumerate(chunks):
        ch["own_first"] = 0 if c == 0 else (chunks[c - 1]["last"] + ch["first"]) // 2 + 1
        ch["own_last"] = (n - 1 if c == len(chunks) - 1
                          else (ch["last"] + chunks[c + 1]["first"]) // 2)
    return chunks


def stitch_chunks(chunks, caches):
    """{proxy frame: mask} from chunk caches (keys local to each chunk), each
    frame from the chunk that owns it."""
    out = {}
    for ch, cache in zip(chunks, caches):
        with np.load(cache) as d:
            for k in d.files:
                g = ch["first"] + int(k)
                if ch["own_first"] <= g <= ch["own_last"]:
                    out[g] = d[k]
    return out


def _grey(path, i):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, f = cap.read()
    return cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY).astype(float) if ok else None


def _diff(a, b):
    return float(np.abs(a - b).mean()) if a is not None and b is not None else float("inf")


def clip_offsets(paths, full, search=SEARCH):
    """Original-frame offset of each clip in the full video: the first clip's
    found by matching its first frame within `search` frames, the others
    cumulative. {path: (offset, mean abs difference at that offset)}."""
    first = _grey(paths[0], 0)
    base = min(range(search + 1), key=lambda j: _diff(_grey(full, j), first))
    out, off = {}, base
    for p in paths:
        out[p] = (off, _diff(_grey(full, off), _grey(p, 0)))
        off += frame_count(p)
    return out


def reuse_masks(offset, n_proxy, index, cache_dir, stride=2):
    """The full video's owned SAM3 masks for a clip starting at original frame
    `offset` with n_proxy proxy frames ({clip proxy frame: mask}), or None when
    the clip's frames are not proxy frames of the full video."""
    k0 = offset // stride
    orig = index["orig_frame"]
    if offset % stride or k0 >= len(orig) or orig[k0] != offset:
        return None
    out = {}
    for ch in index["plan"]["chunks"]:
        lo, hi = max(k0, ch["own_first"]), min(k0 + n_proxy - 1, ch["own_last"])
        if lo > hi:
            continue
        with np.load(tool_mask.cache_path(ch["path"], cache_dir)) as d:
            for g in range(lo, hi + 1):
                if str(g - ch["first"]) in d.files:
                    out[g - k0] = d[str(g - ch["first"])]
    return out


def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


@contextlib.contextmanager
def _exclusive(path):
    """Hold an exclusive lock on `path` (None: no lock): parallel workers run
    one long clip at a time, the RAM a long clip's frames take."""
    if path is None:
        yield
        return
    import fcntl
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _log(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return open(path, "a", buffering=1)


def step1_clip(src, surgery, offsets=None, reuse=None, work_dir=WORK_DIR):
    """Proxy and step-1 masks of one clip; returns how ("cached", "reused",
    "sam3", "sam3 in k chunks")."""
    name = os.path.splitext(os.path.basename(src))[0]
    proxy = os.path.join(work_dir, surgery, "proxy", name + ".mp4")
    cdir = os.path.join(work_dir, surgery, "tool_masks")
    n = write_proxy(src, proxy)
    cache = tool_mask.cache_path(proxy, cdir)
    if os.path.exists(cache):
        return "cached"
    how = None
    if reuse is not None and offsets is not None and src in offsets:
        off, diff = offsets[src]
        masks = reuse_masks(off, n, reuse["index"], reuse["cache_dir"]) if diff < MATCH_DIFF else None
        if masks is not None:
            os.makedirs(cdir, exist_ok=True)
            np.savez_compressed(cache, **{str(k): v for k, v in masks.items()})
            how = f"reused (offset {off})"
    if how is None:
        chunks = chunk_plan(n)
        if len(chunks) > 1:
            caches = []
            cap = cv2.VideoCapture(proxy)
            frames = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            for ch in chunks:
                cpath = os.path.join(cdir, "chunks", f"{name}_c{ch['index']:02d}.mp4")
                if not os.path.exists(cpath):
                    os.makedirs(os.path.dirname(cpath), exist_ok=True)
                    w = cv2.VideoWriter(cpath, cv2.VideoWriter_fourcc(*"mp4v"), PROXY_FPS,
                                        PROXY_SIZE)
                    for f in frames[ch["first"]:ch["last"] + 1]:
                        w.write(f)
                    w.release()
                ccache = tool_mask.cache_path(cpath, os.path.dirname(cpath))
                if not os.path.exists(ccache):
                    out = tool_mask.analyze_clip(cpath, mask_cache=ccache)
                    del out
                    _free_gpu()
                caches.append(ccache)
            del frames
            masks = stitch_chunks(chunks, caches)
            np.savez_compressed(cache, **{str(k): v for k, v in masks.items()})
            how = f"sam3 in {len(chunks)} chunks"
        else:
            how = "sam3"
    # SAM3 on the proxy itself, or a replay of the written masks: statuses,
    # fused masks and the intervals CSV.
    out = tool_mask.analyze_clip(proxy, mask_cache=cache)
    del out
    _free_gpu()
    return how


def step1(surgery, clips=None, clips_dir=CLIPS_DIR, work_dir=WORK_DIR, out_dir=OUT_DIR):
    paths = clip_paths(surgery, clips, clips_dir)
    reuse, offsets = None, None
    if surgery in REUSE:
        full, cdir = REUSE[surgery]
        idx = os.path.join(cdir, "proxy_index.json")
        if os.path.exists(full) and os.path.exists(idx):
            reuse = {"index": json.load(open(idx)), "cache_dir": cdir}
            offsets = clip_offsets(clip_paths(surgery, None, clips_dir), full)
    for src in paths:
        name = os.path.splitext(os.path.basename(src))[0]
        t0 = time.time()
        with _log(os.path.join(out_dir, "logs", surgery, f"{name}_step1.log")) as log, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                how = step1_clip(src, surgery, offsets, reuse, work_dir)
            except Exception:
                traceback.print_exc()
                how = "error"
                _free_gpu()
        print(f"{surgery} {name} ({frame_count(src)} frames): step 1 {how} "
              f"in {time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------
# footprints


def summary_row(name, surgery, out_dir, work_dir, status, seconds):
    """What v2.4 produced for one clip, read back from its outputs."""
    row = {"clip": name, "status": status, "seconds": seconds}
    d = os.path.join(out_dir, surgery, name)
    ivs = tool_mask.cache_path(os.path.join(work_dir, surgery, "proxy", name + ".mp4"),
                               os.path.join(work_dir, surgery, "tool_masks"), "tool_intervals",
                               ".csv")
    if os.path.exists(ivs):
        row["tool_intervals"] = sum(1 for r in csv.DictReader(open(ivs)) if r["kind"] == "tool")
    reg = os.path.join(d, "registration.csv")
    if os.path.exists(reg):
        rows = list(csv.DictReader(open(reg)))
        stab = [r for r in rows if r["status"] == "stabilized"]
        row.update(proxy_frames=len(rows),
                   interval_frames=sum(1 for r in rows if r["status"] in
                                       ("stabilized", "unstabilized", "no reference")),
                   stabilized=len(stab), segments=len({r["segment"] for r in stab}),
                   references=len({r["reference"] for r in stab}))
        errs = [float(r["heldout_err_px"]) for r in stab if r.get("heldout_err_px")]
        vis = [float(r["visible_share"]) for r in stab if r.get("visible_share")]
        if errs:
            row["heldout_err_median_px"] = round(float(np.median(errs)), 3)
        if vis:
            row["visible_share_mean"] = round(float(np.mean(vis)), 4)
        vc = [float(r["valid_correspondences"]) for r in stab if r.get("valid_correspondences")]
        if vc:
            row["valid_correspondences_mean"] = round(float(np.mean(vc)), 2)
        cp = sum(float(r["cycle_points"]) for r in stab if r.get("cycle_points"))
        if cp:
            row["cycle_false_share"] = round(sum(float(r["cycle_false"]) for r in stab
                                                 if r.get("cycle_false")) / cp, 4)
    vc = os.path.join(d, "view_circle.json")
    if os.path.exists(vc):
        c = json.load(open(vc))
        ok = (c.get("edge_rays") or 0) >= GRID_MIN_RAYS and \
            (c.get("edge_offset_p90_px") if c.get("edge_offset_p90_px") is not None
             else 1e9) <= GRID_P90_PX
        row.update(circle_cx=c["cx"], circle_cy=c["cy"], circle_r=c["radius"],
                   edge_rays=c.get("edge_rays"), edge_offset_median_px=c.get("edge_offset_median_px"),
                   edge_offset_p90_px=c.get("edge_offset_p90_px"), grid_check="ok" if ok else "check")
    fp = os.path.join(d, "footprint.json")
    if os.path.exists(fp):
        f = json.load(open(fp))
        row.update(main_tip_frames=f["clip"]["frames"], main_tip_s=f["clip"]["seconds"],
                   trusted_tip_s=f["valid_s"])
        if status == "ok" and not f["clip"]["frames"]:
            row["status"] = "no footprint"
    return row


def write_summary(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def grid_sheet(surgery, out_dir=OUT_DIR, clips_dir=CLIPS_DIR):
    """<surgery>/grids.jpg: every clip's grid.png (clips in order, SHEET_COLS
    per row, black where a clip has none), to check the grids at a glance. No
    text: summary.csv gives each clip's numbers in the same order."""
    tiles = []
    for src in clip_paths(surgery, None, clips_dir):
        g = os.path.join(out_dir, surgery, os.path.splitext(os.path.basename(src))[0], "grid.png")
        img = cv2.imread(g) if os.path.exists(g) else None
        tiles.append(cv2.resize(img, (SHEET_TILE, SHEET_TILE), interpolation=cv2.INTER_AREA)
                     if img is not None else np.zeros((SHEET_TILE, SHEET_TILE, 3), np.uint8))
    if not tiles:
        return
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % SHEET_COLS)
    sheet = np.vstack([np.hstack(tiles[i:i + SHEET_COLS]) for i in range(0, len(tiles), SHEET_COLS)])
    cv2.imwrite(os.path.join(out_dir, surgery, "grids.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def footprints(surgery, clips=None, device="cuda", clips_dir=CLIPS_DIR, work_dir=WORK_DIR,
               out_dir=OUT_DIR, ref_select="first", sampling="anchors", anatomy_points=384,
               extra=(), long_lock=None, long_frames=400):
    cot = importlib.import_module("04_footprint_cotracker")
    # The models load once per process: 04_footprint_cotracker.main asks for them per clip.
    for mod, attr in ((cot.tissue_regions, "load_dinov2"), (cot.tissue_regions, "load_depther"),
                      (cot.ats, "load_sam2"), (cot, "load_cotracker")):
        fn = getattr(mod, attr)
        if not hasattr(fn, "cache_info"):
            setattr(mod, attr, functools.lru_cache(maxsize=None)(fn))
    summary = os.path.join(out_dir, surgery, "summary.csv")
    old = {r["clip"]: r for r in csv.DictReader(open(summary))} if os.path.exists(summary) else {}
    rows = {}
    for src in clip_paths(surgery, None, clips_dir):
        name = os.path.splitext(os.path.basename(src))[0]
        if name in old:
            rows[name] = old[name]
    for src in clip_paths(surgery, clips, clips_dir):
        name = os.path.splitext(os.path.basename(src))[0]
        proxy = os.path.join(work_dir, surgery, "proxy", name + ".mp4")
        cdir = os.path.join(work_dir, surgery, "tool_masks")
        done = os.path.join(out_dir, surgery, name, "stabilized.mp4")
        t0 = time.time()
        if os.path.exists(done):
            status = "ok"
            seconds = old.get(name, {}).get("seconds", "")
            msg = "already done"
        elif not (os.path.exists(proxy) and os.path.exists(tool_mask.cache_path(proxy, cdir))):
            status, seconds, msg = "no step 1", "", "no step-1 masks"
        else:
            with _log(os.path.join(out_dir, "logs", surgery, f"{name}_v2.4.log")) as log, \
                    contextlib.redirect_stdout(log), contextlib.redirect_stderr(log), \
                    _exclusive(long_lock if long_lock and frame_count(proxy) > long_frames else None):
                try:
                    cot.main([proxy, "--output", os.path.join(out_dir, surgery), "--cache-dir", cdir,
                              "--device", device, "--ref-select", ref_select,
                              "--sampling", sampling, "--anatomy-points", str(anatomy_points),
                              *extra])
                    status = "ok"
                except Exception:
                    traceback.print_exc()
                    status = "error"
            _free_gpu()
            seconds = round(time.time() - t0, 1)
            msg = f"{status} in {seconds:.0f} s"
        rows[name] = summary_row(name, surgery, out_dir, work_dir, status, seconds)
        write_summary(summary, [rows[k] for k in sorted(rows)])
        r = rows[name]
        print(f"{surgery} {name}: v2.4 {msg}; {r.get('stabilized', '-')}/"
              f"{r.get('interval_frames', '-')} frames stabilized, {r.get('segments', '-')} "
              f"segment(s), main segment tip time {r.get('main_tip_s', '-')} s; grid "
              f"{r.get('grid_check', '-')} (edge p90 {r.get('edge_offset_p90_px', '-')} px)",
              flush=True)
    grid_sheet(surgery, out_dir, clips_dir)


def concat(surgery, clips, clips_dir=CLIPS_DIR, work_dir=WORK_DIR, clip_start=10):
    """Consecutive clips of a surgery as one clip: the lossless concatenation
    (<work>/<surgery>/concat/<surgery>_clip_AAA-BBB.mp4, ffmpeg stream copy),
    its proxy (<work>/<surgery>/proxy/concat_AAA-BBB.mp4) and its step-1 masks
    stitched from the clips' own (no SAM3: proxy frame k of clip i is
    concatenated frame offset_i + k; every clip has an even number of frames,
    so the proxies line up), replayed by 01_tool_mask.analyze_clip for fused
    masks, tips and intervals over the continuous clip. Writes
    <work>/<surgery>/concat/concat_AAA-BBB.json (clips, proxy offsets, the
    clip's first frame on the full video). Returns that record."""
    import subprocess
    paths = clip_paths(surgery, clips, clips_dir)
    nums = [int(os.path.splitext(os.path.basename(p))[0].split("_")[-1]) for p in paths]
    if not nums or nums != list(range(nums[0], nums[-1] + 1)):
        raise SystemExit(f"clips {nums} are not consecutive")
    name = f"concat_{nums[0]:03d}-{nums[-1]:03d}"
    cdir = os.path.join(work_dir, surgery, "concat")
    os.makedirs(cdir, exist_ok=True)
    full = os.path.join(cdir, f"{surgery}_clip_{nums[0]:03d}-{nums[-1]:03d}.mp4")
    counts = [frame_count(p) for p in paths]
    if not os.path.exists(full):
        lst = os.path.join(cdir, name + "_list.txt")
        with open(lst, "w") as f:
            f.writelines(f"file '{os.path.abspath(p)}'\n" for p in paths)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                        "-c", "copy", full], check=True)
        os.remove(lst)
    if frame_count(full) != sum(counts):
        raise RuntimeError(f"{full}: {frame_count(full)} frames, expected {sum(counts)}")
    proxy = os.path.join(work_dir, surgery, "proxy", name + ".mp4")
    n = write_proxy(full, proxy)
    mdir = os.path.join(work_dir, surgery, "tool_masks")
    cache = tool_mask.cache_path(proxy, mdir)
    offsets, off = [], 0
    for p, c in zip(paths, counts):
        offsets.append(off)
        off += -(-c // 2)
    if off != n:
        raise RuntimeError(f"proxy {proxy} has {n} frames, the clips' proxies {off}")
    if not os.path.exists(cache):
        masks = {}
        for p, o in zip(paths, offsets):
            clip_proxy = os.path.join(work_dir, surgery, "proxy", os.path.basename(p))
            with np.load(tool_mask.cache_path(clip_proxy, mdir)) as d:
                masks.update({str(o + int(k)): d[k] for k in d.files})
        np.savez_compressed(cache, **masks)
    out = tool_mask.analyze_clip(proxy, mask_cache=cache)
    del out
    first = clip_start + sum(frame_count(os.path.join(clips_dir, surgery, x))
                             for x in sorted(os.listdir(os.path.join(clips_dir, surgery)))
                             if x.endswith(".mp4") and
                             int(os.path.splitext(x)[0].split("_")[-1]) < nums[0])
    rec = {"surgery": surgery, "name": name, "clips": [os.path.basename(p) for p in paths],
           "clip_frames": counts, "proxy_offsets": offsets, "proxy_frames": n,
           "full_video": full, "proxy": proxy, "first_frame_on_full_video": first}
    with open(os.path.join(cdir, name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(f"{surgery} {name}: {len(paths)} clips, {sum(counts)} frames, proxy {n} frames, "
          f"starts at frame {first} of the full video ({first / 30.0:.2f} s)")
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description="Step 4 v2.4 on the clips_b surgeries.")
    p.add_argument("stage", choices=("step1", "footprints", "concat"))
    p.add_argument("surgery", help=f"a folder of media/clips_b, e.g. {', '.join(SURGERIES)}")
    p.add_argument("--clips", default=None, help="clip numbers, e.g. 1-5,8 (default all)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--ref-select", choices=("first", "scored"), default="first",
                   help="footprints: reference frames as v2.4 (first) or v2.4.1 (scored)")
    p.add_argument("--out", default=OUT_DIR, help="footprints: results go to <out>/<surgery>/")
    p.add_argument("--sampling", choices=("anchors", "anatomy"), default="anchors",
                   help="footprints: points in three anchors (v2.4) or across the anatomy (v2.4.2)")
    p.add_argument("--anatomy-points", type=int, default=384)
    p.add_argument("--long-lock", default=None,
                   help="footprints: a lock file shared by parallel workers; clips over "
                        "--long-frames proxy frames run one at a time")
    p.add_argument("--long-frames", type=int, default=400)
    p.add_argument("--extra", default="",
                   help="footprints: more 04_footprint_cotracker flags, one quoted string "
                        "(e.g. \"--motion flow --handover --dump\")")
    args = p.parse_args(argv)
    clips = parse_clips(args.clips)
    if args.stage == "step1":
        step1(args.surgery, clips)
    elif args.stage == "concat":
        concat(args.surgery, clips)
    else:
        footprints(args.surgery, clips, args.device, out_dir=args.out, ref_select=args.ref_select,
                   sampling=args.sampling, anatomy_points=args.anatomy_points,
                   extra=shlex.split(args.extra), long_lock=args.long_lock,
                   long_frames=args.long_frames)


if __name__ == "__main__":
    main()
