"""Full-scene trajectory extraction with legacy geometry and output schema.

Input is either a legacy masks run (meta.json, anchors.jsonl, optional masks/) or a
single continuous video (--video). Video input needs no instrument masks: every token
counts as non-tool, so traj_full is unchanged and traj_anat_toolaware == traj_full.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
import cv2
import numpy as np
import torch
from .constants import (GRID, NUM_FRAMES, T_PRIME, TOKENS_PER_FRAME, TAU, TARGET_FPS, FPS)
from alignment_common.timeline import (build_units, summarise, units_from_lengths, make_timeline,
                                       timeline_from_masks_run, TIMELINE_FILE)
from alignment_common.provenance import git_revision
from .encoder import Encoder
from .tokens import sample_windows, timestep_valid, tubelet_coverage
from .video import VideoReader, compute_fov, tool_coverage
from .fov import estimate_fov_circle, fov_from_video, write_estimate
from .cache import verify_cache

def pool_by(Z, keep, sel, tokens_per_frame, n_t):
    """Mean of Z rows selected by `sel`, grouped into tubelet timesteps."""
    import torch
    D = Z.shape[1]
    out = torch.zeros(n_t, D, device=Z.device, dtype=torch.float32)
    cnt = torch.zeros(n_t, device=Z.device, dtype=torch.float32)
    if sel.numel():
        t_of = (keep[sel] // tokens_per_frame).to(Z.device)
        out.index_add_(0, t_of, Z[sel].float())
        cnt.index_add_(0, t_of, torch.ones_like(t_of, dtype=torch.float32))
    nz = cnt > 0
    out[nz] = out[nz] / cnt[nz, None]
    return out, cnt



def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2)+"\n")
    tmp.replace(path)

def video_frames(video):
    """Declared frame count of a 30 FPS video; refuse truncated files when ffprobe exists."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Cannot open {video}")
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not np.isclose(fps, FPS, atol=.01, rtol=0):
        raise ValueError(f"{video}: expected {FPS} FPS, got {fps}")
    if shutil.which("ffprobe"):
        out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                              "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0",
                              str(video)], capture_output=True, text=True).stdout.split()
        if out and int(out[-1]) < n:
            raise ValueError(f"{video} is truncated: {out[-1]}/{n} frames readable")
    return n


def extract(masks_run=None, out_dir=None, repo=None, checkpoint=None, clips_dir=None,
            fov_from=None, limit=0, device="cuda", precision="bf16",
            seek_each=False, allow_fill=False, compress=True,
            video=None, crop_x0=None, crop_side=None, source_offset_frames=0):
    if (masks_run is None) == (video is None):
        raise ValueError("Give exactly one of masks_run or video")
    out = Path(out_dir)
    estimate = None
    if masks_run is not None:
        masks_run = Path(masks_run)
        meta = json.loads((masks_run/"meta.json").read_text())
        clips_dir = Path(clips_dir or meta["clips_dir"])
        x0, side = int(meta["crop_x0"]), int(meta["crop_side"])
        units = build_units(masks_run)
        timeline = timeline_from_masks_run(masks_run)
        masks_dir = masks_run/"masks"
    else:
        video = Path(video).resolve()
        if video.suffix != ".mp4":
            raise ValueError("Video input must be an .mp4 file")
        clips_dir = video.parent
        n = video_frames(video)
        units = units_from_lengths([(video.stem, n)])
        timeline = make_timeline([{"name": video.stem, "n_frames": n, "path": str(video)}],
                                 source_offset_frames, provenance={"video": str(video)})
        masks_dir = None
        side = int(crop_side or 1080)
        if crop_x0 is None:
            estimate = estimate_fov_circle(video, side)
            x0 = estimate[0]["crop_x0"]
        else:
            x0 = int(crop_x0)
    if x0 < 0 or side <= 0 or limit < 0:
        raise ValueError("Invalid crop or limit")
    if not units or any(n<=0 for u in units for n in u["lengths"]):
        raise ValueError("Empty clip list or nonpositive frame count")
    if limit:
        units = units[:limit]
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; use a fresh directory. "
                              "Use --fov-from to reuse the previous FOV.")
    (out/"emb").mkdir(parents=True,exist_ok=True)
    if fov_from:
        dead = np.load(fov_from,allow_pickle=False)
    elif masks_run is not None:
        dead = compute_fov(clips_dir,x0,side)
    else:
        dead = fov_from_video(video,x0,side)
    if dead.shape != (GRID,GRID) or not np.isin(dead,[0,1]).all() or dead.all():
        raise ValueError("Invalid FOV mask")
    dead = dead.astype(bool)
    np.save(out/"fov_mask.npy",dead)
    if estimate is not None:
        write_estimate(out, estimate[0], estimate[1], dead)
    atomic_json(out/"units.json",units)
    atomic_json(out/TIMELINE_FILE,timeline)
    manifest = dict(schema_version=1,timeline="processed_video",
                    masks_run=str(masks_run.resolve()) if masks_run is not None else None,
                    input_video=str(video) if video is not None else None,
                    tool_masks="masks_run/masks" if masks_dir is not None else "none (all tokens non-tool)",
                    crop_source=("masks_run meta.json" if masks_run is not None else
                                 "estimated (fov_estimate.json)" if estimate is not None else "--crop-x0"),
                    fov_source=(str(Path(fov_from).resolve()) if fov_from else
                                "computed (legacy clip rule)" if masks_run is not None else
                                "computed (legacy 18-frame single-video rule)"),
                    source_offset_frames=timeline["source_offset_frames"],
                    clips_dir=str(clips_dir.resolve()),
                    crop_x0=x0,crop_side=side,tau=TAU,tool_tokens="RETAINED",
                    encoder="V-JEPA 2.1 ViT-L/16 @384",target_fps=TARGET_FPS,
                    window_frames=NUM_FRAMES,tubelet_timesteps=T_PRIME,
                    fov_dead_cells=int(dead.sum()), native_fps=FPS,
                    repo=str(Path(repo).resolve()),checkpoint=str(Path(checkpoint).resolve()),
                    precision=precision,device=device,seek_each=seek_each,
                    module_version="0.1.0", code_revision=git_revision(Path(__file__).parent),
                    encoder_revision=git_revision(repo),
                    allow_decode_fill=allow_fill,limit=limit,status="running")
    atomic_json(out/"meta.json",manifest)
    print(summarise(units),flush=True)
    enc = Encoder(repo,checkpoint,device,precision)
    # The same FOV keep set applies to every window; build/upload once.
    keep_cpu = torch.from_numpy(np.flatnonzero(np.tile(~dead.ravel(),T_PRIME)))
    keep = keep_cpu.to(enc.device)
    rows = []
    start = time.perf_counter()
    save = np.savez_compressed if compress else np.savez
    with VideoReader(clips_dir,x0,side,seek_each,allow_fill) as reader, \
         (out/"embed_results.jsonl").open("w") as log:
        for j,u in enumerate(units,1):
            stem,nfr = u["name"],u["n_frames"]
            wins = sample_windows(nfr,FPS,TARGET_FPS)
            cols = {k:[] for k in ("traj_full","traj_anat_toolaware","traj_tool",
                                    "tool_frac","valid","k_anat","frame_idx","real")}
            for idx,real in wins:
                frames = reader.read_unit(u,idx)
                cov = (tubelet_coverage(tool_coverage(u,idx,masks_dir,side)) if masks_dir is not None
                       else torch.zeros(T_PRIME,GRID,GRID))
                is_tool = (cov.reshape(-1)[keep_cpu]>TAU).to(enc.device)
                Z = enc(frames,keep)
                hf,cf = pool_by(Z,keep,torch.ones_like(is_tool),TOKENS_PER_FRAME,T_PRIME)
                ha,ca = pool_by(Z,keep,~is_tool,TOKENS_PER_FRAME,T_PRIME)
                ht,ct = pool_by(Z,keep,is_tool,TOKENS_PER_FRAME,T_PRIME)
                ca_cpu = ca.cpu()
                vals = (hf.cpu().numpy(),ha.cpu().numpy(),ht.cpu().numpy(),
                        (ct/(cf+1e-6)).cpu().numpy(),timestep_valid(real,ca_cpu),
                        ca_cpu.numpy().astype(np.int32),np.asarray(idx),real)
                for k,v in zip(cols,vals):
                    cols[k].append(v)
                del Z,frames,cov
            data = {k:np.concatenate(v) for k,v in cols.items()}
            path = out/"emb"/f"{stem}.npz"
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                save(f,**data)
            tmp.replace(path)
            v = data["valid"]
            tf = data["tool_frac"]
            row = dict(clip=stem,clips=u["clips"],n_frames=nfr,n_windows=len(wins),
                       n_valid=int(v.sum()),tool_frac_med=float(np.median(tf[v])) if v.any() else 0.,
                       tool_steps=int((tf[v]>0).sum()) if v.any() else 0)
            rows.append(row)
            log.write(json.dumps(row)+"\n")
            log.flush()
            print(f"[{j}/{len(units)}] {stem}: {len(wins)} windows, {v.sum()} valid",flush=True)
    result = verify_cache(out)
    manifest.update(status="complete", elapsed_seconds=time.perf_counter()-start,**result)
    atomic_json(out/"meta.json",manifest)
    print(f"Complete: {out} ({manifest['elapsed_seconds']:.1f}s)",flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--masks-run", help="legacy masks run (meta.json, anchors.jsonl, masks/)")
    p.add_argument("--video", help="single continuous 30 FPS .mp4; no instrument masks needed")
    p.add_argument("--crop-x0", type=int, help="video input: crop column (default: estimate the FOV circle)")
    p.add_argument("--crop-side", type=int, help="video input: square crop side (default 1080)")
    p.add_argument("--source-offset-frames", type=int, default=0,
                   help="video input: processed frame 0 = this frame of the original recording")
    p.add_argument("--out-dir")
    p.add_argument("--repo", help="V-JEPA source checkout")
    p.add_argument("--checkpoint", help="trusted local slim kwargs/state_dict checkpoint")
    p.add_argument("--clips-dir")
    p.add_argument("--fov-from")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--device",default="cuda")
    p.add_argument("--precision",choices=["bf16","fp32"],default="bf16")
    p.add_argument("--seek-each",action="store_true",help="legacy frame seeking for parity tests")
    p.add_argument("--allow-fill",action="store_true",help="legacy failed-frame fallback")
    p.add_argument("--uncompressed",action="store_true")
    p.add_argument("--verify-cache")
    a = p.parse_args()
    if a.verify_cache:
        print(verify_cache(a.verify_cache))
        return
    if not all((a.out_dir,a.repo,a.checkpoint)) or bool(a.masks_run) == bool(a.video):
        p.error("provide one of --masks-run/--video, plus --out-dir --repo --checkpoint; "
                "or --verify-cache")
    if a.masks_run and (a.crop_x0 is not None or a.crop_side or a.source_offset_frames):
        p.error("--crop-x0/--crop-side/--source-offset-frames apply to --video only")
    extract(a.masks_run,a.out_dir,a.repo,a.checkpoint,a.clips_dir,a.fov_from,
            a.limit,a.device,a.precision,a.seek_each,a.allow_fill,not a.uncompressed,
            a.video,a.crop_x0,a.crop_side,a.source_offset_frames)

if __name__=="__main__":
    main()
