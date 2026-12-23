"""Static DINOv2 similarity between imported anchor frames (no annotations read).

    aa-dino-embeddings                  # case_b case_c case_a case_d
    aa-dino-embeddings case_d --outputs outputs

Per anchor of outputs/<case>/anchor_frames/v1/anchors.json, one DINOv2 ViT-B/14-reg
forward pass (the tissue_segmentation model and preprocessing: square crop of the Run C
view circle's bounding box, 46 x 46 patches of 14 px, ImageNet normalisation) gives
L2-normalised patch tokens. Two vectors are mean-pooled from it and L2-normalised:
  full     patches at least half inside the view circle;
  anatomy  those patches minus instrument patches (imported tool mask covers >= 30%,
           tissue_segmentation's tool_cover). No mask -> anatomy unavailable (NaN),
           never "no instrument".
Writes features.npz, similarities.npz, consecutive_similarity.csv, similarity_matrix.png
under outputs/<case>/dino_embeddings/v1/.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

GRID = 46
PATCH = 14
TOOL_COVER = 0.3
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
HUB_REPO = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
MODEL = "dinov2_vitb14_reg"
CASES = ("case_b", "case_c", "case_a", "case_d")


def load_model(device="cuda", repo=HUB_REPO):
    """The cached tissue_segmentation DINOv2 (torch.hub, local source: no download)."""
    import torch
    return torch.hub.load(repo, MODEL, source="local").eval().to(device)


def view_masks(shape, circle, tool=None):
    """(crop box, valid patch grid, instrument patch grid or None) for one frame."""
    h, w = shape
    fov = np.zeros((h, w), np.uint8)
    cv2.circle(fov, (int(round(circle["cx"])), int(round(circle["cy"]))), int(round(circle["radius"])), 1, -1)
    ys, xs = np.nonzero(fov)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    grid = lambda m: cv2.resize(m[y0:y1, x0:x1].astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA)
    valid = grid(fov) >= 0.5
    toolp = None if tool is None else valid & (grid(tool > 0) >= TOOL_COVER)
    return (y0, y1, x0, x1), valid, toolp


def preprocess(bgr, box):
    y0, y1, x0, x1 = box
    rgb = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, (GRID * PATCH,) * 2, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return ((img - MEAN) / STD).transpose(2, 0, 1)


def pool(tokens, sel):
    """Mean of the selected L2-normalised patch tokens, L2-normalised; NaN if none."""
    if not sel.any():
        return np.full(tokens.shape[-1], np.nan, np.float32)
    v = tokens[sel.ravel()].mean(0)
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


def patch_tokens(model, batch, device):
    import torch
    with torch.inference_mode():
        f = model.forward_features(torch.from_numpy(np.stack(batch)).to(device))["x_norm_patchtokens"]
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()


def cosine_matrix(X, valid):
    S = X @ X.T
    S[~valid, :] = np.nan
    S[:, ~valid] = np.nan
    return S


def plot(path, case, t, S_full, S_anat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#bbbbbb")
    lo = np.nanmin([np.nanmin(S_full), np.nanmin(S_anat) if np.isfinite(S_anat).any() else 1])
    for ax, S, name in zip(axes, (S_full, S_anat), ("full scene (in FOV)", "anatomy (instrument patches removed)")):
        im = ax.imshow(np.ma.masked_invalid(S), cmap=cmap, vmin=lo, vmax=1, interpolation="nearest")
        ticks = np.linspace(0, len(t) - 1, 9).round().astype(int)
        labels = [f"{t[i]:.0f}" for i in ticks]
        ax.set_xticks(ticks, labels)
        ax.set_yticks(ticks, labels)
        ax.set_title(f"{case}: {name}")
        ax.set_xlabel("anchor (in order), tick = surgery time (s)")
        ax.set_ylabel("anchor (in order), tick = surgery time (s)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="cosine similarity (grey = unavailable)")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def process_case(case, model, outputs, device="cuda", batch_size=16, run="v1"):
    outputs = Path(outputs)
    src = outputs / case / "anchor_frames" / "v1"
    out = outputs / case / "dino_embeddings" / run
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; use a new run id")
    anchors = json.load(open(src / "anchors.json"))["anchors"]
    n = len(anchors)
    full, anat = np.full((n, 768), np.nan, np.float32), np.full((n, 768), np.nan, np.float32)
    n_fov, n_tool = np.zeros(n, int), np.full(n, -1, int)
    circles = {}
    jobs, metas = [], []

    def flush():
        if not jobs:
            return
        tok = patch_tokens(model, jobs, device)
        for k, (i, valid, toolp) in enumerate(metas):
            full[i] = pool(tok[k], valid)
            if toolp is not None:
                anat[i] = pool(tok[k], valid & ~toolp)
        jobs.clear()
        metas.clear()

    for i, a in enumerate(anchors):
        if a["image"] is None:
            continue
        img = cv2.imread(str(src / a["image"]))
        run_dir = a["tracking"]["run_dir"]
        if run_dir not in circles:
            circles[run_dir] = json.load(open(os.path.join(run_dir, "view_circle.json")))
        tool = cv2.imread(str(src / a["tool_mask"]), cv2.IMREAD_GRAYSCALE) if a["tool_mask"] else None
        box, valid, toolp = view_masks(img.shape[:2], circles[run_dir], tool)
        n_fov[i] = int(valid.sum())
        if toolp is not None:
            n_tool[i] = int(toolp.sum())
        jobs.append(preprocess(img, box))
        metas.append((i, valid, toolp))
        if len(jobs) == batch_size:
            flush()
    flush()
    fv, av = np.isfinite(full).all(1), np.isfinite(anat).all(1)
    ids = np.array([a["anchor_id"] for a in anchors])
    clips = np.array([a["clip"] for a in anchors])
    t = np.array([a["surgery_time_s"] for a in anchors], float)
    rec = np.array([a["recording_frame"] for a in anchors], int)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "features.npz", anchor_id=ids, clip=clips, surgery_time_s=t,
                        recording_frame=rec, full=full, anatomy=anat, full_valid=fv, anatomy_valid=av,
                        n_fov_patches=n_fov, n_tool_patches=n_tool,
                        tool_mask_status=np.array([a["tool_mask_status"] for a in anchors]))
    S_full, S_anat = cosine_matrix(np.nan_to_num(full), fv), cosine_matrix(np.nan_to_num(anat), av)
    np.savez_compressed(out / "similarities.npz", anchor_id=ids, full=S_full, anatomy=S_anat,
                        full_valid=fv, anatomy_valid=av)
    with open(out / "consecutive_similarity.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "anchor_a", "anchor_b", "clip_a", "clip_b", "same_clip", "time_a_s", "time_b_s",
                    "recording_frame_a", "recording_frame_b", "dt_s", "full_cosine", "full_distance",
                    "anatomy_cosine", "anatomy_distance"])
        for i in range(n - 1):
            sf, sa = S_full[i, i + 1], S_anat[i, i + 1]
            fmt = lambda x: "" if np.isnan(x) else round(float(x), 6)
            w.writerow([i, ids[i], ids[i + 1], clips[i], clips[i + 1], int(clips[i] == clips[i + 1]),
                        round(t[i], 4), round(t[i + 1], 4), rec[i], rec[i + 1], round(t[i + 1] - t[i], 4),
                        fmt(sf), fmt(1 - sf), fmt(sa), fmt(1 - sa)])
    plot(out / "similarity_matrix.png", case, t, S_full, S_anat)
    return {"case": case, "anchors": n, "full_valid": int(fv.sum()), "anatomy_valid": int(av.sum()),
            "consecutive_pairs": n - 1,
            "consecutive_anatomy_valid": int((av[:-1] & av[1:]).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*", default=list(CASES))
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--run", default="v1")
    a = p.parse_args()
    model = load_model(a.device)
    for c in a.cases:
        print(json.dumps(process_case(c, model, a.outputs, a.device, a.batch_size, a.run)), flush=True)


if __name__ == "__main__":
    main()
