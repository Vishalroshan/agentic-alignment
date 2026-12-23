# DINO embeddings (stage 4)

- **Purpose:** DINOv2 appearance features of the anchor frames (whole view, anatomy only, operated region) and their similarities.
- **Inputs:** `outputs/<case>/anchor_frames/v1/`
- **Outputs:** `outputs/<case>/dino_embeddings/{v1,v2}/` (features, similarities)
- **Usage:** `aa-dino-embeddings case_a`; `aa-dino-embeddings-local case_a`
- **Status:** run on real cases (GPU)

## Details

Independent GPU project. Computes static DINOv2 similarity between the imported Run C anchor frames. It reads no annotations, does not combine scores and chooses no thresholds. Install from the root with `python -m pip install --no-deps -e ./dino_embeddings` (needs NumPy, OpenCV, torch and matplotlib; on this machine use `tis_seg`).

```bash
aa-dino-embeddings                 # case_b case_c case_a case_d
aa-dino-embeddings case_d --outputs outputs --device cuda --batch-size 16
```

**Model.** The DINOv2 model (the one the tracking code uses) is `dinov2_vitb14_reg`, loaded through `torch.hub` from the local cache `~/.cache/torch/hub/facebookresearch_dinov2_main` (offline, with weights in `~/.cache/torch/hub/checkpoints/`). The model is loaded once per process and inference runs in batches of 16. Preprocessing is the same as `core/tissue_regions.py`:
- Crop the image to the square bounding box of the view circle.
- Resize it to 644 px with `INTER_AREA`, giving a 46 × 46 grid of 14 px patches.
- Apply ImageNet normalisation.
- Take `x_norm_patchtokens` and L2-normalise each patch.

**Features.** One forward pass per anchor gives two mean-pooled vectors, each L2-normalised:
- `full`: patches at least 50% inside the field of view.
- `anatomy`: the same patches, minus instrument patches, meaning those where the imported tool mask covers ≥ 30% (`tool_cover` in `tissue_segmentation`).

If an anchor has no tool mask, its `anatomy` vector is NaN and marked invalid. A missing mask is never treated as "no instrument".

The field of view is the disc from Run C's `view_circle.json`. The raw per-clip FOV mask is not cached, so the circle is an approximation of it.

**Inputs (read only).**
- `outputs/<case>/anchor_frames/v1/anchors.json`, `frames/` and `tool_masks/`.
- `view_circle.json` from each anchor's `tracking.run_dir`.

**Outputs.** Written to `outputs/<case>/dino_embeddings/<run>/`, which must be new or empty. Anchors are always in the order of `anchors.json`.
- `features.npz`:
  - `anchor_id`, `clip`, `surgery_time_s`, `recording_frame`, `tool_mask_status`.
  - `full` and `anatomy`, each (N, 768), with NaN where unavailable.
  - `full_valid` and `anatomy_valid`.
  - `n_fov_patches`, and `n_tool_patches` (−1 when there is no mask).
- `similarities.npz`: `anchor_id`, plus N × N cosine matrices `full` and `anatomy` (NaN rows and columns for invalid anchors), with their validity masks.
- `consecutive_similarity.csv`: one row per adjacent anchor pair, with the columns
  - `anchor_a`, `anchor_b`, `clip_a`, `clip_b`, `same_clip`;
  - surgery times, recording frames and `dt_s`;
  - cosine and distance (1 − cosine) for each feature, left blank when unavailable.
- `similarity_matrix.png`: both matrices, with axes in anchor order and tick labels in surgery seconds. Grey means unavailable.

## v2: operated-region (local) feature

```bash
aa-dino-embeddings-local           # needs v1 outputs; writes outputs/<case>/dino_embeddings/v2/
```

The activity region is built only from existing Run C artifacts in each anchor's `tracking.run_dir`. Nothing is re-tracked, re-segmented or chained, and no annotations are read. The tips come from one of three sources, in order:
- `history`: tips with `tip_status == "reliable"` (`samples.csv`) in the frames Run C fitted to this reference, i.e. `tracks.npz` `ref_index` equals the reference's index and `used` is True. Their base-view positions (`tip_ref_x/y`, which equal `T⁻¹ · tip`) are mapped into the reference with its link `r<i>_base_T`.
- `anchor_tip`: used when the reference received no such frames. Many hand-over references never do, because later frames were still fitted to an earlier reference, and no transform links them. The source is then the anchor frame's own reliable tip.
- `none`: neither exists, so the feature is unavailable.

The ROI is the union of discs of radius 0.25 × the view radius around the tips. This value was fixed in advance and not tuned. Pooled patches are those that are in the ROI, in the view and not instrument (v1 rules). If there is no tool mask, the feature is unavailable. The forward pass and preprocessing are identical to v1. v1's full-scene features are recomputed and must match `v1/features.npz` exactly; they are not stored again.

v2 outputs:
- `features.npz`: `anchor_id`, `local`, `local_valid`, `local_source`, `local_reason` (`no_reliable_tip`, `no_tool_mask` or `roi_no_usable_patch`), `n_tips`, `n_roi_patches` and `global_features` (the path to v1).
- `similarities.npz` and `consecutive_similarity.csv` (local only).
- `activity_rois.jpg`: 16 anchors evenly spaced in order. Green marks pooled patches, red instrument patches and yellow tips; patches outside the view are dimmed.
- `evaluation_summary.json`, written by `aa-evaluate-anchors-local` for verified cases.

Ground-truth comparison lives in `evaluation`, for verified cases only (`aa-evaluate-anchors` for v1, `aa-evaluate-anchors-local` for v2). Tests: `python -m pytest -q dino_embeddings/tests`.
