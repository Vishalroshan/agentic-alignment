# V-JEPA embeddings (stage 2a)

- **Purpose:** Per-clip V-JEPA 2.1 video embeddings (motion/appearance trajectories over time).
- **Inputs:** `data/<case>/clips/` (+ instrument masks from `aa-vjepa-prepare`) or one continuous video
- **Outputs:** a cache directory: `units.json`, `timeline.json`, `emb/<unit>.npz`
- **Usage:** `aa-vjepa --video VIDEO --repo $VJEPA_REPO --checkpoint $VJEPA_CKPT --out-dir outputs/<case>/vjepa/v1`, or `--masks-run DIR` built by `aa-vjepa-prepare` (exact runs: `scripts/run_vjepa_and_boundaries.sh`)
- **Status:** run on real cases (GPU)

## Details

Install `common` and this project from the parent directory in your working V-JEPA environment: `python -m pip install --no-deps -e ./common -e ./vjepa_embeddings`. Requires NumPy, OpenCV, Torch and the external V-JEPA 2.1 checkout's dependencies (timm, einops). Tests require pytest and scipy. See root README for commands. This module does not import or invoke boundary proposals.

Source: `src/vjepa_embeddings/` — `encoder.py` loads the encoder; `video.py` decodes clips and masks; `tokens.py` implements token geometry and frame sampling; `fov.py` estimates the FOV circle/crop for direct video and computes the legacy single-video FOV mask; `extract.py` handles inference and CLI; `register.py` links an existing legacy cache under `outputs/` with provenance; `cache.py` re-exports the shared cache reader; `compare.py` validates against legacy output; `ranges.py` pools arbitrary time spans; `export.py` optionally writes a generic trajectory NPZ. Frozen geometry is in `constants.py`.

**Inputs** (exactly one):

- `--video PATH.mp4`: one continuous 30 FPS video, one unit. No instrument masks: every in-FOV token is non-tool, so `traj_full` is unchanged, `traj_anat_toolaware == traj_full`, `traj_tool`/`tool_frac` are zero and validity depends only on real (non-padded) frames. Crop: `--crop-x0` (and `--crop-side`, default 1080), or omitted to estimate it: the disc lit (grey > 20) in more than half of 60 sampled frames is fitted with a least-squares circle using only edge points away from the image border; the square crop (rows 0:side) is centred on the circle. `fov_estimate.json` and `fov_estimate.png` (mean frame, circle, crop, dead token cells) are written to the output directory before inference. FOV mask: `--fov-from`, else the legacy 18-frame single-video rule. A truncated video (fewer readable packets than declared frames, via ffprobe) is refused. `--source-offset-frames` records where processed frame 0 sits in the original recording.
- `--masks-run DIR` (legacy, unchanged): `meta.json` with `clips_dir`, `crop_x0`, `crop_side`; `anchors.jsonl` with every clip and `n_frames`; masks `masks/<clip_stem>/<frame:06d>.png`, optional (missing or misshaped masks are empty).

Model: V-JEPA 2.1 ViT-L/16 at 384, 4 FPS, 64 sampled frames, 2-frame tubelets, static FOV removal, instrument tokens retained during attention, short units merged forward (last backwards), reflection padding, BF16 CUDA inference, FP32 outputs. Use a trusted checkpoint only (`torch.load(..., weights_only=False)`).

CLI options: `--fov-from` reuse FOV; `--clips-dir` override masks-run input path; `--limit` smoke test; `--device cpu --precision fp32` diagnostic (not legacy BF16); `--seek-each` old decoder seeking; `--allow-fill` original failed-frame fallback; `--uncompressed` trade disk space for CPU time. Default fail on decoding errors. New/empty output directory required. No automatic resume. `aa-vjepa --help` shows all options.

Outputs: `meta.json`, `units.json`, `timeline.json`, `fov_mask.npy`, `embed_results.jsonl`, `emb/<unit>.npz` (+ `fov_estimate.*` when estimated). `aa-vjepa-register` makes a directory of symlinks to a complete legacy cache plus `timeline.json` and `provenance.json` (legacy settings, verify result, SHA-256 per file). `aa-vjepa-compare --old OLD --new NEW [--fields traj_full frame_idx real]` reports differences; `--fields` limits which must agree (use it for a mask-free run against a masks-run cache). `aa-vjepa-export --cache CACHE --out PATH.npz` exports normalized full-scene vectors without a model run. See the common README for schemas.
