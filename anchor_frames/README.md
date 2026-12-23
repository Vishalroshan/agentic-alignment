# Anchor frames (stage 3)

- **Purpose:** Representative frames per clip, chosen by instrument/tissue tracking (`tracking/`), imported into one anchors file.
- **Inputs:** the tracking run's outputs (`$ANCHOR_TRACKING_ROOT/results`) and `data/<case>/clips/`
- **Outputs:** `outputs/<case>/anchor_frames/<run>/{anchors.json, frames/, tool_masks/}`
- **Usage:** `bash tracking/scripts/run_C_clips_b.sh` (GPU), then `aa-anchor-frames case_a`
- **Status:** run on real cases

## Details

Independent CPU project. Imports the reference frames chosen by the tracking run (`tracking/`, "Run C") as anchors; it runs no model, selects no reference and adds no fallback anchors. Install from root with `python -m pip install --no-deps -e ./common -e ./anchor_frames` (needs NumPy and OpenCV). Ground truth and step-labelled folders are never read.

```bash
aa-anchor-frames                     # every case under data/ with Run C results (case_e has none)
aa-anchor-frames case_b --legacy $ANCHOR_TRACKING_ROOT/results --data data --outputs outputs
```

**Inputs (read only).** `<legacy>/footprints_C_spread_clips_b/<case>/clip_NNN/` (`references.csv`, `tracks.json`; Run C), `<legacy>/clips_b/<case>/proxy/clip_NNN.mp4` (15 FPS, every 2nd frame), `<legacy>/clips_b/<case>/tool_masks/clip_NNN_masks_fused.npz` (step-1 SAM3 fused instrument masks, keyed by proxy frame, as Run C loaded them), `data/<case>/clips/` (only to check frames), `outputs/timeline_checks/v1/<case>.json` (clip lengths, clip_001 at recording frame 10) and `outputs/<case>/vjepa/v1/timeline.json` (`source_offset_frames`). The run directory `clip_006_duplicate_ref_bug_case_d` and `case_d/links_clips_3-13_earlier` are superseded runs and are not read.

**Outputs.** `outputs/<case>/anchor_frames/<run>/frames/<anchor_id>.png` (proxy frame exactly as decoded, no overlay), `tool_masks/<anchor_id>.png` (0/255; only where the cache has a mask at that frame) and `anchors.json`. The directory must be new or empty.

`anchors.json`: `sources`, `timing`, `tracking_artifacts` (what Run C's per-clip `tracks.npz`, `tracks.json`, `registration.csv`, `reference_links.csv` and per-case `case_segments.json`, `clip_links.csv` hold; nothing is copied), `anchors` in surgery-time order, `clips_without_anchors` and `validation`. Each anchor: `anchor_id` (`<case>_<clip>_f<proxy frame>`), `clip`, `proxy_frame`, `proxy_fps`, `clip_frame` (= 2 × proxy frame), `clip_time_s`, `recording_frame` (= 10 + preceding clip frames + clip frame), `surgery_frame` / `surgery_time_s` (V-JEPA timeline: recording frame − `source_offset_frames`, so −10 for case_d), `image`, `tool_mask` (`null` when missing) with `tool_mask_status` (`present`, `no_mask_at_frame`, `no_mask_cache_for_clip`), `selection_reason` (tracks.json), `segment` (Run C segment in the clip), `case_segment_group` (case_segments.json group, `null` if Run C grouped none), `tracking` (`run_dir`, `ref_index` for the `r<i>_*` keys of tracks.npz, `tissue_mask_names`, `base`, `base_err_px`, `link`, Run C `frame_status`), `run_c_reference` (the references.csv row) and `problems`.

**Validation (in `anchors.json`).** references.csv rows = tracks.json refs = imported anchors; Run C clip directories = the clip timeline; proxy length = ceil(clip frames / 2) at 15 FPS; for case_d, clip starts equal the reconstruction's clip spans; surgery frames inside the V-JEPA timeline; each extracted frame compared (grey thumbnails) with clip frames 2f ± 4 of `data/<case>/clips`, flagged in `problems` when another frame matches better. Tests: `python -m pytest -q anchor_frames/tests`.
