# Shared timeline and cache library (used by every stage)

- **Purpose:** Timeline, V-JEPA cache and trajectory readers/validators shared by the stages. No model logic.
- **Inputs:** library only
- **Outputs:** library only
- **Usage:** imported by the stage packages
- **Status:** used in all runs

## Details

Install the small `alignment_common` package with each standalone stage. NumPy is the only runtime dependency. It owns the legacy processed timeline and readers, not any model logic.

**Timeline:** native 30 FPS, concatenation of source clips in lexicographic order. Frame indices are zero-based; `start_s`/`end_s` define half-open intervals, legacy `end_frame` is inclusive. `anchors.jsonl` must contain every clip, including no-tool clips, with its native frame count. The existing data cannot supply raw-video timestamps. Future stages must record the mapping rather than equating processed and raw time.

**Timeline (`timeline.json`, v1):** `schema_version=1`, `timeline="processed_video"`, `fps=30.0`, `sources` (ordered `{name, n_frames, optional path}`), `n_frames` (sum), `duration_s`, `source_offset_frames` (recording frame of processed frame 0), optional `provenance`. `make_timeline`/`load_timeline`/`validate_timeline`, `timeline_from_masks_run` (from anchors.jsonl) and `timeline_clips` (same spans as `source_clips`). `aa-vjepa` writes it beside each cache; the boundary stage reads it instead of a masks run. Unit grouping from explicit lengths: `units_from_lengths`.

**Legacy cache:** `units.json` lists ordered units, with `name`, `clips`, `n_frames`, `offsets`, `lengths`; `emb/<unit>.npz` contains `traj_full`, `traj_anat_toolaware`, `traj_tool`, `tool_frac`, `valid`, `k_anat`, `frame_idx`, `real`. For T tubelet rows and D features, the three trajectories are T×D, tool_frac/valid/k_anat are length T, frame_idx/real length 2T. Valid requires both sampled frames real and at least 24 non-tool in-FOV tokens. `load_full_scene` converts valid row timestamps to the unit offset plus midpoint of the two native frame indices, divided by 30, sorts by time, and normalizes features in float64 with the legacy epsilon. Anatomy features are pooled from full attention, not tool-free attention. `verify_cache` validates manifest/file completeness and array shapes. Boundary CLI separately verifies the case timeline and rejects a limited run.

**Generic trajectory NPZ (optional):** scalar integer `schema_version=1`, scalar string `timeline="processed_video"`, float64 `timestamps_s` shape (N,) strictly increasing, nonnegative, finite; float64 `features` shape (N,D), finite and row L2-normalized (zero rows allowed). The boundary scorer uses these values without an extra normalization. This format does not include a raw-time map, case ID or provenance; carry those in accompanying run metadata. Match the same source-clip timeline and sampling cadence (~0.5 s) to use the frozen detector. Generic validation cannot establish that independently produced arrays came from the claimed surgery; the caller is responsible for provenance.

**Boundary outputs:** dense scores include case, time_s, frame, raw RBF-MMD, left/right support, support fraction and sigma. Peak table adds rank, percentile and selection. `inference_manifest.json` has run parameters, upstream input paths, timeline source and `source_offset_frames`. Metadata changes are additive relative to the starter; CSV columns and legacy NPZ fields are unchanged.
