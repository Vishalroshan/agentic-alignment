# Data layout and file formats

No data is included in this repository. This page describes what each stage expects and writes, so that a new case
can be prepared. `examples/synthetic/make_case.py` writes a small, fully synthetic instance of the files marked (S).

Times: the **recording** axis is seconds on the original video (`data/<case>/raw/<case>.mp4`, 30 fps). The
**processed** axis starts at the first micro-clip; `source_offset_frames` (recording frame of processed frame 0) maps
one to the other: `recording_s = processed_s + source_offset_frames / 30`.

## Inputs (`data/<case>/`, never committed)

| path | content | read by |
|---|---|---|
| `raw/<case>.mp4` | full recording, 30 fps | `microclips/verify_timelines.py`, `aa-vjepa --video` |
| `clips/clip_NNN.mp4` | micro-clips in order, tiling the recording (stage 1; see `microclips/README.md`) | most vision stages |
| `processed/<case>.mp4`, `processed/timeline.json` | only when no full recording exists (`microclips/reconstruct_from_clips.py`) | `aa-vjepa` |
| `operative_note/*.pdf` | exactly one operative-note PDF | `aa-note-steps` |
| `ground_truth/steps.json` (S) | step annotation: `{"clips": [{"step", "phase", "start_seconds", "end_seconds"}]}`, recording seconds, in order | evaluation only |
| `ground_truth/clip_steps.csv` | optional per-clip spans `start_s,end_s` (recording seconds) for timeline checks | evaluation only |

Anchor tracking keeps its own data folder (`$ANCHOR_TRACKING_ROOT`): clips under `media/clips_b/<case>/clip_NNN.mp4`
(the same clips as `data/<case>/clips/`, e.g. symlinked), results under `results/`.

## Configuration (`configs/`, never committed; evaluation only)

- `ground_truth_alignment.json` (S): `{"cases": {"<case>": {"status": "verified" | ...}}}`. Metrics are reported only
  for `verified` cases whose automatic timeline checks pass.
- `procedural_step_map.json` (S): `{"cases": {"<case>": {"labels": {"<annotation label>": [note step ids]}}}}`, written
  after predictions are frozen; unmapped labels are reported, not guessed.

## Outputs (`outputs/<case>/<stage>/<run>/`, never committed)

| stage | folder | main files |
|---|---|---|
| 1 | `outputs/timeline_checks/v1/<case>.json` | clip offset and frame counts |
| 2 | `vjepa/v1/` | `timeline.json`, `units.json`, `emb/<unit>.npz` (schemas: `common/README.md`) |
| 2 | `boundary_proposals/v1/` | `boundary_scores.csv`, `boundary_peaks.csv`, `inference_manifest.json` |
| 3 | `anchor_frames/v1/` | `anchors.json`, `frames/<anchor_id>.png`, `tool_masks/` (`anchor_frames/README.md`) |
| 4 | `dino_embeddings/{v1,v2}/` | `features.npz`, `similarities.npz`, consecutive-similarity CSVs |
| 5 | `qwen_descriptions/v1/` | `observations.jsonl` (S), one record per clip |
| 6 | `numerical_grouping/v1/` | `microclip_index.json` (S), `groupings.json` (S), `vjepa_edge_scores.csv` (S), `dino_edge_scores.csv` (S) |
| 7 | `semantic_refinement/v1/` | `refined_groupings.json` (frozen), `signatures.json`, `comparisons.json`, `requests.jsonl`, `manifest.json` |
| 8 | `note_steps/<run>/` | `note.txt`, `steps.json` (model), `steps_reviewed.json` (S; reviewed, see below) |
| 8 | `note_densification/{v1,v2}/` | densified step signatures; `alignment_ready.json` (v2) |
| 9 | `procedural_alignment/<run>/` | `compatibility.json`, `alignments.json`, `refinements.json`, `final_segmentation.json` (frozen), `manifest.json` |
| 10 | `evaluation/<stage>_<run>/` | `evaluation.json`, `evaluation.md` |

The V-JEPA output folder keeps its original name `vjepa/` (the code package is `vjepa_embeddings`).

Every model stage caches each request by the SHA-256 of its prompt (`requests.jsonl`), so a rerun repeats no
generation, and writes a `manifest.json` with input and prompt hashes. "Frozen" files have their SHA-256 in the
manifest; evaluation refuses to score a file whose hash differs.

## Key formats (fields the downstream code reads)

**`observations.jsonl`** (stage 5), one JSON record per clip:
`case`, `clip`, `status` (`ok` / `invalid` / ...), `frames` [`label`, `surgery_time_s`, `usable`, `frame_id`, ...],
`frame_observations` [`label`, `frame_id`, `surgery_time_s`, `tissue`, `cavities_openings`, `instrument`
{`entry`, `interaction_region`}, `blood`, `visibility`, `tissue_observable`, `change_from_previous`],
`temporal_observations` [`labels`, `surgery_interval_s`, `observed_changes`, `persistent_structures`,
`possible_explanations`, `camera_movement`, `activity` {`interaction_region`, `progression`, `same_structure_focus`,
`actions` [`action`, `certainty`, `frames`]}, `uncertainties`], plus the raw model response per batch (`batches`).

**`microclip_index.json`** (stage 6): `fps`, `source_offset_frames`, `clips` [`index`, `clip_id`,
`recording_start_frame`, `recording_end_frame`, `start_s`, `end_s`, `duration_s` (processed axis), `vjepa` (rows),
`anchors`, `observations` {`file`, `line`}].

**`groupings.json`** (stage 6): `hypotheses` [`id` (e.g. `dp:vjepa+dino`), `n_groups`, `boundaries` / `alternatives`
[`edge`, `time_s`, `recording_time_s`, `status`, ...], `groups` [`clips`, ...]]. Edge `e` is the junction between
clip `e` and clip `e+1` (0-based).

**Edge-score CSVs** (stage 6): one row per edge. `vjepa_edge_scores.csv`: `k2` (RBF-MMD over 2 clips each side, used
downstream), `insufficient`, and other window sizes. `dino_edge_scores.csv`: `full_*`, `anatomy_*`, `local_*`
residual similarity, `observable`, `bridged` per crop.

**`steps_reviewed.json`** (stage 8): `steps` [`step_id`, `step_name`, `anatomical_target`, `description`, `actions`,
`instruments`, `spatial_details`, `expected_anatomical_change`, `video_observability`, `source_text`,
`uncertainties`] and `provenance`. It is `steps.json` after a manual, rule-based review (written conventions; the
review in the experiments was done with a coding assistant); no code in this repository produces it.

**`final_segmentation.json`** (stage 9): `configs` [`id` (e.g. `dp:vjepa+dino+original`, `...+fixed`), `start`,
`notes`, `initial` / `final` {`groups` [`key`, `clips`, `recording_start_s`, `recording_end_s`, `step`],
`boundaries` [`edge`, `recording_time_s`]}].
