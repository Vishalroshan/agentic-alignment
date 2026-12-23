# Claude procedural alignment workspace (@@alias@@)

This workspace holds cached evidence for one endoscopic sinus surgery video (@@alias@@). Claude Opus uses it to align
the video's groups of short clips with the documented operative-note steps; the instructions are in
`TASK_PROMPT.md`. Every file here was exported from outputs that already existed. No model was rerun and no
features were extracted.

## Not included
- Ground-truth annotations and any evaluation results.
- Earlier procedural alignment predictions (the Qwen run).
- Quarantined or rejected anatomical claims (layer B). Only the alignment-ready layers A and C are included.
- The raw operative note.
- Patient images and video. Some files still contain paths such as `outputs/@@alias@@/anchor_frames/.../*.png` or
  `data/@@alias@@/clips/clip_NNN.mp4`. These are provenance strings only; the files they name are not here.
- Patient identifiers. The case label is a pseudonym, used in every ID (for example
  `@@alias@@_clip_002_f0010`). Clinically relevant wording in note excerpts is kept.

## Timestamps
- 30 fps. Times are in **processed seconds**, the V-JEPA timeline.
@@offset_sentence@@- The video has @@n_clips@@ consecutive micro-clips (`clip_001` … `@@last_clip@@`) that tile @@t0@@–@@t1@@ s with no gaps. Clip 1
  starts at frame @@rec_offset@@ (`recording_offset_frames`).
- **Edge `e`** is the junction between clip `e` and clip `e+1`, numbered from 0 in clip order. Its time is the start
  of the later clip. Boundaries can only lie on edges.
- Frame labels in observations (`F1`, `F2`, …) are per clip. The full frame ID is
  `@@alias@@_clip_NNN_<c|f>FFFF`, where `FFFF` is the frame number within the clip:
  - `f`: an anchor frame;
  - `c`: a supplementary start or end frame.

## Evidence files (`evidence/`)

| # | file | content |
|---|---|---|
| 1 | `01_microclip_index.json` | per clip: `clip_id`, `index`, start and end frames and seconds, `duration_s`, the clip's `vjepa` rows (`npz_rows`, `n_rows`, `context_outside_frac`, a `short` flag), its `anchors` (`anchor_id`, `surgery_time_s`, DINO feature row, validity of the @@crops_index@@ crops) and the line of its record in `04_05`. `checks` holds the timestamp consistency checks, which all passed. |
| 2 | `02_vjepa_clip_similarity.npz` | @@n_clips@@×@@n_clips@@ matrices: `cosine_mean_pooled` and `mmd2_unbiased` (RBF, bandwidth `sigma`), plus `clip_id` and `n_rows`. |
| 2 | `02_vjepa_edge_scores.csv` | per edge, V-JEPA change scores (MMD²) over several contexts: `k1`/`k2`/`k3` = 1, 2 or 3 clips per side; `d4`/`d8`/`d16` = ±4, 8 or 16 s. Each has `n_left`/`n_right`. `insufficient` means fewer than 4 rows on a side. `shared_window` means both sides fall inside one 16 s V-JEPA window, so the context overlaps. Higher = more change. |
| 3 | `03_dino_clip_similarity.npz` | @@n_clips@@×@@n_clips@@ clip-pair DINO cosine statistics, mean and median over anchor pairs, with the anchor-pair counts. @@crops_clip@@ NaN = no valid anchors. |
| 3 | `03_dino_edge_scores.csv` | per edge and crop: similarity of the last anchors before the edge to the first anchors after it (`*_sim`); the time gap between them; similarity expected for that gap (`*_expected`); and `*_residual` = sim − expected (negative = more change than usual). `*_bridged` means anchorless clips were skipped; `*_observable` = false means no score. |
| 3 | `03_dino_gap_curve.json` | expected similarity as a function of time gap, per crop (median over all anchor pairs). |
| 3 | @@anchor_sim_files@@ | @@n_anchors@@×@@n_anchors@@ anchor-pair cosine matrices (@@anchor_sim_crops@@), with `anchor_id` and per-crop validity. |
| 3 | `03_dino_anchor_consecutive_*.csv` | similarity of consecutive anchor pairs, with clips, times and recording frames. |
| 4–5 | `04_05_clip_observations.jsonl` | one record per clip, written by Qwen3.5-9B (vision) from the frames. `frame_observations` holds the **per-anchor frame descriptions**, one per frame (`frame_id`, `surgery_time_s`, `source`, plus `tissue`, `cavities_openings`, `instrument` entry and interaction region, `blood`, `visibility`, `tissue_observable`, `change_from_previous`). `temporal_observations` holds the **per-clip temporal descriptions** (`observed_changes`, `possible_explanations` (inferred), `persistent_structures`, `camera_movement`, and `activity`: interaction region, actions, progression, same_structure_focus), plus `uncertainties`. `batches[].raw_response` is the model's raw text; `coverage` and `event` give the clip's frame span. |
| 6 | `06_numerical_groupings.json` | the numerical grouping `dp:vjepa+dino`: coherence dynamic programming over combined V-JEPA and DINO clip distances. It has `boundaries` (edge, time, score), `alternatives` (near-threshold or unobservable edges) and `groups`. |
| 7 | `07_semantic_refined_groupings.json` | the semantic refinement of start `dp:vjepa+dino` (@@n_dp_start@@ groups → **@@n_dp@@**). It has `original` and `refined` groups and boundaries, the added and removed edges, and every revision with the model's judgement. |
| 7 | `07_semantic_signatures.json` | a structured signature for every group the semantic stage assessed: `initial_state`, `visible`, `dominant_activity`, image-relative `activity_location`, `progression`, `persistent_structures`, `anatomical_changes`, `final_state`, `uncertainties`. It also has a consistency judgement (`retain`/`split`) and `support`, which resolves frame labels `cK.Fj` to frame IDs. Groups are keyed `clip_A..clip_B`. |
| 7 | `07_semantic_comparisons.json` | adjacent-group judgements (`continuation`/`distinct`/`insufficient`, basis, evidence, reason), with the junction's numerical percentiles. |
| 8 | `08_operative_steps_reviewed.json` | @@n_steps@@ reviewed note steps (`step_id`, `step_name`, `anatomical_target`, `description`, `actions`, `instruments`, `spatial_details`, `expected_anatomical_change`, `endoscope_angle_degrees`, `source_text`, `uncertainties`) and `global_uncertainties`. |
| 9 | `09_alignment_ready_v2.json` | densified V2 notes, in two layers: **A**, documented facts each with a verbatim `quote`; **C**, visual hypotheses (expectations, not observations). Per step: `passages` (verbatim, step-specific), `term_flags` (ambiguous terms kept verbatim), `fields` (target, objective, initial, progression, modification, final, spatial, distinguishing), `visual_hypotheses`, `uncertainties`. Per adjacent pair (`pairs`): `target_relation`, `spatial`, `objective_change`, `activity_change`, `modification_change`, `distinguishing`, `shared`. In pair `[a, b]` some claims say "Step A/Step B", meaning step a and step b. |

## Limitations
- **Descriptions are text written by a 9B vision-language model.** It names neither anatomy nor instrument types
  (no "turbinate", "punch", "scissors"), and almost every observed action is "contact". Positions are relative to
  the image, and the endoscope moves. Each clip was described independently, so wording drifts between clips.
- **Numerical evidence** shows change in appearance and motion, not which intervention is happening. V-JEPA
  windows are 16 s, so short clips borrow context from their neighbours (`context_outside_frac`). Some clips
  have no valid DINO anchors.
- **Semantic groupings and signatures** are Qwen3.5-9B text judgements with greedy decoding.@@convergence@@
- **Note steps**:
  - extracted from a speech-to-text note, then reviewed by a coding assistant, not by a surgeon;
  - ambiguous terms are flagged, not corrected;
  - layer C hypotheses are unverified;
  - `spatial_details` in file 08 may hold anatomical readings that a surgeon has not verified.
- Developed on one case. The workspace has no answers to check against.
