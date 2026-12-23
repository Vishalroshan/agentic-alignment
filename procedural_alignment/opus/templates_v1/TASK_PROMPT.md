# Task: sequential operative-note alignment of @@alias@@

You are aligning one endoscopic sinus surgery video, available only as cached evidence, with its documented
operative-note steps. You will then decide whether the note supports revising the video's segmentation. Read
`README.md` first: it describes every evidence file, its fields, the time axis and the limitations.

## Rules
- **Workspace only.** Use only the files in `evidence/`. Do not open anything outside this workspace (parent
  directories, other repositories, hidden configuration, earlier conversations or memory). Do not use internet
  search, connectors or other retrieval. These rules also apply to any subagent you launch.
- **No answers exist here; do not look for any.** There are no annotations, evaluation results or earlier
  predictions in this workspace. Do not evaluate your output.
- **No outside anatomical knowledge.** Do not decide what a named structure looks like, where it lies, or which
  instrument a description shows. Use only what the observations and the note documents state. The observations
  never name anatomy or instruments; record such links as missing evidence, not as support.
- **Missing evidence is not contradictory evidence.** Something is contradictory only when an observed fact
  conflicts with a documented fact.
- **Inferred text is not observation.** The V2 layer-C `visual_hypotheses`, the observations'
  `possible_explanations` and lines marked INFERRED are hypotheses. They never count as support on their own.
- **Numbers support; they do not decide.** V-JEPA and DINO scores can back a judgement but cannot establish a
  boundary alone.
- **Image positions are not anatomy.** Positions are image-relative and the endoscope moves. An instrument
  appearing, disappearing or being exchanged, camera movement, bleeding and occlusion are not, by themselves, a
  change of intervention.
- **Do not run or install models**, and do not extract features. Small read-only scripts that parse the evidence
  files are fine.

## Experiments
Run two independent configurations with the same method:

| id | starting groups | note representation |
|---|---|---|
| `dp:vjepa+dino+original` | @@n_dp@@ groups: `07_semantic_refined_groupings.json`, start `dp:vjepa+dino`, `refined` | `08_operative_steps_reviewed.json` |
| `dp:vjepa+dino+v2` | the same @@n_dp@@ groups | `09_alignment_ready_v2.json` |

In the V2 configurations, use only `09_alignment_ready_v2.json` for note content. Where a pair claim's "Step A" or
"Step B" corresponds unambiguously to the pair's first or second step, resolve it, and list every resolution you
make. The original configurations must not use V2 content.

For each configuration:

1. **Group-to-step compatibility.** Compare every group with every plausible step. Use the group's signature
   (`07_semantic_signatures.json`) and its clips' frame and temporal descriptions (`04_05`). Consider:
   - anatomical structures;
   - activity type and progression;
   - instrument evidence;
   - observed versus expected anatomical modification;
   - spatial relationships where supported;
   - procedural context.

   For each proposed correspondence, record: compatibility (`compatible` | `partial` | `unclear` |
   `incompatible`), supporting evidence, contradictory evidence, missing evidence, alternative steps and
   uncertainty. Cite the evidence by clip IDs and frame IDs.
2. **Initial alignment.** Find a coherent correspondence between the chronological groups and the documented step
   order.
   - Treat note order as a soft prior, not a hard constraint.
   - Allow several consecutive groups per step, unmatched groups, unmatched steps, revisited steps and ambiguous
     assignments.
   - Do not force one-to-one matching or a fixed number of segments.
   - Do not change any boundaries.
3. **Note-guided refinement.** Do one round of revisions. Every revision must cite the video evidence behind it:
   clip and frame IDs plus the observed change or continuation.
   - **Merge** neighbouring groups only when their observed activity and anatomical progression show the same
     intervention continuing. Sharing a step label is not enough.
   - **Split** a group only when the observations show distinct documented interventions inside it. Do not split
     just to give another step a place.
   - Splits may use any clip edge, including edges removed by earlier refinement or not supported numerically
     (see `06_numerical_groupings.json` and the edge scores).
4. **Final alignment.** Re-assess only the modified groups, using their clips' observations. You may write a
   signature for each modified group. Then perform one final alignment.

## Output (`predictions/`)
Write JSON files. A group is `{"key": "clip_A..clip_B", "clips": [...], "start_s", "end_s", "recording_start_s",
"recording_end_s", "step": <step_id or null>, "ambiguous": bool}`. A boundary is
`{"edge", "time_s", "recording_time_s"}`; edge `e` lies between `clip_{e+1}` and `clip_{e+2}` in 1-based clip
names, at the start time of the later clip.

- `compatibility.json`: `{"configs": [{"id", "assessments": [{"group", "step", "compatibility", "support",
  "contradict", "missing", "alternatives", "uncertainty"}]}]}`.
- `alignments.json`: `{"configs": [{"id", "start", "notes", "step_ab_resolutions", "initial": {...},
  "final": {...}}]}`. Each of `initial` and `final` holds `groups` (each with `group`, `step` or null,
  `alternatives`, `ambiguous`, `rationale`), `unmatched_groups` and `unmatched_steps`.
- `refinements.json`: `{"configs": [{"id", "start", "notes", "merge_review": [...], "split_review": [...],
  "applied": [{"kind": "merge|split", "edge", "time_s", "recording_time_s", "groups_before", "evidence"}],
  "added_boundaries", "removed_boundaries", "modified_groups"}]}`. The reviews also list rejected candidates and
  why they were rejected.
- `final_segmentation.json`: `{"configs": [{"id", "start", "notes", "initial": {"n_groups", "groups",
  "boundaries"}, "final": {"n_groups", "groups", "boundaries"}}]}`.
- `manifest.json`: `{"frozen_predictions": {"<file>": "<sha256>"}}`, covering the four files above, computed
  after they are final. Also add a short `method` text that states any assumptions you made.
- `report.md`: method, per-configuration results, unmatched groups and steps, merge and split decisions,
  uncertainties and limitations. Keep it concise.

Stop when the predictions are frozen.
