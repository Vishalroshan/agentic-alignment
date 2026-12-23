# Task: sequential operative-note alignment of @@alias@@

You are aligning one endoscopic sinus surgery video, available only as text evidence, with its documented
operative-note steps. You will then decide whether the note supports revising the video's segmentation. Read
`README.md` first: it describes every evidence file and its limitations.

## Rules
- **Workspace only.** Use only the files in `evidence/`. Do not open anything outside this workspace (parent
  directories, other repositories, hidden configuration, earlier conversations or memory). Do not use internet
  search, connectors or other retrieval. These rules also apply to any subagent you launch.
- **No answers exist here; do not look for any.** There are no annotations, evaluation results or earlier
  predictions in this workspace. Do not evaluate your output.
- **No outside anatomical knowledge.** Do not decide what a named structure looks like, where it lies, or which
  instrument a description shows. Use only what the observations and the note steps state. The observations
  never name anatomy or instruments; record such links as missing evidence, not as support.
- **Missing evidence is not contradictory evidence.** Something is contradictory only when an observed fact
  conflicts with a documented fact.
- **Inferred text is not observation.** Lines marked INFERRED are hypotheses. They never count as support on their
  own.
- **Numbers support; they do not decide.** The change percentiles can back a judgement but cannot establish a
  boundary alone.
- **Image positions are not anatomy.** Positions are image-relative and the endoscope moves. An instrument
  appearing, disappearing or being exchanged, camera movement, bleeding and occlusion are not, by themselves, a
  change of intervention.
- **Do not run or install models.** Small read-only scripts that parse the evidence files are fine.

## Configurations
Two configurations, both from the @@n_groups@@ starting groups in `groups.json` (`groups.txt`) and the @@n_steps@@
documented steps in `steps.txt`:

| id | constraint |
|---|---|
| `dp:vjepa+dino+original_v2` | flexible: steps 1–4 below |
| `dp:vjepa+dino+original_v2+fixed` | the final segmentation has exactly @@n_steps@@ segments, one contiguous run of clips per documented step, in note order; no unmatched groups or steps |

For the flexible configuration:

1. **Group-to-step compatibility.** Compare every group with every plausible step. Use the group's signature and
   clip evidence (`groups.txt`). Consider:
   - anatomical structures;
   - activity type and progression;
   - instrument evidence;
   - observed versus expected anatomical modification;
   - spatial relationships where supported;
   - procedural context.

   For each proposed correspondence, record: compatibility (`compatible` | `partial` | `unclear` |
   `incompatible`), supporting evidence, contradictory evidence, missing evidence, alternative steps and
   uncertainty. Cite evidence by group and frame label as printed (for example `G05:c3.F2`, or `G05|G06:b1.F1`
   for junction evidence).
2. **Initial alignment.** Find a coherent correspondence between the chronological groups and the documented step
   order.
   - Treat note order as a soft prior, not a hard constraint.
   - Allow several consecutive groups per step, unmatched groups, unmatched steps, revisited steps and ambiguous
     assignments.
   - Do not force one-to-one matching or a fixed number of segments.
   - Do not change any boundaries.
3. **Note-guided refinement.** Do one round of revisions. Every revision must cite the evidence behind it: frame
   labels plus the observed change or continuation.
   - **Merge** neighbouring groups only when their observed activity and anatomical progression show the same
     intervention continuing (`junctions.txt`). Sharing a step label is not enough.
   - **Split** a group only when the observations show distinct documented interventions inside it, at a clip
     edge. Do not split just to give another step a place.
4. **Final alignment.** Re-assess only the modified groups, using their clips' evidence. Then perform one final
   alignment.

For the fixed configuration, reuse the groups and compatibility assessments of the flexible configuration; do not
make new merges or splits. `initial` assigns one contiguous run of the flexible configuration's initial groups to
each step; `final` does the same with its final groups. Do not merge steps or leave any out, even where the evidence
is weak; mark such segments `ambiguous` and say why. In `refinements.json`, list only the flexible configuration.

## Output (`predictions/`)
Write JSON files. A group is `{"key": "clip_A..clip_B", "clips": [...], "start_s", "end_s", "recording_start_s",
"recording_end_s", "step": <step_id or null>, "ambiguous": bool}` (times from `clips.json`). A boundary is
`{"edge", "time_s", "recording_time_s"}`; edge `e` lies between `clip_{e+1}` and `clip_{e+2}` in 1-based clip
names, at the start time of the later clip.

- `compatibility.json`: `{"configs": [{"id", "assessments": [{"group", "step", "compatibility", "support",
  "contradict", "missing", "alternatives", "uncertainty"}]}]}`.
- `alignments.json`: `{"configs": [{"id", "start", "notes", "initial": {...}, "final": {...}}]}`. Each of
  `initial` and `final` holds `groups` (each with `group`, `step` or null, `alternatives`, `ambiguous`,
  `rationale`), `unmatched_groups` and `unmatched_steps`.
- `refinements.json`: `{"configs": [{"id", "start", "notes", "merge_review": [...], "split_review": [...],
  "applied": [{"kind": "merge|split", "edge", "time_s", "recording_time_s", "groups_before", "evidence"}],
  "added_boundaries", "removed_boundaries", "modified_groups"}]}`. The reviews also list rejected candidates and
  why they were rejected.
- `final_segmentation.json`: `{"configs": [{"id", "start", "notes", "initial": {"n_groups", "groups",
  "boundaries"}, "final": {"n_groups", "groups", "boundaries"}}]}`.
- `manifest.json`: `{"frozen_predictions": {"<file>": "<sha256>"}}`, covering the four files above, computed
  after they are final. Also add a short `method` text that states any assumptions you made.
- `report.md`: method, results, unmatched groups and steps, merge and split decisions, uncertainties and
  limitations. Keep it concise.

Each file holds both configurations. Use `"start": "dp:vjepa+dino"` and `"notes": "original_v2"`. Stop when the
predictions are frozen.
