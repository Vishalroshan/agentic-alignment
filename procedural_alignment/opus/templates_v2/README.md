# Evidence for @@alias@@

This workspace holds the same text evidence that a smaller model received for this alignment task, rendered by
the same code with the same length limits. There are no images, video, feature files or raw observation records.

| file | content |
|---|---|
| `evidence/steps.txt` | The @@n_steps@@ documented steps, extracted from the operative note and manually reviewed: name, target, description, actions, instruments as written, expected change, spatial details. |
| `evidence/groups.txt` | The @@n_groups@@ starting groups in time order (G01, G02, ...). Each has a **signature** (a model-written summary of the group's evidence; a hypothesis, not observation), the **clip evidence** and the **change between consecutive clips** inside the group. |
| `evidence/junctions.txt` | The @@n_junctions@@ junctions between neighbouring groups: change percentiles at the junction and the clip evidence within about 10 s on each side. |
| `evidence/groups.json` | Group id, key, clip ids and times (for the output format). |
| `evidence/clips.json` | The @@n_clips@@ micro-clips: id, processed-video start/end seconds and recording start/end seconds. |

## Clip evidence
- A clip block starts with `Clip cK (t+a to t+b s, d s)`, where times are relative to the group start (in
  `groups.txt`) or to the junction (in `junctions.txt`).
- Each frame line is labelled `cK.Fn` (junctions: `aK.Fn` for the earlier group, `bK.Fn` for the later). Fields:
  tissue, openings, instrument, blood, visibility, tissue observable, change from previous. These were written
  by a vision-language model looking at the frames; they never name anatomy or instruments.
- Lines after the frames are clip-level claims (observed changes, persistent structures, action, clip summary,
  uncertainty). `INFERRED explanation` lines are hypotheses. `(weak)` marks weakly supported claims.
- Large groups are rendered more compactly (the level is in each group header): level 1 truncates fields to
  140 characters and drops inferred explanations and visibility; level 2 also keeps only each clip's first and
  last frame.

## Change percentiles
- **motion-feature change**: how much the video-motion features change across the clip edge.
- **anatomy-appearance change**: how much the appearance of the tissue (instruments masked) changes.
- Both are percentiles among all clip edges of this video (100% = largest change). "few samples",
  "unavailable" and "compares frames several clips apart" mark less reliable values.

## Time axis
Clip ids are `clip_001` ... in time order. `start_s`/`end_s` are processed-video seconds; `recording_*` are
seconds in the original recording.
