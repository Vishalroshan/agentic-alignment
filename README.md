# Agentic surgical step alignment — version v2-matched-evidence

Aligns the steps documented in an operative note with segments of the endoscopic surgery video.

**Changes from v1:**
- Note-step extraction (`note_steps`, prompt `extract_v2`) keeps local anaesthetic infiltration and nasal packing
  as steps; v1 had excluded them although they are documented and visible.
- Fair model comparison: the Claude Opus workspace (`procedural_alignment/opus/export_workspace_v2.py`) now contains
  exactly the evidence texts Qwen's alignment prompts were built from (checked by rebuilding every Qwen prompt and
  comparing hashes). In v1, Opus had received more evidence than Qwen.
- A fixed alignment mode: exactly one contiguous video segment per documented step, in note order, next to the flexible
  alignment (steps may be unmatched, repeated or uncertain).
- Review videos (`scripts/render_alignment_review.py`), including a version showing only the final one-segment-per-step
  result.

Folders follow the pipeline: `microclips` (1), `vjepa_embeddings` and `boundary_proposals` (2), `anchor_frames` (3),
`dino_embeddings` (4), `qwen_descriptions` (5), `numerical_grouping` (6), `semantic_refinement` (7), `note_steps` and
`note_densification` (8), `procedural_alignment` (9), `evaluation` (10); `experiments/` holds superseded approaches.
Each folder has its own README. The complete documentation is the README of the latest commit.

This repository contains code only: no videos, frames, operative notes, annotations, embeddings or model outputs.
