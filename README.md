# Agentic surgical step alignment — version v3-qwen-reasoning (experimental)

Aligns the steps documented in an operative note with segments of the endoscopic surgery video.

**Changes from v2 (all experimental, not validated):**
- Staged reasoning (`procedural_alignment/.../staged_reasoning.py`, `staged_rules.py`): the alignment is broken into
  small Qwen tasks (clip-event verification, claim challenge, boundary screening, pairwise step comparison) whose
  answers a deterministic decoder combines. Run on a pilot window only.
- Tool-calling agent (`tool_agent.py`): Qwen performs the Opus workspace task itself, reading evidence through tools
  and keeping a persistent working document. Smoke-tested only.
- Three one-off experiments (`procedural_alignment/.../experiments/`): effect of global context, prompt formats, and
  whether the whole task fits one request.

Folders follow the pipeline: `microclips` (1), `vjepa_embeddings` and `boundary_proposals` (2), `anchor_frames` (3),
`dino_embeddings` (4), `qwen_descriptions` (5), `numerical_grouping` (6), `semantic_refinement` (7), `note_steps` and
`note_densification` (8), `procedural_alignment` (9), `evaluation` (10); `experiments/` holds superseded approaches.
Each folder has its own README. The complete documentation is the README of the latest commit.

This repository contains code only: no videos, frames, operative notes, annotations, embeddings or model outputs.
