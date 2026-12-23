# Agentic surgical step alignment — version v1-qwen-baseline

Aligns the steps documented in an operative note with segments of the endoscopic surgery video.

**This version** is the first complete pipeline: micro-clip features (V-JEPA, DINOv2), anchor frames, Qwen3.5-9B frame
and clip descriptions, numerical grouping, semantic refinement by Qwen, operative-note step extraction and
densification, Qwen procedural alignment (compatibility scoring + order-aware dynamic programming, four
configurations), the exporter of an evidence workspace for Claude Opus, and earlier approaches (interval reasoning,
sequence alignment, blind segmentation).

Folders follow the pipeline: `microclips` (1), `vjepa_embeddings` and `boundary_proposals` (2), `anchor_frames` (3),
`dino_embeddings` (4), `qwen_descriptions` (5), `numerical_grouping` (6), `semantic_refinement` (7), `note_steps` and
`note_densification` (8), `procedural_alignment` (9), `evaluation` (10); `experiments/` holds superseded approaches.
Each folder has its own README. The complete documentation is the README of the latest commit.

This repository contains code only: no videos, frames, operative notes, annotations, embeddings or model outputs.
