# Procedural alignment

Refined video groups → operative-note alignment → note-guided group refinement. Text only: Qwen3.5-9B reads
cached group signatures and clip observations and the documented steps. No images, video, embeddings,
annotations or evaluation outputs are read, and no upstream model is rerun.

```bash
conda activate vlm_qwen35                       # reuses semantic_refinement and qwen_descriptions' Qwen3.5-9B runner
python -m pip install --no-deps -e ./procedural_alignment
aa-procedural-alignment --case case_a           # -> outputs/case_a/procedural_alignment/v1/
python -m pytest -q procedural_alignment/tests
```

## Inputs (read-only)
- `semantic_refinement/v1`: `refined_groupings.json` (starts `cpd:vjepa` → 9 groups, `dp:vjepa+dino` → 23 groups),
  `signatures.json`, and `requests.jsonl`, which is read as a cache so unchanged signatures are never regenerated.
- Clip observations, the micro-clip index and V-JEPA/DINO edge percentiles, through `semantic_refinement.evidence.load`.
- Note variants:
  - **original**: `note_steps/v1/steps_reviewed.json`.
  - **v2**: `note_densification/v2/alignment_ready.json`, which holds the verbatim passages, layer-A fields, term
    flags kept unresolved, layer-C visual hypotheses marked `EXPECTED (hypothesis, not observed)`, and layer-A pair
    claims against neighbouring steps. In pair `[a, b]`, "Step A"/"Step B" become "step a"/"step b". A resolved
    claim is used only if its quotes occur in those two steps' passages. `expert_verification.json` (layer B) is
    never read.

## Method (identical for all four configurations)
1. **Compatibility** (`prompts/compat_v1.md`): one request per group and note variant. All steps go in one
   prompt, and a group shared by both starts is assessed once.
   - Output: up to 4 steps, each with compatibility, observed support, contradiction, missing evidence,
     alternatives and uncertainty. Omitted steps count as unclear.
   - `align.check_compat` downgrades to `unclear` any "compatible/partial" without observed support, and any
     "incompatible" without an observed contradiction. Missing evidence therefore never counts against a step.
   - Scores: compatible 2, partial 1, unclear 0, incompatible −2.
   - The group's position in the video is not shown to the model; note order enters only through the alignment
     prior.
2. **Initial alignment** (`align.align`): Viterbi over the labels {step, unmatched}, with "last matched step" as the
   state.
   - Unmatched scores 0.5.
   - Repeating a step is free; skipping forward costs 0.25 per skipped step; going back (a revisit) costs 1.0.
   - Per group, any alternative label whose best total is within 1.0 of the optimum is reported, and the group is
     marked ambiguous.
   - Boundaries are unchanged.
3. **Note-guided refinement** (one round).
   - **Merge review** (`prompts/merge_v1.md`).
     - Nominated pairs: neighbours with the same assigned step, or an unmatched group next to one whose step it
       rates at least partial.
     - The model sees both signatures, the raw observations within 10 s of the junction, the numerical
       percentiles, and the step as context only.
     - The merge is accepted only for `continuation` with moderate or strong evidence, a semantic basis, and cited
       junction frames on both sides.
   - **Split review** (`prompts/split_v1.md`).
     - Nominated groups: multi-clip groups rating at least 2 steps as at least partial.
     - The model sees the group's raw per-clip observations and the V-JEPA/DINO percentiles at every internal clip
       edge. Any clip edge is allowed, including ones removed earlier.
     - The split is accepted only for `split` at a valid clip, with moderate or strong evidence, a semantic basis,
       and cited frames before and after the edge.
   - A group split in the round takes no part in merges.
4. Modified groups get fresh `signature_v1` signatures (semantic_refinement's prompt) and compatibility
   assessments, then the final alignment runs once.

Every request is cached by prompt hash in `requests.jsonl`, so a rerun generates nothing. All parameters were
fixed before any evaluation of this stage (see the limitations).

## Outputs (`outputs/<case>/procedural_alignment/v1/`)

| file | content |
|---|---|
| `compatibility.json` | per note variant and group: assessments (support / contradict / missing / alternatives / uncertainty), validation errors, request key |
| `alignments.json` | per configuration: initial and final alignment (step or unmatched per group, alternatives with score deficit, ambiguity), unmatched groups and steps, parameters |
| `refinements.json` | per configuration: every merge and split review (model response, acceptance and reason, cited frames resolved to frame IDs and observation lines, numerics), applied and blocked revisions, added and removed boundaries |
| `final_segmentation.json` | per configuration: initial and final groups (times, assigned step) and boundaries in processed and recording seconds |
| `signatures.json` | signatures of modified groups only |
| `report.html`, `figures/timelines.png` | timelines, the compatibility table per group, merge/split reviews, the steps as presented |
| `manifest.json` | input and prompt SHA-256, parameters, Step A/B resolutions, token stats, frozen hashes of the four prediction files |

Evaluation, run separately after freezing: `aa-evaluate-procedural-alignment case_a` (see `evaluation/README.md`).

## Limitations
- The clip observations name neither anatomy nor instrument types, and almost every observed action is "contact".
  Compatibility therefore rests mostly on activity, tissue change and openings, and the order prior carries much
  of the alignment.
- Greedy decoding gives one reading per prompt. Scores come from categories, not calibrated probabilities.
- Only one refinement round is run, and boundaries can only move to clip edges.
- Developed on case_a only.
