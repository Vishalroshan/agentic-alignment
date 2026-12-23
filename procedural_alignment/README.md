# Procedural alignment (stage 9)

- **Purpose:** Assigns refined video groups to note steps (Qwen compatibility + ordered dynamic programming), with one note-guided merge/split round; V3 staged reasoning and tool agent; Opus workspace exporters.
- **Inputs:** semantic refinement outputs, Qwen descriptions, note steps
- **Outputs:** `compatibility.json`, `alignments.json`, `refinements.json`, `final_segmentation.json`
- **Usage:** `aa-procedural-alignment --case case_a`
- **Status:** v1/v2 run on real cases; V3 experimental (pilot / smoke test)

## Details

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

## V3 (pilot): staged micro-tasks with a deterministic decoder

Architecture A of `claude_procedural_alignment_case_a_v2/predictions/qwen_orchestration_plan.md`. Same inputs as
v1/v2 (`semantic_refinement.evidence.load`, semantic_refinement v1 groups, `note_steps/<run>/steps_reviewed.json`);
nothing is duplicated. Writes only to `outputs/<case>/procedural_alignment/<run>/`; v1/v2 outputs are never touched.

```bash
conda activate vlm_qwen35
python -m procedural_alignment.staged_reasoning --case case_a --groups 13-19 --run v3_pilot   # a window of dp:vjepa+dino groups
python -m procedural_alignment.experiments.prompt_format_test --case case_a                       # prompt experiment on the frozen pilot
python -m pytest -q procedural_alignment/tests                                   # incl. a fake-model wiring test
```

| stage | model | note text | what it does |
|---|---|---|---|
| S2 clip events (`prompts/staged_clip_events.md`) | yes, 1 per clip | no | typed events with label + verbatim quote; grade taken from the cited line |
| S3 claim challenge (`staged_claim_challenge.md`) | clips with modification events | no | upheld / downgraded / rejected; events citing only (weak) lines are `weak_only` without a call |
| S4 edge screen (`staged_edge_screen.md`) | yes, every clip edge | no | continuity verdict + reason; does not say whether the edge is a group boundary |
| S4b edge challenge (`staged_edge_challenge.md`) | every proposed merge/split | no | argues the opposite; the change is applied only if the verdict stands |
| S5 refinement (`staged_rules.propose_edge`, `V3.refine`) | no | no | merge rules MG1-3 at junctions, split rules SP1-4 at every eligible internal edge, one round; SP4 keeps a split around a segment without its own intervention event only for a verified change of target or activity with >= 2 clips per side |
| S6 pairwise (`staged_pairwise_comparison.md`) | shortlisted pairs x 2 orders | masked profiles only | which of two anonymised steps the segment supports better |
| S7 decode (`staged_rules.decode`) | no | order prior only here | visual-only (lambda 0), soft order (lambda 0.5), order-only baseline; fixed decode when >= K segments |
| S8 audit (`staged_rules.audit_checks`) | no | observability only | deterministic flags (untested label, order override/tiebreak, weak margin, flips/cycles, backward step, revisit, unobservable step); only an untested label is re-checked, reusing judged pairs; unmatched steps never trigger a split. `staged_audit.md` is the retired LLM audit used by `v3_pilot` |

**Pairwise shortlisting.** Each segment gets a prior step: the equal-duration step bin holding its midpoint (full-video
time). Candidates come from prior +/- 2, ranked by `m(s, j)` (grade-weighted share of the segment's verified
modification events whose type step j's profile expects), then by distance from the prior. The top 3 are kept; a
step tied with the last kept one at `m > 0` is added (same-activity siblings, cap 4); the prior step is always
included.

**Ties, inconsistent preferences, untested pairs.** Every pair is judged in both presentation orders. Points: win 1,
loss 0, tie 0.5/0.5, neither 0/0. The two orders are averaged, so a flipped preference becomes 0.5/0.5. Flips are
counted, with the position they favoured. A winner without a verified supporting citation becomes a tie (V7).
Invalid replies are excluded. Steps outside the shortlist are not imputed: they count as having lost every
comparison (`V = 0.5 m - 0.5`), so an untested step never beats a tested one by default; a decoded untested step
is flagged. Emission `V = 0.5 m + (w - 0.5)`; unmatched scores 0.3 for an instrument-free segment continuing
neither neighbour, -0.6 otherwise.

**Measured on the RTX 5060 Ti** (production runner, INT8 bitsandbytes, greedy, thinking off): weights 11.09 GB;
peak 11.3 GB at 0.5k input tokens, 12.3 GB at 6.4k, 12.9 GB at 9.5k, 14.0 GB at 15.8k (cap 14.5 GB). Prefill 6-10 s
up to 16k tokens; generation ~3 tokens/s (~0.33 s per output token). V3 prompts are 1-3k tokens. Runtime is driven by
output length, hence 12-word quotes and `max_new_tokens` 700.

**Prompt experiment** (`prompt_format_test.py`, run `prompt_format_test`): absolute compatibility (`prompt_test_absolute_compatibility.md`, from
`compat_v1`), pairwise (`staged_pairwise_comparison.md`) and contrastive (`prompt_test_contrastive_compatibility.md`) prompting on 11 pilot comparisons in
both orders with identical evidence; a note-order weight sweep of the decoder and replays of revised SP4 and the
deterministic audit over the pilot's cached state (no model calls). Outputs are hashed in its manifest before any
evaluation.

**Global-context experiment** (`context_length_test.py`, run `context_length_test`, prompt `context_test_group_assignment.md`): each pilot group
(G13-G19 of the fixed 23) is assigned to a step or "unmatched" twice with one template: local (its own evidence + the
13 steps) and global (+ an overview of all 23 groups, the tissue/openings fields of the frames on either side of every
boundary, cut after 12 words, and the measured change there; all copied from existing evidence). Complete prompts are
token-counted and capped at 15,000 tokens (largest verified: 15,825). Predictions are hashed before the comparison with
the V3 pilot and the order-only baseline is computed; a frozen run directory is never overwritten.

**Agent workspace** (`tool_agent.py`): Qwen performs the original Opus V2 task (`TASK_PROMPT.md` verbatim) through 9
tools over a read-only copy of the unchanged evidence workspace (list/read files, evidence by group/clip/junction id
in pages split between clips, a persistent working document, assessments, alignments, revisions, notes, save).
Code validates ids, citation labels and the fixed-configuration rule and fills metadata; Qwen makes every decision.
Whole old turns are evicted to keep the active prompt <= 13,000 tokens; the working document is never evicted;
partial predictions are written at any stop. `holistic` feasibility (one request): `single_request_feasibility.py`.

**Modifications from the plan** are listed in `MODIFICATIONS` (`staged_reasoning.py`) and in each run's `manifest.json`.

**Not read:** ground truth, evaluation outputs, Opus/Claude predictions, images, video.
