# Semantic refinement (stage 7)

- **Purpose:** Qwen reads the descriptions of each group and of each junction and merges or splits groups under fixed rules.
- **Inputs:** numerical grouping outputs and Qwen descriptions
- **Outputs:** `refined_groupings.json`, `signatures.json`, `comparisons.json`
- **Usage:** `aa-semantic-refinement --case case_a`
- **Status:** run on real cases (GPU, text only)

## Details

Description aggregation, consistency checking and refinement of the numerical micro-clip groupings
(`numerical_grouping`). Text only: Qwen3.5-9B reads cached clip observations. No images, video, operative
notes or annotations are used, and no upstream model is rerun.

```bash
conda activate vlm_qwen35                       # reuses qwen_descriptions' Qwen3.5-9B runner
python -m pip install --no-deps -e ./semantic_refinement
aa-semantic-refinement --case case_a              # -> outputs/case_a/semantic_refinement/v1/
python -m pytest -q semantic_refinement/tests
```

## Inputs (read-only)
- `outputs/<case>/numerical_grouping/v1/`: `microclip_index.json`, `groupings.json` (starting hypotheses
  `cpd:vjepa` and `dp:vjepa+dino` by default), `vjepa_edge_scores.csv`, `dino_edge_scores.csv`.
- `outputs/<case>/qwen_descriptions/v1/observations.jsonl`: per-clip frame observations (anchor,
  supplementary and fallback frames) and temporal observations, read through
  `alignment_reasoning.evidence.derive_records` / `claims_of`.

## Stages (`run.py`)
1. **Signature + internal consistency** (`prompts/signature_v1.md`), one request per group.
   - The group's clips are rendered in time order: frame lines, then per-clip observed changes, persistent
     structures, actions, a clip summary, INFERRED explanations and uncertainties. Times are relative to the
     group start, frames are labelled `c<k>.F<j>`.
   - Groups longer than 36k characters are rendered more compactly: level 1 truncates fields and drops
     inferred explanations; level 2 also keeps only the first and last frame per clip. Over 64k characters
     the group is not sent.
   - The output signature has: initial state, visible structures, dominant activity, image-relative
     activity location, chronological progression, persistent structures, anatomical changes, final
     state, uncertainties and supporting frame labels. Supporting labels are resolved to frame/anchor IDs
     and observation lines.
   - Consistency output: focus, location and evolution checks; what explains apparent changes; a
     `retain|split|uncertain` decision, with split positions at clip edges.
2. **Neighbour comparison** (`prompts/compare_v1.md`), one request per adjacent pair.
   - Inputs: both signatures, the raw observations of clips within 10 s of the junction, and the
     junction's numerical change percentiles (V-JEPA k2 MMD; DINO −residual similarity, anatomy then full).
   - Output: `continuation|distinct|insufficient`, basis, evidence level, reason and alternative.
3. **Rules** (`refine.py`).
   - A **merge** needs `continuation` with moderate or strong evidence and at least one semantic basis
     (target, activity type, activity region, anatomical state).
   - A **split** needs decision `split` at a valid clip position, moderate or strong evidence, and a
     semantic basis.
   - Instrument exchange, viewpoint, wording or numbers alone never act.
   - A group split in a round takes no part in that round's merges. An edge revised once is locked
     against reversal.
   - At most 3 rounds of changes, then a final assessment round. Changed groups get fresh signatures.
     The group count is not constrained.

Every request is cached by prompt hash in `requests.jsonl`, so a rerun generates nothing new.

## Outputs (`outputs/<case>/semantic_refinement/v1/`)

| file | content |
|---|---|
| `signatures.json` | every group assessed (signature, consistency, request key, compaction level, resolved support) |
| `comparisons.json` | every adjacent pair judged, with junction labels and numerics |
| `refined_groupings.json` | per start: original and refined groups and boundaries; added/removed edges; per-round split and merge review; every applied revision with the model's judgement, numerics and numerical consensus; blocked proposals |
| `report.html`, `figures/timelines.png` | original vs refined timelines, the revision table, final comparisons and signatures |
| `manifest.json` | input and prompt SHA-256, parameters, model settings, stats, frozen hash of `refined_groupings.json` |

Evaluation, run separately after freezing: `aa-evaluate-semantic-refinement case_a` (see `evaluation/README.md`).

## Limitations
- The observations were written per clip in independent requests. Vocabulary drift between clips is
  only mitigated by instruction.
- Locations are image-relative and unregistered.
- Greedy decoding gives one reading per prompt; no self-consistency sampling.
- Boundaries can only move to clip edges.
- Developed on case_a only.
