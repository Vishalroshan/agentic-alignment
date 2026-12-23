# Earlier reasoning (superseded)

- **Purpose:** First text-only approach: evidence intervals cut at V-JEPA candidates and Qwen step-compatibility scores. Its evidence helpers are still imported by semantic refinement.
- **Inputs:** boundary proposals, Qwen descriptions, note steps
- **Outputs:** `outputs/<case>/reasoning/v1/`
- **Usage:** `aa-evidence`, `aa-compat`
- **Status:** superseded

## Details

Evidence retrieval and text-only step compatibility for the alignment pipeline. It reads no annotations.

```bash
conda activate vlm_qwen35          # scoring reuses qwen_descriptions' Qwen3.5-9B runner
python -m pip install --no-deps -e ./experiments/earlier_reasoning
aa-evidence --cases case_a case_b  # CPU -> outputs/<case>/reasoning/v1/evidence.json
aa-compat --cases case_a case_b    # GPU -> outputs/<case>/reasoning/v1/{compat.json, compat_requests.jsonl}
```

**Evidence (`evidence.py`).** Atomic intervals are cut at every retained V-JEPA candidate (`boundary_proposals/v1/boundary_peaks.csv`) plus the video start and end, in recording seconds.
- Frame observations (`qwen_descriptions/v1`, observe_v2) go to the interval containing their timestamp.
- A temporal claim is attributed to an interval only if its cited frames and its comparison context lie inside it:
  - observed changes, explanations and persistent structures need at least two frames;
  - with one cited frame they are **weak**, and the previous frame is taken as comparison context;
  - `change_from_previous` spans the previous and current frame.
- Claims that cross a candidate are kept as **transition evidence** for each crossed candidate.
- Event summaries and uncertainties enter an interval only if the whole event lies inside it.
- Each interval gets initial and final states (first and last usable, tissue-observable frame), coverage, usability counts and flags. No usable frame means missing evidence, never evidence of absence.
- Invalid records whose only errors are missing `tissue_observable` fields are used with `tissue_observable = "unknown"` in this derived view. The original records are untouched. Any other invalid or failed record is listed as unresolved.
- Checks: candidates, observations and anchors share the recording timeline; the boundary run used the V-JEPA timeline; the note steps are `steps_reviewed.json` with status ok.

**Compatibility (`compat.py`, prompt `prompts/compat_v1.md`).**
- Intervals with usable evidence are shuffled (seed 0), given opaque IDs and scored 4 per request against every reviewed step (target, summary, actions, spatial details, expected change), on the rubric 0–4.
- Not shown: V-JEPA, DINO, absolute time, interval order, expected step position.
- Output per interval: one integer score per step, evidence sufficiency and a short justification; IDs, lengths and ranges are validated.
- A missing or invalid interval is re-asked alone once, then gets the neutral vector (all 2) with a flag. Intervals without usable evidence get the neutral vector programmatically.
- Greedy decoding, thinking off, `max_new_tokens` 1024. Every request is cached by prompt hash.

Tests: `python -m pytest -q reasoning/tests`.

## Semantic boundary verification (exploratory, `boundary_v1`)

```bash
aa-boundary-verify --cases case_a case_b   # vlm_qwen35 -> outputs/<case>/reasoning/boundary_v1/{scores.json, requests.jsonl}
```

For each retained V-JEPA candidate, the cached observations from 16 s before to 16 s after are rendered with times relative to the candidate:
- frames in time order, with usability;
- observed temporal claims: changes, persistent structures, instrument actions, and event-level interaction region, progression and camera movement;
- inferred explanations, in a separate section;
- uncertainties.

A claim is included only if its whole span lies inside the window; claims spanning the candidate are marked. Qwen (prompt `prompts/boundary_v1.md`, 3 candidates per request, shuffled with seed 0, opaque IDs) returns an intervention-change score 0–4, evidence sufficiency, supporting observations and an alternative explanation. It isn't asked to name anatomy or steps and doesn't see V-JEPA, DINO, note steps, annotations or absolute times. A candidate with no usable frame in its window gets the neutral score 2. Requests are cached by prompt hash.
