# Note densification (stage 8b)

- **Purpose:** Expands each note step into an expected visual signature, grounded in quotes from the note.
- **Inputs:** `note_steps/v1/{note.txt, steps_reviewed.json}`
- **Outputs:** `outputs/<case>/note_densification/{v1,v2}/`
- **Usage:** `aa-densify-notes --case case_a`; `aa-densify-notes-v2 --case case_a`
- **Status:** run on real cases; used by v1 alignment only

## Details

Turns each reviewed operative-note step into an expected intervention signature for later comparison with
video-group signatures (`semantic_refinement`). Text only, with Qwen3.5-9B through `qwen_descriptions`' loader
(INT8, greedy decoding, thinking off, `max_new_tokens` 3072).

Reads only `outputs/<case>/note_steps/v1/{note.txt, steps_reviewed.json}` and does not modify them. It
reads no video descriptions, embeddings or annotations, and does no alignment.

```bash
conda activate vlm_qwen35
python -m pip install --no-deps -e ./note_densification
aa-densify-notes --case case_a        # -> outputs/case_a/note_densification/v1/
python -m pytest -q note_densification/tests
```

## Method
- **Sentences.** `note.txt` is whitespace-normalised and split after `.`, `?` and `!` into S1..Sn
  (`note_sentences.json`). Each reviewed `source_text` passage is mapped to its sentence IDs; a passage not
  found in the note stops the run.
- **Documented fields are copied, not generated.** These come straight from `steps_reviewed.json`: step ID,
  name, target, description, actions, instruments, spatial details, endoscope angles, source passages,
  source sentence IDs and reviewer uncertainties.
- **Expected signature** (`prompts/densify_v1.md`), one request per step. The model sees the numbered note,
  the whole reviewed sequence and the step. It fills:
  - surgical objective, expected initial state, progression, modifications and final state;
  - relation to the previous and next step;
  - distinguishing characteristics and visual indicators;
  - uncertainties and alternatives.

  Each item is a claim `{text, basis, sources}`. `basis` is one of:
  - `documented`: the claim must cite note sentences;
  - `general_knowledge`;
  - `inferred_visual`.
- **Pair relationships** (`prompts/relate_v1.md`), one request per neighbouring pair. The model sees both
  steps with their expected signatures. It returns:
  - whether the structures are the same, overlapping or different;
  - the spatial relationship;
  - how the first step's change leads into the next;
  - distinguishing evidence;
  - visual difficulty (low / moderate / high) and its reasons.

## Validation (`validation.json`)

**Errors:**
- invalid JSON or a missing or empty field;
- a claim without text;
- an unknown basis;
- unknown sentence IDs;
- a documented claim citing no sentence;
- invalid enums;
- truncation.

**Warnings:**
- a documented claim citing only sentences outside its step (or the neighbouring steps' sentences);
- a documented claim sharing no content word with its cited sentences;
- more than 3 claims or more than 25 words;
- left/right when the note states no side;
- possible image-relative positions;
- visual indicators marked documented.

The step sequence is checked to be unchanged; it is copied from the reviewed file by construction.

## Outputs (`outputs/<case>/note_densification/v1/`)
- `densified_steps.json`, `step_relationships.json`, `note_sentences.json`
- `requests.jsonl`: every prompt and raw response, keyed by prompt SHA-256; a rerun reuses it. A response that is not JSON or is truncated is re-asked once with a short note appended; both attempts are kept (`first_attempt`).
- `validation.json`, `report.html` (reviewed vs densified, colour-coded by basis), `manifest.json`

## Limitations
- The basis labels are the model's own. Only citations and wording are checked automatically, so general
  knowledge can still be mislabelled or wrong.
- Speech-to-text errors in the note (e.g. "lamina Propecia", "1 app") are passed through as the reviewed
  steps record them.

# V2: reviewed, grounded, layered (`aa-densify-notes-v2`)

V1 produced anatomical hallucinations, cross-step leakage and unsupported "documented" claims. V2 salvages V1 rather
than regenerating it.

```bash
aa-densify-notes-v2 --case case_a     # vlm_qwen35 -> outputs/case_a/note_densification/v2/ (V1 is only read)
```

- **Claim review** (`reviews/<case>_v1_review.txt`): one row per V1 claim, with the verdict keep / corrected /
  relabelled / quarantined / rejected / removed, the reason, the V2 field and the verbatim quote. `new:` rows add
  documented targets and spatial details. The run stops if any V1 claim has no row. The review was done by the
  coding assistant, not checked against an approved anatomical reference.
- **Grounding:** each reviewed `source_text` clause is located verbatim in the whitespace-normalised note. Spans
  must not overlap between steps, so S15 (steps 6/7) and S19 (steps 10/11) are split. Every documented claim
  quotes its own step's passages. Ambiguous terms (`reviews/<case>_term_flags.json`) are flagged and never
  corrected.
- **Layers:**
  - A, documented: has a verbatim quote;
  - B, anatomical/procedural knowledge: quarantined in `expert_verification.json`;
  - C, visual hypothesis: conditional on an A quote.

  `alignment_ready.json` holds A and C only.
- **Fields per step:** target, objective, initial, progression, modification, final, spatial, distinguishing, plus
  uncertainties and visual hypotheses. A field may be empty.
- **Pairs:** target relation (same / overlapping / different, with quotes); documented spatial relations;
  objective, activity and modification change (derived from both steps' A claims and reviewed actions);
  distinguishing evidence (including instrument and angle differences); and shared evidence. There is no
  difficulty rating.
- **Checks on every A/C claim:**
  - the quote is verbatim in the step's own passages;
  - anatomy and tissue words come only from those passages (neighbours' passages too for comparisons);
  - instrument names are verbatim in the note;
  - no left/right and no image positions.

  Content words found only in a neighbour's passage produce a leakage warning.
- **Targeted regeneration:** Qwen (`prompts/visual_v2.md`) is asked only for steps left with no visual
  hypothesis. It sees only that step's passages and A claims, and its output goes through the same checks.
- **Not automated:** anatomical correctness and contradictions. These rely on the manual review.

Outputs:
- `alignment_ready.json`;
- `expert_verification.json` (quarantined and rejected claims);
- `claim_review.json`;
- `validation.json`;
- `report.md` (V1 vs V2, with every removed, rejected, corrected, relabelled and quarantined claim);
- `requests.jsonl`;
- `manifest.json`.
