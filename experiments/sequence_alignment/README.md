# Sequence alignment (superseded)

- **Purpose:** Strict ordered DP alignment of note steps to the earlier-reasoning intervals.
- **Inputs:** earlier-reasoning outputs
- **Outputs:** `outputs/<case>/sequence_alignment/v1/`
- **Usage:** `aa-align --cases case_a`
- **Status:** superseded

## Details

Strict ordered alignment of the reviewed operative-note steps to the video by dynamic programming. NumPy only; reads no annotations.

```bash
python -m pip install --no-deps -e ./experiments/sequence_alignment
aa-align --cases case_a case_b   # -> outputs/<case>/sequence_alignment/v1/{predictions.json, boundary_evidence.json}
```

**Constraints.** Every reviewed step appears exactly once in note order; steps tile the video; each step gets at least one atomic interval, so every boundary is a retained V-JEPA candidate. If there are more steps than intervals the experiment is marked infeasible. Steps never get removed; a step whose assigned intervals all score below 3, or that no interval in the surgery scores 3 or more, is flagged.

**Objective.** `J = w_sem · Σ d_i U[i, step(i)] / T + Σ_term w_term · mean over the K−1 selected boundaries`. All terms are within-surgery percentile ranks in [0, 1]:
- `U`: Qwen compatibility (0–4);
- V-JEPA: raw RBF-MMD;
- DINO: global DINOv2 distance between the nearest valid anchors either side (`dino_embeddings/v1` `full`), 0.5 where missing.

Boundary evidence also records the anchor pair, their separation, anatomy (v1) and local (v2) distances, and flags `long_gap` (an anchor more than 8 s away) and `missing_similarity`.

**Experiments** (weights fixed before any ground-truth evaluation):

| | Boundaries from | Weights |
|---|---|---|
| E0 | uniform positions T·k/K (not candidates) | – |
| E0c | candidates nearest to the uniform positions | uniform 1 |
| E1 | V-JEPA | V-JEPA 1 |
| E2 | V-JEPA + DINO | 0.5 / 0.5 |
| E3 | semantic | sem 1 |
| E4 | semantic + V-JEPA | 0.5 / 0.5 |
| E5 | semantic + V-JEPA + DINO | 0.5 / 0.25 / 0.25 |

Semantic experiments are skipped (recorded) until `reasoning/v1/compat.json` exists. Tests (synthetic known segmentation, brute force): `python -m pytest -q sequence_alignment/tests`.

## Boundary verification selection (exploratory)

```bash
aa-boundary-select --cases case_a case_b   # -> outputs/<case>/sequence_alignment/boundary_verify_v1/predictions.json
```

Six fixed methods rank the candidates: V-JEPA, DINO, semantic, V-JEPA+DINO (½, ½), V-JEPA+semantic (½, ½), and all three (⅓ each).
- **Normalisation:** V-JEPA and DINO are within-surgery percentile ranks. Semantic is change/4, with 0.5 when the evidence is "none", so insufficient evidence stays neutral.
- **Ties** are broken by a fixed random permutation (seed 0), never by time.
- **Selection** keeps the top K−1 candidates, with K−1 the alignment_v1 count (10). This equals strict ordered alignment with boundary terms only.
- **Correlations:** Spearman correlations between the semantic, V-JEPA and DINO scores are recorded.
