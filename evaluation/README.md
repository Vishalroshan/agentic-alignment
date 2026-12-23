# Evaluation (stage 10)

- **Purpose:** Scores frozen predictions against the step annotations. The only code that reads annotations.
- **Inputs:** frozen stage outputs, `data/<case>/ground_truth/steps.json`, `configs/*.json`
- **Outputs:** `outputs/<case>/evaluation/<stage>_<run>/`
- **Usage:** `aa-evaluate-procedural-alignment case_a` (one command per stage, below)
- **Status:** run on real cases (CPU)

## Details

Independent CPU project and the only stage that reads ground truth. Install with `python -m pip install --no-deps -e ./common -e ./evaluation` (needs NumPy, SciPy, matplotlib). It reads proposal artifacts (`boundary_peaks.csv`, `boundary_scores.csv`, `inference_manifest.json`), optionally a V-JEPA cache for embedding counts, and `ground_truth/steps.json` (+ `clip_steps.csv`). It never feeds anything back into candidate generation.

`aa-evaluate` maps proposals to recording time (`t + source_offset_frames / 30`) and runs automatic timeline checks: steps ordered and inside the recording, last step ending at the recording end, `clip_steps.csv` spans contiguous and, with `--timeline-check`, starting at the image-verified clip offset with lengths equal to the decoded clips. Metrics are reported only when `configs/ground_truth_alignment.json` marks the case `verified` and those checks pass; otherwise `evaluation.json` records why they were withheld and no evaluation plot is drawn.

Metrics (internal step boundaries; optimal one-to-one matching): candidate recall of all retained NMS candidates at 1/3/5/10 s, distance from each GT boundary to its nearest candidate (signed, with the candidate's rank), recall vs top-K (`recall_at_k.csv`, `recall_at_k.png`) and the smallest K reaching full recall. `--previous DIR` compares with an earlier boundary run: score field and NMS ranking, plus the earlier anatomy-level top-K F1 recomputed under the same definition. Outputs: `evaluation.json`, `gt_boundaries.csv`, `evaluation_plot.png`.

`aa-evaluate-anchors` reads `dino_embeddings/v1/consecutive_similarity.csv` and assigns each anchor to the step containing `recording_frame / 30`. Each consecutive pair falls into one of three groups:
- `within_event`: same event clip and same step;
- `across_event`: different event clips, same step;
- `boundary`: the anchors lie in different steps.

It reports, for each feature, pair counts and missing pairs, median and IQR of distance and time gap, and the ROC-AUC of distance for boundary vs within-step pairs. As time-gap checks, it also reports the same AUC computed from the time gap alone, the Spearman correlation between distance and time gap inside steps, and the AUC within label-free time-gap tertiles. It chooses no thresholds. Cases that are not `verified` get no metrics. Outputs: `outputs/<case>/evaluation/dino_embeddings_v1/evaluation.json` and `outputs/dino_embeddings_evaluation_v1.json` (per case, plus pooled verified cases).

`aa-evaluate-anchors-local` joins the v1 (full, anatomy) and v2 (local) consecutive distances for verified cases and evaluates three pair subsets:
- all pairs;
- pairs with both full and anatomy;
- the common subset where all three are valid.

For each subset it reports the summary above plus leave-one-surgery-out logistic regressions. The models use the time gap, a distance, or both, standardised on the training surgeries, with a fixed L2 penalty of 1 that is not tuned. Each held-out surgery gets its own AUC, and the out-of-fold scores are also pooled. The common subset additionally reports AUCs restricted to pairs whose two anchors both have `history` activity. Outputs: `outputs/<case>/dino_embeddings/v2/evaluation_summary.json` and `outputs/dino_embeddings_evaluation_v2.json`.

`aa-evaluate-summary` writes the consolidated markdown table across cases. Tests: `python -m pytest -q evaluation/tests`.

## Step alignment (`aa-evaluate-alignment`)

```bash
aa-evaluate-alignment case_a case_b   # -> outputs/<case>/evaluation/alignment_v1/{evaluation.json, report.html},
                                      #    outputs/alignment_evaluation_v1.{json,md}
```

Run only after `aa-align` has saved `sequence_alignment/v1/predictions.json`; this is the only alignment stage that reads annotations. Metrics are withheld unless the case is `verified` and the timeline checks pass.
- **Boundaries:** precision, recall and F1 at ±1, 3, 5 and 10 s with one-to-one matching, the mean matched error, and the median distance from each GT boundary to the nearest prediction.
- **Candidate oracle:** recall of all retained candidates, and the maximum recall reachable with K−1 boundaries.
- **Steps:** IoU per class and frame accuracy through a partial, name-based mapping, fixed in the code before evaluation. Only middle turbinate, uncinate, maxillary, bulla, basal lamella and superior turbinate are mapped. Other note steps and labels are `unmapped` and cannot score.
- **Report** (one per case, shared time axis):
  - GT timeline, V-JEPA scores, DINO distances, compatibility heatmap and E0–E5 timelines;
  - boundary table and oracle;
  - E5 segments with their GT overlaps;
  - missed boundaries;
  - observations supporting each E5 boundary;
  - label mapping, sequence mismatch and flags.
- **Pooled table:** TP, precision, recall and F1 summed over both cases.

## Boundary verification (`aa-evaluate-boundary-verify`, exploratory)

Run after `aa-boundary-select`. It reports:
- **Ranking:** recall@10/20 (one-to-one), ROC-AUC and average precision for "within ±3/5 s of an annotated boundary".
- **Selection:** P/R/F1 at ±1/3/5/10 s and the GT→nearest median, next to alignment_v1 E0/E0c.
- **Oracle:** one-to-one oracle coverage and nearest-candidate coverage.
- **Semantic scores:** their distribution, mean score by distance to the nearest boundary, and Spearman correlations.
- **Examples:** representative correct, false-alarm, missed and correct-rejection candidates.

Outputs go to `outputs/<case>/evaluation/boundary_verify_v1/`, plus `outputs/boundary_verify_evaluation_v1.{json,md}`.

## Micro-clip grouping (`aa-evaluate-numerical-grouping`)

Run after `aa-numerical-grouping`. It refuses to score a `groupings.json` whose SHA-256 differs from the hash frozen in that run's `manifest.json`, records the hash it scored, and writes nothing back. It is gated like `aa-evaluate` (`verified` status and timeline checks). It reports:
- **Per hypothesis:** P/R/F1 at 1/3/5/10 s (one-to-one), recall including the hypothesis's alternatives, the best F1 any choice of the same number of clip edges could reach, and the median distance from each GT boundary to the nearest prediction.
- **Oracle:** recall of all clip edges at each tolerance, and the nearest edge per GT boundary.
- **Consensus classes:** how many consensus, ambiguous, minority and unsupported edges lie within 1 / 3 s of a GT boundary.

Outputs: `outputs/<case>/evaluation/numerical_grouping_v1/{evaluation.json, evaluation.md}`.

## Semantic grouping (`aa-evaluate-semantic-refinement`)

Run after `aa-semantic-refinement`. It refuses a `refined_groupings.json` whose SHA-256 differs from the frozen manifest hash, and is gated like `aa-evaluate`. For each starting hypothesis it reports:
- P/R/F1 at 1/3/5/10 s for the original numerical boundaries and the refined ones;
- the ΔF1 of each revision (merge or split) applied alone to the original boundaries, with its distance to the nearest GT boundary.

Outputs: `outputs/<case>/evaluation/semantic_refinement_v1/{evaluation.json, evaluation.md}`.

## Procedural alignment (`aa-evaluate-procedural-alignment`)

Run after `aa-procedural-alignment`. It refuses any frozen prediction file whose SHA-256 differs from the manifest, and is gated like `aa-evaluate`. It reports:
- P/R/F1 at 1/3/5/10 s for the numerical and semantic groupings of both starts, and per configuration the final boundaries, merges only and splits only (the initial alignment keeps the semantic boundaries);
- the ΔF1 of each applied revision alone;
- time-weighted step agreement (0.5 s grid) for initial and final alignments, only on annotated time whose label maps to note steps in `configs/procedural_step_map.json` (written after the freeze). Mapping coverage, unmapped labels and note steps without a label are listed.

Outputs: `outputs/<case>/evaluation/procedural_alignment_v1/{evaluation.json, evaluation.md}`.
