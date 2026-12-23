# Numerical grouping (stage 6)

- **Purpose:** Over-segmented groups of consecutive clips from V-JEPA and DINO change scores (CPD, agglomerative and DP variants).
- **Inputs:** V-JEPA cache, anchors, DINO similarities, timeline checks
- **Outputs:** `microclip_index.json`, `groupings.json`, edge-score CSVs
- **Usage:** `aa-numerical-grouping --case case_a`
- **Status:** run on real cases (CPU); only `dp:vjepa+dino` is passed on

## Details

Independent CPU project. It is the numerical grouping stage of the sequential architecture: micro-clips → **numerical grouping** → description consistency → group refinement → note alignment.

From cached V-JEPA rows and DINO anchor similarities, it proposes rough, deliberately over-segmented groups of consecutive event clips (`data/<case>/clips/clip_NNN.mp4`). Alternatives and uncertainty are kept so that later stages can verify and merge.
- It reads no annotations, visual descriptions or operative notes. The index only *references* the description files by path and line.
- It runs no model.

Install from the root with `python -m pip install --no-deps -e ./common -e ./numerical_grouping` (needs NumPy and matplotlib).

```bash
aa-numerical-grouping --case case_a          # -> outputs/case_a/numerical_grouping/v1/ (must be new or empty)
aa-evaluate-numerical-grouping case_a        # afterwards, separately (evaluation project)
```

## Inputs (read only)

- `outputs/timeline_checks/v1/<case>.json`: decoded clip lengths and the image-verified clip offset.
- `outputs/<case>/vjepa/v1`: `timeline.json`, `units.json` and the `emb/*.npz` rows, read through `alignment_common.legacy_cache.load_full_scene`.
- `outputs/<case>/anchor_frames/v1/anchors.json`.
- `outputs/<case>/dino_embeddings/v1` and `v2`: `features.npz` validity and `similarities.npz` (full, anatomy, local).
- Referenced and span-checked only: `qwen_descriptions/v1/observations.jsonl`.

## Unified index (`microclip_index.json`)

Each clip record holds:
- clip ID, recording frames, processed frames and seconds, duration;
- `vjepa`: the row-index range into the cached npz (not a copy), n_rows, first/last row time, the 16 s windows touched, `context_outside_frac` (the share of each row's 16 s window lying outside the clip) and `short` (<4 rows);
- anchors: ID, time, feature row, full/anatomy/local validity and image path;
- the observation record (file, line, frame IDs).

The timestamp checks stop the run on failure:
- clips tile the V-JEPA timeline;
- a single whole-video V-JEPA unit, with row times matching the cache order;
- DINO feature order equals anchors.json;
- every anchor lies inside its clip, and its surgery time equals its recording frame;
- observation spans equal clip spans (±1 frame).

Two counts are reported but do not stop the run: rows outside every clip, and rows whose two frames straddle a clip edge (assigned by midpoint).

## Comparisons

**V-JEPA** (`vjepa_similarity.npz`, `vjepa_edge_scores.csv`):
- clip×clip cosine of mean-pooled rows;
- clip×clip **unbiased** RBF-MMD², whose null mean is 0 for any sample sizes. σ = 0.5 × the case median pairwise distance, as in the frozen detector.

Per edge:
- adjacent clips (k1), and 2 or 3 clips each side (k2, k3);
- equal-duration ±4, ±8 and ±16 s windows (d4, d8, d16);
- the frozen biased 16 s detector at the exact edge time;
- sample sizes;
- `insufficient` (<4 rows in either adjacent clip), `window_join_within_1s`, and `shared_window` (the rows either side of the edge come from one 16 s V-JEPA window, so their context overlaps).

**DINO** (`dino_similarity.npz`, `dino_edge_scores.csv`, `dino_gap_curve.json`), for each of full, anatomy and local:
- clip×clip mean and median anchor-pair cosine and pair counts. The diagonal is within-clip similarity over distinct anchors; NaN without valid anchors.
- Per edge, the final ≤2 valid anchors of the left side against the initial ≤2 of the right side.
- Runs of anchorless clips are bridged. The score goes on the last edge of the run, and the run's other edges are unobservable.
- Gap control: a label-free expected similarity e(dt), the median cosine per log time-gap bin over all valid anchor pairs of the case. Scores are reported raw and as `sim − e(gap)`.

## Grouping (`groupings.json`)

There are three sources, each with an edge score and a clip distance matrix (larger = more different):

| source | edge score | distance matrix |
|---|---|---|
| `vjepa` | k2 unbiased MMD² | within-case percentile rank of the clip×clip unbiased MMD² |
| `dino` | −(sim − e(gap)) on anatomy (full where anatomy is unobservable) | rank of 1 − mean anatomy cosine |
| `vjepa+dino` | mean of within-case percentile ranks | mean of the two rank matrices |

There is a single label-free threshold everywhere: τ = median + MAD of the source's adjacent-clip values. Group count is never fixed.

| method | rule | alternatives kept |
|---|---|---|
| `cpd` | Boundary where the edge score is a local maximum (±1 edge) and ≥ τ | Local maxima between the median and τ (`alternative`); non-maximal edges ≥ τ (`alternative_location`) |
| `tchc` | Temporally constrained average linkage: adjacent groups only, merged until the smallest adjacent linkage exceeds τ; then merged on to record every edge's merge height (`merges`) | Boundaries with height ≤ 1.25τ are `uncertain`; merged edges with height ≥ 0.75τ are `alternative` |
| `dp` | Optimal partition minimising Σ within-segment scatter (Σ_{a<b} D_ab / \|S\|) + β per segment, β = τ/2 (two single clips split exactly when their distance exceeds τ) | β swept ×0.5–2 (`alternative_groupings`); a boundary present in <60% of the sweep is `uncertain` |

Further rules:
- Clips without evidence for a source join the preceding clip; edges inside such a run are `unobservable`.
- Each group reports V-JEPA-MMD and DINO-anatomy coherence: mean distance within the group and to the neighbouring groups.
- `edge_consensus` gives each edge's support (the share of the 9 hypotheses calling a boundary) and class:
  - `consensus`: support ≥ 2/3;
  - `ambiguous`: support ≥ 1/3, or any support together with a hedged status elsewhere;
  - `minority` and `none` otherwise.
- Flags per edge: V-JEPA insufficient, window join, DINO bridged, DINO fallback.

`report.html` shows the hypothesis table, grouping timelines with consensus support, the agreement heatmap, V-JEPA edge-score variants with clip edges and window joins, the heatmaps, the DINO edge scores and gap curves, and the table of supported or ambiguous edges. It contains no ground truth. `manifest.json` records input SHA-256s, parameters, the git revision and the SHA-256 of `groupings.json`, which is the freeze checked by the evaluation.

## Limitations

- τ = median + MAD is relative to each case. It over-segments by design, and it is degenerate when adjacent values are nearly constant.
- The DP's within-segment scatter grows with segment span on the rank scale, so it splits most.
- V-JEPA rows carry 16 s window context across clip edges, and the windows tile without overlap. `shared_window` and `window_join_within_1s` flag this, but nothing corrects it.
- DINO anchors are tracking references, not uniform samples. Gap control is a case-level curve, not per pair.
- Developed on case_a only. Every constant was fixed before evaluation.

Tests (synthetic): `python -m pytest -q numerical_grouping/tests`.
