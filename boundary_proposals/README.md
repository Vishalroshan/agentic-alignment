# Boundary proposals (stage 2b)

- **Purpose:** Candidate step boundaries from V-JEPA trajectories: RBF-MMD change score between 16 s windows, then NMS.
- **Inputs:** a V-JEPA cache and its `timeline.json`
- **Outputs:** `boundary_scores.csv`, `boundary_peaks.csv`, `inference_manifest.json`
- **Usage:** `aa-boundaries --case case_a --cache outputs/case_a/vjepa/v1 --out-dir outputs/case_a/boundary_proposals/v1`
- **Status:** run on real cases (CPU)

## Details

Independent CPU Python project. Install from root with `python -m pip install --no-deps -e ./common -e ./boundary_proposals` after installing NumPy (and matplotlib for `--plot`). No Torch, OpenCV or V-JEPA model required. `aa-boundaries --help` describes inputs.

`src/boundary_proposals/numerics.py`: fixed 2 s candidate grid, L2 pooling, median case-distance bandwidth, biased RBF-MMD and 8 s NMS. `propose.py`: 16 s left/right windows, minimum 75% support (24 out of expected 32 trajectory rows per side), RBF bandwidth 0.5 times case median distance, exports ranked candidates. `plot.py`: optional score plot. `constants.py`: frozen proposal geometry. Inference does not read ground truth or operative notes.

Inputs: `--case`, `--out-dir`, either `--cache` (V-JEPA NPZ directory) or `--trajectory` (normalized generic NPZ), and a timeline: `--timeline timeline.json`, or `--masks-run` (only anchors.jsonl is read), or by default `<cache>/timeline.json` written by `aa-vjepa`/`aa-vjepa-register`. The CLI checks the cache's clip names and frame counts against the timeline and refuses explicitly partial or incomplete caches. Generic trajectory providers are responsible for matching the timeline and expected ~0.5 s cadence. Default keeps all NMS peaks; optional `--num-boundaries` / `--min-score` are diagnostic selectors. Do not derive selection from held-out ground truth.

Outputs: `boundary_scores.csv`, `boundary_peaks.csv`, `inference_manifest.json` (adds `timeline_source`, `source_offset_frames`, `n_trajectory_rows`), and with `--plot` `boundary_scores.png` (score vs processed time, all NMS candidates, top 10 ranks labelled). Use unique run directories to avoid overwriting. Test with `python -m pytest -q boundary_proposals/tests`. Numerical scoring is unchanged.
