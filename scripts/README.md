# scripts

- `run_vjepa_and_boundaries.sh STAGE`: the exact V-JEPA, boundary-proposal and boundary-evaluation commands of the v1
  runs (`link | validate | vjepa | boundaries | evaluate | all`). Needs `VJEPA_REPO`, `VJEPA_CKPT`, and `LEGACY` for
  the `link` / `validate` stages (registration of earlier V-JEPA caches).
- `render_alignment_review.py CASE [RUN]`: review video of a frozen procedural alignment (video, note steps, one row
  per configuration). `PRED=<dir>` renders an Opus workspace's predictions instead; `FINAL_FIXED=1` draws only the
  final one-segment-per-step row, for external reviewers. Reads no ground truth. Needs OpenCV and ffmpeg.
