#!/usr/bin/env bash
# v1 run for all five cases: exact commands behind outputs/<case>/{vjepa,boundary_proposals,evaluation}/v1.
#
#   conda activate tis_seg          # torch + OpenCV + numpy/scipy/matplotlib
#   bash scripts/run_vjepa_and_boundaries.sh STAGE    # STAGE: link | validate | vjepa | boundaries | evaluate | all
#
# Prerequisites (one-off, see README): data/<case>/ layout; data/case_d/processed/ from
#   python microclips/reconstruct_from_clips.py case_d
# and the image-based offset check python microclips/verify_timelines.py.
set -euo pipefail
cd "$(dirname "$0")/.."

VJEPA_REPO=${VJEPA_REPO:-$HOME/models/vjepa2}
VJEPA_CKPT=${VJEPA_CKPT:-$HOME/models/vjepa2_weights/vjepa2_1_vitl_384_encoder.pt}
LEGACY=${LEGACY:-}   # legacy V-JEPA results folder (only for the link/validate stages)
CASES=(case_e case_b case_c case_a case_d)
LEGACY_CASES=(case_b case_c case_a)
CASE_D_CROP_X0=426   # legacy crop rule (median Run C view circle, as for the three legacy cases)

fresh() {  # refuse to overwrite validated outputs: every target must be absent or an empty dir
  local t
  for t in "$@"; do
    if [[ -e "$t" && ! ( -d "$t" && -z "$(ls -A "$t")" ) ]]; then
      echo "refusing to overwrite $t; move it aside or use a new run id" >&2; exit 1
    fi
  done
}

link() {  # register existing legacy caches without copying or re-running inference
  for c in "${LEGACY_CASES[@]}"; do fresh "outputs/$c/vjepa/v1"; done
  for c in "${LEGACY_CASES[@]}"; do
    aa-vjepa-register --case "$c" --cache "$LEGACY/trajectory/$c" \
      --masks-run "$LEGACY/masks_run/$c" --video "data/$c/raw/$c.mp4" \
      --out-dir "outputs/$c/vjepa/v1"
  done
}

validate() {  # case_b numerical equivalence against the legacy cache, existing FOV mask
  local d=outputs/case_b/vjepa/validation_v1
  fresh "$d/masks_run_input" "$d/video_input" "$d/compare_masks_run_input.json" \
    "$d/compare_video_input.json" "$d/masks_run_input_meta.json" "$d/video_input_meta.json"
  mkdir -p "$d"
  aa-vjepa --masks-run data/case_b/masks_run --repo "$VJEPA_REPO" --checkpoint "$VJEPA_CKPT" \
    --fov-from data/case_b/masks_run/fov_mask.npy --out-dir "$d/masks_run_input"
  aa-vjepa-compare --old "$LEGACY/trajectory/case_b" --new "$d/masks_run_input" \
    | tee "$d/compare_masks_run_input.json"
  aa-vjepa --video data/case_b/raw/case_b.mp4 --crop-x0 447 --repo "$VJEPA_REPO" \
    --checkpoint "$VJEPA_CKPT" --fov-from data/case_b/masks_run/fov_mask.npy \
    --out-dir "$d/video_input"
  aa-vjepa-compare --old "$LEGACY/trajectory/case_b" --new "$d/video_input" \
    --fields traj_full frame_idx real | tee "$d/compare_video_input.json"
  # Keep run settings/runtimes next to the reports; the two caches are disposable afterwards.
  cp "$d/masks_run_input/meta.json" "$d/masks_run_input_meta.json"
  cp "$d/video_input/meta.json" "$d/video_input_meta.json"
}

vjepa() {  # the two cases without a usable legacy cache
  fresh outputs/case_e/vjepa/v1 outputs/case_d/vjepa/v1
  aa-vjepa --video data/case_e/raw/case_e.mp4 --repo "$VJEPA_REPO" --checkpoint "$VJEPA_CKPT" \
    --out-dir outputs/case_e/vjepa/v1                      # crop + FOV estimated, no masks
  aa-vjepa --video data/case_d/processed/case_d.mp4 --crop-x0 "$CASE_D_CROP_X0" \
    --source-offset-frames 10 --repo "$VJEPA_REPO" --checkpoint "$VJEPA_CKPT" \
    --out-dir outputs/case_d/vjepa/v1
}

boundaries() {  # label-free; timeline from <cache>/timeline.json; all NMS candidates kept
  for c in "${CASES[@]}"; do fresh "outputs/$c/boundary_proposals/v1"; done
  for c in "${CASES[@]}"; do
    aa-boundaries --case "$c" --cache "outputs/$c/vjepa/v1" \
      --out-dir "outputs/$c/boundary_proposals/v1" --plot
  done
}

evaluate() {  # ground truth is read only here
  for c in "${CASES[@]}"; do fresh "outputs/$c/evaluation/v1"; done
  fresh outputs/summary_v1.md
  for c in "${CASES[@]}"; do
    prev=()
    [[ -d "$LEGACY/rbf_boundary_detector/$c" ]] && prev=(--previous "$LEGACY/rbf_boundary_detector/$c")
    aa-evaluate --case "$c" --proposals "outputs/$c/boundary_proposals/v1" \
      --cache "outputs/$c/vjepa/v1" --steps "data/$c/ground_truth/steps.json" \
      --alignment configs/ground_truth_alignment.json "${prev[@]}" \
      --timeline-check "outputs/timeline_checks/v1/$c.json" \
      --out-dir "outputs/$c/evaluation/v1"
  done
  aa-evaluate-summary --outputs outputs --cases "${CASES[@]}" --run v1 \
    --timeline-checks outputs/timeline_checks/v1 --out outputs/summary_v1.md
}

case "${1:-}" in
  link|validate|vjepa|boundaries|evaluate) "$1" ;;
  all) link; validate; vjepa; boundaries; evaluate ;;
  *) echo "usage: $0 link|validate|vjepa|boundaries|evaluate|all" >&2; exit 2 ;;
esac
