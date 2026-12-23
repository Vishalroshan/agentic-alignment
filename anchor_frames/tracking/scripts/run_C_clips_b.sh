#!/usr/bin/env bash
# Run C (v2.4.3 + handover + points across the anatomy, spread over >= 30% of the view,
# + pooled links with the
# relaxed link test) on every clip of the given surgeries, one after another.
# Step 1 (proxies + masks) must already exist. Start one copy per worker:
#
#   nohup bash scripts/run_C_clips_b.sh case_d case_a > results/footprints_C_spread_clips_b/logs/worker1.log 2>&1 &
#   nohup bash scripts/run_C_clips_b.sh case_b case_c > results/footprints_C_spread_clips_b/logs/worker2.log 2>&1 &
#   bash scripts/run_C_clips_b.sh case_d --clips 3-13      # chosen clips of one surgery
#
# Resumable: clips with stabilized.mp4 are skipped. Results in
# results/footprints_C_spread_clips_b/<surgery>/clip_NNN/ (with --dump tracks for clip_links.py).
CODE=$(cd "$(dirname "$0")/.." && pwd)
export ANCHOR_TRACKING_ROOT=${ANCHOR_TRACKING_ROOT:?set ANCHOR_TRACKING_ROOT to the data folder (media/, results/)}
cd "$ANCHOR_TRACKING_ROOT" || exit 1
PY=${PY:-python}
OUT=${OUT:-results/footprints_C_spread_clips_b}
C_FLAGS="--motion flow --handover --link-pooled --link-soft-weights --link-allow-frac 0.025 --link-agree tip --dump --anatomy-min-cover 0.3"
mkdir -p $OUT/logs
CLIPS=()
SURGERIES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --clips) CLIPS=(--clips "$2"); shift 2;;
    *) SURGERIES+=("$1"); shift;;
  esac
done
for s in "${SURGERIES[@]}"; do
  $PY -u "$CODE/surgeries/clips_b_v2_4.py" footprints "$s" "${CLIPS[@]}" --out $OUT --ref-select scored \
      --sampling anatomy --long-lock $OUT/logs/long_clip.lock --extra "$C_FLAGS"
  echo "$s footprints exit $? $(date)"
done
echo done
