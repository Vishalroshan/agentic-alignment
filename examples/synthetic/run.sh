#!/usr/bin/env bash
# Synthetic end-to-end example (CPU, no data, no model weights). Run from the repository root:
#   bash examples/synthetic/run.sh            # writes work/synthetic/ (git-ignored)
set -euo pipefail
ROOT=${1:-work/synthetic}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH=$(ls -d "$REPO"/*/src "$REPO"/experiments/*/src | tr '\n' ':')${PYTHONPATH:-}
PY=${PY:-python}
$PY "$REPO/examples/synthetic/make_case.py" "$ROOT"
$PY "$REPO/examples/synthetic/run_example.py" "$ROOT"
cd "$ROOT"
$PY -m alignment_evaluation.semantic_refinement synthetic_case
$PY -m alignment_evaluation.procedural_alignment synthetic_case
