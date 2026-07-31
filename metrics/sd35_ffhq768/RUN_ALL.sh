#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 1 ]]; then
  echo "usage: $0 EXPERIMENT_MANIFEST.json" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="$1"
PYTHON="${PYTHON:-python}"
LOG_ROOT="${METRIC_LOG_ROOT:-your path}"
mkdir -p "$LOG_ROOT"

run_queue() {
  local gpu="$1"
  shift
  local task
  for task in "$@"; do
    echo "[$(date -Is)] gpu=$gpu task=$task start"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$SCRIPT_DIR/evaluate_sd35.py" \
      --manifest "$MANIFEST" \
      --task "$task" \
      --device cuda:0 \
      >"$LOG_ROOT/${task}.log" 2>&1
    echo "[$(date -Is)] gpu=$gpu task=$task done"
  done
}

run_queue 0 box_inpainting gaussian_deblur jpeg & pid0=$!
run_queue 1 random_inpainting motion_deblur hdr & pid1=$!
run_queue 2 super_resolution colorization & pid2=$!
run_queue 3 compressed_sensing nonlinear_deblur & pid3=$!

status=0
for pid in "$pid0" "$pid1" "$pid2" "$pid3"; do
  if ! wait "$pid"; then
    status=1
  fi
done
[[ "$status" -eq 0 ]] || exit "$status"

"$PYTHON" "$SCRIPT_DIR/aggregate_results.py" --manifest "$MANIFEST"
