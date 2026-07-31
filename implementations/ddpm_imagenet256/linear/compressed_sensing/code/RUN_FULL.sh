#!/usr/bin/env bash
set -euo pipefail

GPU="${1:-0}"
START="${2:-0}"
END="${3:-1000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python "$SCRIPT_DIR/run_dpf_compressed_sensing.py" \
  --gpu "$GPU" --start-id "$START" --end-id "$END" \
  --steps 12 --tau-anchor 0.5 --sigma-schedule vp_native \
  --obs-sigma 0.005 --posterior-pcg-iters 3 \
  --save-samples --save-tensors
