#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-your path}"
GPU="${GPU:-0}"
START_ID="${START_ID:-0}"
END_ID="${END_ID:-1000}"
OUTPUT_DIR="${OUTPUT_DIR:-your path}"

if [[ "${CONFIRM_FULL:-NO}" != "YES" ]]; then
  echo "Full Nonlinear Deblur shard is locked. Set CONFIRM_FULL=YES only after all tasks pass preflight." >&2
  exit 2
fi

GPU="$GPU" START_ID="$START_ID" END_ID="$END_ID" \
OUTPUT_DIR="$OUTPUT_DIR" \
SKIP_EXISTING=1 SAVE_RAW_PT=0 SAVE_RECONSTRUCTED_PT=0 \
STEPS=10 COVARIANCE_MODE=iso LINEAR_SOLVER=gmres LINEAR_ITERATIONS=5 \
GN_OUTER=1 GN_S_MIN=0 GN_S_MAX=0.7 EXTRAPOLATION_MODE=adaptive \
OPERATOR_LINEARIZATION_MODE=clamped MEASUREMENT_JVP_MODE=central_fd \
MAX_ADDITIVE_SIGMA=0 ETA_MAX=2 TRANSPORT_GAIN_MODE=adaptive_ls FIXED_ETA=1 \
ANCHOR_REFINE_STEPS=0 \
exec "$CODE_ROOT/run_nonlinear_candidate.sh"
