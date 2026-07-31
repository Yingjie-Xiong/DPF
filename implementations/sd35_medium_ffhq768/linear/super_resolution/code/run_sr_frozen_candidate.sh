#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-your path}"
RESULT_ROOT="${RESULT_ROOT:-your path}"
GPU="${GPU:-0}"
START_ID="${START_ID:-0}"
END_ID="${END_ID:-5}"
OUTPUT_DIR="${OUTPUT_DIR:-$RESULT_ROOT/sr_frozen_candidate_smoke}"

GPU="$GPU" START_ID="$START_ID" END_ID="$END_ID" STEPS=10 \
COVARIANCE_MODE=iso GN_OUTER=1 EXTRAPOLATION_MODE=adaptive \
OUTPUT_DIR="$OUTPUT_DIR" \
bash "$CODE_ROOT/run_sr_candidate.sh"
