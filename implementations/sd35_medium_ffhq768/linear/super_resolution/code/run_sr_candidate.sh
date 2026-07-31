#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-your path}"
PYTHON="${PYTHON:-your path}"
GPU="${GPU:-0}"
START_ID="${START_ID:-0}"
END_ID="${END_ID:-1}"
STEPS="${STEPS:-10}"
COVARIANCE_MODE="${COVARIANCE_MODE:-iso}"
GN_OUTER="${GN_OUTER:-1}"
EXTRAPOLATION_MODE="${EXTRAPOLATION_MODE:-adaptive}"
OUTPUT_DIR="${OUTPUT_DIR:-your path}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
SAVE_RAW_PT="${SAVE_RAW_PT:-0}"

case "$COVARIANCE_MODE" in
  iso) LINEAR_SOLVER=pcg ;;
  tweedie_fd_xs) LINEAR_SOLVER=gmres ;;
  *) echo "Unsupported COVARIANCE_MODE=$COVARIANCE_MODE" >&2; exit 2 ;;
esac

if [[ "$GN_OUTER" != "1" && "$GN_OUTER" != "2" ]]; then
  echo "GN_OUTER must be 1 or 2" >&2
  exit 2
fi

cd "$CODE_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"

EXTRA_ARGS=()
if [[ "$SKIP_EXISTING" == "1" ]]; then
  EXTRA_ARGS+=(--skip_existing)
fi
if [[ "$SAVE_RAW_PT" == "1" ]]; then
  EXTRA_ARGS+=(--save_raw_pt)
fi

"$PYTHON" run_sd35_sr.py \
  --model_path "your path" \
  --prompt_file "$CODE_ROOT/paper_prompt.txt" \
  --data_root "your path" \
  --degraded_root "your path" \
  --dataset FFHQ768 \
  --output_dir "$OUTPUT_DIR" \
  --start "$START_ID" --end "$END_ID" \
  --device cuda:0 --dtype bfloat16 --base_seed 20260706 \
  --steps "$STEPS" --schedule_mode flowdps_finite --tau_anchor 0.5 \
  --covariance_mode "$COVARIANCE_MODE" \
  --linear_solver "$LINEAR_SOLVER" \
  --linear_iterations 3 --linear_tolerance 0 \
  --measurement_noise_std 0.005 \
  --epsilon_post 2.5e-5 --epsilon_eta 1e-8 --epsilon_beta 1e-8 \
  --eta_min 0 --eta_max 2 \
  --extrapolation_mode "$EXTRAPOLATION_MODE" \
  --measurement_fd_rms 0.001 \
  --covariance_fd_xs_rms 0.01 \
  --posterior_outer_iterations "$GN_OUTER" \
  --iterated_gn_s_min 0.3 --iterated_gn_s_max 0.7 \
  --iterated_gn_backtracking_steps 4 \
  --anchor_epsilon 1e-6 \
  --anchor_cg_iterations 100 --anchor_cg_tolerance 1e-6 \
  "${EXTRA_ARGS[@]}"
