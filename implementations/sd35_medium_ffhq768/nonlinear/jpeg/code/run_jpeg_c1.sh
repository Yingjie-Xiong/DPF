#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-your path}"
PYTHON="${PYTHON:-your path}"
GPU="${GPU:-0}"
START_ID="${START_ID:-0}"
END_ID="${END_ID:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-your path}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
SAVE_RAW_PT="${SAVE_RAW_PT:-0}"
SAVE_RECONSTRUCTED_PT="${SAVE_RECONSTRUCTED_PT:-0}"

cd "$CODE_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"

EXTRA_ARGS=()
if [[ "$SKIP_EXISTING" == "1" ]]; then
  EXTRA_ARGS+=(--skip_existing)
fi
if [[ "$SAVE_RAW_PT" == "1" ]]; then
  EXTRA_ARGS+=(--save_raw_pt)
fi
if [[ "$SAVE_RECONSTRUCTED_PT" == "1" ]]; then
  EXTRA_ARGS+=(--save_reconstructed_pt)
fi

"$PYTHON" run_sd35_jpeg.py \
  --model_path "your path" \
  --prompt_file "$CODE_ROOT/paper_prompt.txt" \
  --data_root "your path" \
  --degraded_root "your path" \
  --dataset FFHQ768 \
  --output_dir "$OUTPUT_DIR" \
  --start "$START_ID" --end "$END_ID" \
  --device cuda:0 --dtype bfloat16 --base_seed 20260706 \
  --qf 10 --steps 10 --schedule_mode flowdps_finite \
  --tau_anchor 0.5 --max_additive_sigma 0 \
  --covariance_mode iso \
  --linear_solver gmres --linear_iterations 3 --linear_tolerance 0 \
  --measurement_noise_std 0.005 \
  --epsilon_post 2.5e-5 --epsilon_eta 1e-8 --epsilon_beta 1e-8 \
  --eta_min 0 --eta_max 2 --transport_gain_mode adaptive_ls \
  --extrapolation_mode adaptive \
  --measurement_fd_rms 0.001 --covariance_fd_xs_rms 0.01 \
  --posterior_outer_iterations 1 \
  --iterated_gn_s_min 0.3 --iterated_gn_s_max 0.7 \
  --iterated_gn_backtracking_steps 4 \
  --anchor_refine_steps 0 \
  "${EXTRA_ARGS[@]}"
