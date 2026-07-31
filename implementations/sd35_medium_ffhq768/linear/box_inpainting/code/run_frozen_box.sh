#!/usr/bin/env bash
set -euo pipefail

# Frozen DPF SD3.5-Medium box-inpainting launcher.
# This script runs only the half-open image range [START_ID, END_ID).

CODE_ROOT="${CODE_ROOT:-your path}"
PYTHON="${PYTHON:-your path}"
GPU="${GPU:-0}"
START_ID="${START_ID:-0}"
END_ID="${END_ID:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-your path}"

cd "$CODE_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"

"$PYTHON" run_sd35_box_inpainting.py \
  --model_path "your path" \
  --prompt_file "$CODE_ROOT/paper_prompt.txt" \
  --data_root "your path" \
  --degraded_root "your path" \
  --dataset FFHQ768 \
  --output_dir "$OUTPUT_DIR" \
  --start "$START_ID" \
  --end "$END_ID" \
  --device cuda:0 \
  --dtype bfloat16 \
  --base_seed 20260706 \
  --steps 10 \
  --schedule_mode flowdps_finite \
  --tau_anchor 0.5 \
  --covariance_mode tweedie_fd_xs \
  --covariance_fd_xs_rms 0.01 \
  --measurement_fd_rms 0.001 \
  --linear_solver gmres \
  --linear_iterations 3 \
  --linear_tolerance 0 \
  --measurement_noise_std 0.005 \
  --epsilon_post 2.5e-5 \
  --epsilon_eta 1e-8 \
  --epsilon_beta 1e-8 \
  --eta_min 0 \
  --eta_max 2 \
  --eta_schedule_mode constant \
  --anchor_mode harmonic \
  --harmonic_iterations 512 \
  --anchor_refine_steps 0 \
  --particles 1 \
  --particle_select_s 0.5 \
  --particle_seed_stride 1000003 \
  --particle_score_mode boundary_rms \
  --particle_boundary_width 16 \
  --posterior_outer_iterations 1 \
  --iterated_gn_s_min 0.3 \
  --iterated_gn_s_max 0.7 \
  --iterated_gn_backtracking_steps 4 \
  --skip_existing
