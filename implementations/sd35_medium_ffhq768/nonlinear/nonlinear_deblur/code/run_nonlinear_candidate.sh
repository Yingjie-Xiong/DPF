#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-your path}"
PYTHON="${PYTHON:-your path}"
GPU="${GPU:-0}"
START_ID="${START_ID:-0}"
END_ID="${END_ID:-1}"
STEPS="${STEPS:-10}"
COVARIANCE_MODE="${COVARIANCE_MODE:-iso}"
LINEAR_SOLVER="${LINEAR_SOLVER:-gmres}"
LINEAR_ITERATIONS="${LINEAR_ITERATIONS:-5}"
GN_OUTER="${GN_OUTER:-1}"
GN_S_MIN="${GN_S_MIN:-0}"
GN_S_MAX="${GN_S_MAX:-0.7}"
EXTRAPOLATION_MODE="${EXTRAPOLATION_MODE:-adaptive}"
OPERATOR_LINEARIZATION_MODE="${OPERATOR_LINEARIZATION_MODE:-clamped}"
MEASUREMENT_JVP_MODE="${MEASUREMENT_JVP_MODE:-central_fd}"
MAX_ADDITIVE_SIGMA="${MAX_ADDITIVE_SIGMA:-0}"
ANCHOR_REFINE_STEPS="${ANCHOR_REFINE_STEPS:-0}"
ETA_MAX="${ETA_MAX:-2}"
TRANSPORT_GAIN_MODE="${TRANSPORT_GAIN_MODE:-adaptive_ls}"
FIXED_ETA="${FIXED_ETA:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-your path}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
SAVE_RAW_PT="${SAVE_RAW_PT:-0}"
SAVE_RECONSTRUCTED_PT="${SAVE_RECONSTRUCTED_PT:-0}"

case "$COVARIANCE_MODE:$LINEAR_SOLVER" in
  iso:pcg|iso:gmres|tweedie_fd_xs:gmres) ;;
  *) echo "Unsupported covariance/solver pair: $COVARIANCE_MODE/$LINEAR_SOLVER" >&2; exit 2 ;;
esac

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

"$PYTHON" run_sd35_nonlinear_deblur.py \
  --model_path "your path" \
  --prompt_file "$CODE_ROOT/paper_prompt.txt" \
  --data_root "your path" \
  --degraded_root "your path" \
  --dataset FFHQ768 \
  --output_dir "$OUTPUT_DIR" \
  --start "$START_ID" --end "$END_ID" \
  --device cuda:0 --dtype bfloat16 --base_seed 20260706 \
  --steps "$STEPS" --schedule_mode flowdps_finite --tau_anchor 0.5 \
  --max_additive_sigma "$MAX_ADDITIVE_SIGMA" \
  --covariance_mode "$COVARIANCE_MODE" \
  --linear_solver "$LINEAR_SOLVER" \
  --linear_iterations "$LINEAR_ITERATIONS" --linear_tolerance 0 \
  --measurement_noise_std 0.005 \
  --epsilon_post 2.5e-5 --epsilon_eta 1e-8 --epsilon_beta 1e-8 \
  --eta_min 0 --eta_max "$ETA_MAX" \
  --transport_gain_mode "$TRANSPORT_GAIN_MODE" --fixed_eta "$FIXED_ETA" \
  --extrapolation_mode "$EXTRAPOLATION_MODE" \
  --operator_linearization_mode "$OPERATOR_LINEARIZATION_MODE" \
  --measurement_jvp_mode "$MEASUREMENT_JVP_MODE" \
  --measurement_fd_rms 0.01 --covariance_fd_xs_rms 0.01 \
  --posterior_outer_iterations "$GN_OUTER" \
  --iterated_gn_s_min "$GN_S_MIN" --iterated_gn_s_max "$GN_S_MAX" \
  --iterated_gn_backtracking_steps 4 \
  --anchor_refine_steps "$ANCHOR_REFINE_STEPS" \
  "${EXTRA_ARGS[@]}"
