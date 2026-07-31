#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 4 ]]; then
  echo "usage: $0 START END DEVICE OUTPUT_DIR" >&2
  exit 2
fi

START="$1"
END="$2"
DEVICE="$3"
OUTPUT_DIR="$4"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

args=(
  --start "${START}" \
  --end "${END}" \
  --device "${DEVICE}" \
  --output_dir "${OUTPUT_DIR}" \
  --prompt_file "${SCRIPT_DIR}/paper_prompt.txt" \
  --base_seed 20260715 \
  --steps 10 \
  --schedule_mode flowdps_finite \
  --tau_anchor 0.5 \
  --linear_iterations 3 \
  --linear_tolerance 0 \
  --measurement_noise_std 0.005 \
  --epsilon_post 2.5e-5 \
  --epsilon_eta 1e-8 \
  --eta_min 0 \
  --eta_max 2 \
  --epsilon_beta 1e-8 \
  --extrapolation_mode adaptive \
  --posterior_outer_iterations 1 \
  --color_anchor_mode prior_chroma_lifted \
  --guidance_scale 1.0 \
  --skip_existing
)
[[ "${SAVE_RAW_PT:-0}" == "1" ]] && args+=(--save_raw_pt)

cd "${SCRIPT_DIR}"
exec "your path" run_sd35_colorization.py "${args[@]}"
