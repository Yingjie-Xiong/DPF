#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?usage: run_hdr_range.sh hdr_d START END DEVICE OUTPUT_DIR}"
START="${2:?missing START}"
END="${3:?missing END}"
DEVICE="${4:-cuda:0}"
OUTPUT_DIR="${5:-your path}"
CODE_ROOT="${CODE_ROOT:-your path}"

case "${VARIANT}" in
  hdr_d) EXTRAPOLATION="adaptive" ;;
  *) echo "Only the frozen HDR-D configuration is supported" >&2; exit 2 ;;
esac

args=(
  --device "${DEVICE}"
  --start "${START}"
  --end "${END}"
  --output_dir "${OUTPUT_DIR}"
  --prompt_file "${CODE_ROOT}/paper_prompt.txt"
  --steps 10
  --schedule_mode flowdps_finite
  --tau_anchor 0.5
  --linear_iterations 3
  --linear_tolerance 0
  --measurement_noise_std 0.005
  --epsilon_post 2.5e-5
  --eta_min 0
  --eta_max 2
  --epsilon_beta 1e-8
  --extrapolation_mode "${EXTRAPOLATION}"
  --posterior_outer_iterations 1
  --iterated_gn_s_min 0.3
  --iterated_gn_s_max 0.7
  --iterated_gn_backtracking_steps 4
)
[[ "${RESUME:-1}" == "1" ]] && args+=(--resume)
[[ "${SAVE_RAW_PT:-0}" == "1" ]] && args+=(--save_raw_pt)

cd "$CODE_ROOT"
exec "your path" run_sd35_hdr.py "${args[@]}"
