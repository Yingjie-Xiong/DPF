#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda:0}"
MAX_IMAGES="${MAX_IMAGES:-1000}"

: "${FFHQ768_ROOT:?Set FFHQ768_ROOT to the prepared directory containing 1000 PNGs}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to a new fixed-operator output directory}"
: "${BKSE_CHECKPOINT:?Set BKSE_CHECKPOINT to GOPRO_wVAE.pth}"

MANIFEST="${MANIFEST:-$SCRIPT_DIR/../../datasets/ffhq768/ffhq768_manifest.json}"

"$PYTHON" "$SCRIPT_DIR/generate_all_operator_states.py" \
  --ffhq768-root "$FFHQ768_ROOT" \
  --manifest "$MANIFEST" \
  --output-root "$OUTPUT_ROOT" \
  --bkse-checkpoint "$BKSE_CHECKPOINT" \
  --device "$DEVICE" \
  --max-images "$MAX_IMAGES" \
  --write-sha256
