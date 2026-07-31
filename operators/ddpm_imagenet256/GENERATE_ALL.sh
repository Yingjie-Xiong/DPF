#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda:0}"
START="${START:-0}"
END="${END:-1000}"

: "${IMAGENET_ROOT:?Set IMAGENET_ROOT to the ImageNet root containing val/<WNID>/*.JPEG}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to a new fixed-operator output directory}"
: "${BKSE_CHECKPOINT:?Set BKSE_CHECKPOINT to GOPRO_wVAE.pth}"

MANIFEST="${MANIFEST:-$SCRIPT_DIR/../../datasets/imagenet256/imagenet1000_manifest.json}"

"$PYTHON" "$SCRIPT_DIR/generate_all_operator_states.py" \
  --imagenet-root "$IMAGENET_ROOT" \
  --manifest "$MANIFEST" \
  --output-root "$OUTPUT_ROOT" \
  --bkse-checkpoint "$BKSE_CHECKPOINT" \
  --device "$DEVICE" \
  --start "$START" \
  --end "$END" \
  --verify-source-sha256
