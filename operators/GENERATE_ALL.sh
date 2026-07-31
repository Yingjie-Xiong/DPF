#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

case "${1:-}" in
  ddpm)
    exec bash "$SCRIPT_DIR/ddpm_imagenet256/GENERATE_ALL.sh"
    ;;
  sd35)
    exec bash "$SCRIPT_DIR/sd35_medium_ffhq768/GENERATE_ALL.sh"
    ;;
  *)
    cat >&2 <<'EOF'
Usage:
  bash operators/GENERATE_ALL.sh ddpm
  bash operators/GENERATE_ALL.sh sd35

Required environment variables:
  DDPM: IMAGENET_ROOT, OUTPUT_ROOT, BKSE_CHECKPOINT
  SD3.5: FFHQ768_ROOT, OUTPUT_ROOT, BKSE_CHECKPOINT
EOF
    exit 2
    ;;
esac
