#!/usr/bin/env bash
set -euo pipefail

# One-image validation only. It never launches the 1000-image run.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

GPU="${GPU:-0}" \
START_ID="${START_ID:-0}" \
END_ID="${END_ID:-1}" \
OUTPUT_DIR="${OUTPUT_DIR:-your path}" \
bash "$SCRIPT_DIR/run_frozen_box.sh"
