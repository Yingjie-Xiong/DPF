#!/usr/bin/env bash
set -euo pipefail

# Future full-run building block. START_ID and END_ID are intentionally required.
: "${START_ID:?Set START_ID (inclusive)}"
: "${END_ID:?Set END_ID (exclusive)}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-your path}" \
bash "$SCRIPT_DIR/run_frozen_box.sh"
