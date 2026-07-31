#!/usr/bin/env bash
# Formal full-dataset entry point.
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-your path}"
RESULT_ROOT="${RESULT_ROOT:-your path}"

[[ "${CONFIRM_FULL:-}" == "YES" ]] || {
  printf '%s\n' 'Full HDR-D run is locked. Set CONFIRM_FULL=YES after all tasks pass preflight.' >&2
  exit 2
}

VARIANT=hdr_d CODE_ROOT="$CODE_ROOT" RESULT_ROOT="$RESULT_ROOT" \
  "$CODE_ROOT/run_hdr_variant_full_4gpu.sh"
