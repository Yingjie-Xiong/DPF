#!/usr/bin/env bash
# Formal full-dataset entry point.
set -euo pipefail

# Deliberate safety lock: full execution requires explicit confirmation.
if [[ "${CONFIRM_FULL:-NO}" != "YES" ]]; then
  echo "Full run is locked. Re-run with CONFIRM_FULL=YES only after all tasks are ready." >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESULT_ROOT="${RESULT_ROOT:-your path}"
mkdir -p "$RESULT_ROOT/logs"

GPU=0 START_ID=0 END_ID=250 \
  OUTPUT_DIR="$RESULT_ROOT/shard_0000_0250" \
  bash "$SCRIPT_DIR/run_full_shard_final.sh" \
  >"$RESULT_ROOT/logs/gpu0_0000_0250.log" 2>&1 &
pid0=$!

GPU=1 START_ID=250 END_ID=500 \
  OUTPUT_DIR="$RESULT_ROOT/shard_0250_0500" \
  bash "$SCRIPT_DIR/run_full_shard_final.sh" \
  >"$RESULT_ROOT/logs/gpu1_0250_0500.log" 2>&1 &
pid1=$!

GPU=2 START_ID=500 END_ID=750 \
  OUTPUT_DIR="$RESULT_ROOT/shard_0500_0750" \
  bash "$SCRIPT_DIR/run_full_shard_final.sh" \
  >"$RESULT_ROOT/logs/gpu2_0500_0750.log" 2>&1 &
pid2=$!

GPU=3 START_ID=750 END_ID=1000 \
  OUTPUT_DIR="$RESULT_ROOT/shard_0750_1000" \
  bash "$SCRIPT_DIR/run_full_shard_final.sh" \
  >"$RESULT_ROOT/logs/gpu3_0750_1000.log" 2>&1 &
pid3=$!

echo "Started PIDs: $pid0 $pid1 $pid2 $pid3"
status=0
for pid in "$pid0" "$pid1" "$pid2" "$pid3"; do
  if ! wait "$pid"; then
    echo "Box Inpainting shard process failed: PID $pid" >&2
    status=1
  fi
done
if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi

for shard in shard_0000_0250 shard_0250_0500 shard_0500_0750 shard_0750_1000; do
  root="$RESULT_ROOT/$shard"
  reconstructed_count="$(find "$root/reconstructed" -maxdepth 1 -type f -name '*.png' | wc -l)"
  raw_count="$(find "$root/raw_decoded" -maxdepth 1 -type f -name '*.png' | wc -l)"
  diagnostic_count="$(find "$root/diagnostics" -maxdepth 1 -type f -name '*.json' | wc -l)"
  if [[ "$reconstructed_count" -ne 250 || "$raw_count" -ne 250 || "$diagnostic_count" -ne 250 ]]; then
    echo "Incomplete Box Inpainting shard $shard: reconstructed=$reconstructed_count raw=$raw_count diagnostics=$diagnostic_count" >&2
    exit 1
  fi
done
echo "All four Box Inpainting shards completed under: $RESULT_ROOT"
