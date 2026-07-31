#!/usr/bin/env bash
# Formal full-dataset entry point.
set -euo pipefail

if [[ "${CONFIRM_FULL:-NO}" != "YES" ]]; then
  echo "Full run is disabled by default."
  echo "Set CONFIRM_FULL=YES after all eleven tasks are frozen."
  exit 2
fi

CODE_ROOT="${CODE_ROOT:-your path}"
RESULT_ROOT="${RESULT_ROOT:-your path}"
mkdir -p "$RESULT_ROOT/logs"

launch_shard() {
  local gpu="$1" start="$2" end="$3" name="$4"
  GPU="$gpu" START_ID="$start" END_ID="$end" \
    OUTPUT_DIR="$RESULT_ROOT/$name" CODE_ROOT="$CODE_ROOT" \
    bash "$CODE_ROOT/run_random_candidate.sh" \
    >"$RESULT_ROOT/logs/gpu${gpu}_${start}_${end}.log" 2>&1 &
  LAST_PID=$!
}

launch_shard 0 0 250 shard_0000_0250; pid0=$LAST_PID
launch_shard 1 250 500 shard_0250_0500; pid1=$LAST_PID
launch_shard 2 500 750 shard_0500_0750; pid2=$LAST_PID
launch_shard 3 750 1000 shard_0750_1000; pid3=$LAST_PID

echo "Started PIDs: $pid0 $pid1 $pid2 $pid3"
status=0
for pid in "$pid0" "$pid1" "$pid2" "$pid3"; do
  if ! wait "$pid"; then
    echo "Random Inpainting shard process failed: PID $pid" >&2
    status=1
  fi
done
if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi

for shard in shard_0000_0250 shard_0250_0500 shard_0500_0750 shard_0750_1000; do
  root="$RESULT_ROOT/$shard"
  reconstructed_count="$(find "$root/reconstructed" -maxdepth 1 -type f -name '*.png' | wc -l)"
  diag_count="$(find "$root/diagnostics" -maxdepth 1 -type f -name '*.json' | wc -l)"
  if [[ "$reconstructed_count" -ne 250 || "$diag_count" -ne 250 ]]; then
    echo "Incomplete Random Inpainting shard $shard: reconstructed=$reconstructed_count diag=$diag_count" >&2
    exit 1
  fi
done
echo "All four Random Inpainting shards completed under: $RESULT_ROOT"
