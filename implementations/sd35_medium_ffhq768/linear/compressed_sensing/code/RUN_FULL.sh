#!/usr/bin/env bash
# Formal full-dataset entry point.
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-your path}"
RUN_NAME="${RUN_NAME:-dpf_cs_sd35m_ffhq768_vdpf25_paper10_full}"
RESULT_ROOT="${RESULT_ROOT:-your path}"

if [[ "${CONFIRM_FULL:-NO}" != "YES" ]]; then
  echo "Full CS run is locked. Set CONFIRM_FULL=YES only after all tasks pass preflight." >&2
  exit 2
fi

mkdir -p "$RESULT_ROOT/logs"

launch_shard() {
  local gpu="$1" start="$2" end="$3" shard="$4"
  GPU="$gpu" START_ID="$start" END_ID="$end" \
    OUTPUT_DIR="$RESULT_ROOT/$shard" SKIP_EXISTING=1 SAVE_RAW_PT=0 \
    COVARIANCE_MODE=iso GN_OUTER=1 EXTRAPOLATION_MODE=adaptive \
    bash "$CODE_ROOT/run_cs_candidate.sh" \
    >"$RESULT_ROOT/logs/gpu${gpu}_${start}_${end}.log" 2>&1 &
  LAST_PID=$!
}

launch_shard 0 0 250 shard_0000_0250; pid0=$LAST_PID
launch_shard 1 250 500 shard_0250_0500; pid1=$LAST_PID
launch_shard 2 500 750 shard_0500_0750; pid2=$LAST_PID
launch_shard 3 750 1000 shard_0750_1000; pid3=$LAST_PID

echo "Started CS PIDs: $pid0 $pid1 $pid2 $pid3"
status=0
for pid in "$pid0" "$pid1" "$pid2" "$pid3"; do
  if ! wait "$pid"; then
    echo "CS shard process failed: PID $pid" >&2
    status=1
  fi
done
if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi

for shard in shard_0000_0250 shard_0250_0500 shard_0500_0750 shard_0750_1000; do
  root="$RESULT_ROOT/$shard"
  raw_count="$(find "$root/raw_decoded" -maxdepth 1 -type f -name '*.png' | wc -l)"
  formal_pt_count="$(find "$root/reconstructed_pt" -maxdepth 1 -type f -name '*.pt' | wc -l)"
  formal_count="$(find "$root/reconstructed" -maxdepth 1 -type f -name '*.png' | wc -l)"
  diag_count="$(find "$root/diagnostics" -maxdepth 1 -type f -name '*.json' | wc -l)"
  if [[ "$raw_count" -ne 250 || "$formal_pt_count" -ne 250 || "$formal_count" -ne 250 || "$diag_count" -ne 250 ]]; then
    echo "Incomplete CS shard $shard: raw=$raw_count formal_pt=$formal_pt_count formal=$formal_count diagnostics=$diag_count" >&2
    exit 1
  fi
done

echo "All four CS shards completed under: $RESULT_ROOT"
