#!/usr/bin/env bash
# Formal full-dataset entry point.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULT_ROOT="${RESULT_ROOT:-your path}"

[[ "${CONFIRM_FULL:-}" == "YES" ]] || {
  printf '%s\n' 'Full colorization run is locked. Set CONFIRM_FULL=YES only after all tasks pass preflight.' >&2
  exit 2
}

mkdir -p "$RESULT_ROOT/logs"
declare -a pids=()
declare -a labels=()

cleanup() {
  local pid
  for pid in "${pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup INT TERM

for spec in "0 0 250" "1 250 500" "2 500 750" "3 750 1000"; do
  read -r gpu start end <<<"$spec"
  shard="$RESULT_ROOT/shard_${start}_${end}"
  log="$RESULT_ROOT/logs/shard_${start}_${end}.log"
  env CUDA_VISIBLE_DEVICES="$gpu" SAVE_RAW_PT=0 \
    "$SCRIPT_DIR/run_colorization_range.sh" "$start" "$end" cuda:0 "$shard" \
    >"$log" 2>&1 &
  pids+=("$!")
  labels+=("GPU ${gpu} [${start},${end})")
  printf '%s: PID=%s log=%s\n' "${labels[-1]}" "$!" "$log"
done

failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    printf 'Completed: %s\n' "${labels[$i]}"
  else
    printf 'Failed: %s\n' "${labels[$i]}" >&2
    failed=1
  fi
done
trap - INT TERM
[[ "$failed" -eq 0 ]] || exit 1

for spec in "0 250" "250 500" "500 750" "750 1000"; do
  read -r start end <<<"$spec"
  shard="$RESULT_ROOT/shard_${start}_${end}"
  "your path" - "$shard/summary.json" "$start" "$end" <<'PY'
import json
import sys

path, start, end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
record = json.load(open(path, encoding="utf-8"))
assert record["status"] == "complete", record
assert record["start"] == start and record["end"] == end, record
assert record["count"] == end - start, record
assert record["extrapolation_mode"] == "adaptive", record
assert record["posterior_outer_iterations"] == 1, record
assert record["color_anchor_mode"] == "prior_chroma_lifted", record
assert record["formal_output"] == "direct_decode_D_Z_t0", record
assert record["save_raw_pt"] is False, record
PY
  for name in raw_decoded reconstructed reconstructed_unclipped_pt diagnostics; do
    count="$(find "$shard/$name" -maxdepth 1 -type f | wc -l)"
    [[ "$count" -eq 250 ]] || {
      printf 'Count mismatch in %s/%s: %s\n' "$shard" "$name" "$count" >&2
      exit 1
    }
  done
  [[ ! -e "$shard/raw_decoded_pt" ]] || {
    printf 'Formal shard unexpectedly saved raw PT: %s\n' "$shard" >&2
    exit 1
  }
done

RESULT_ROOT="$RESULT_ROOT" EXPECTED=1000 \
  "$SCRIPT_DIR/merge_colorization_shards.sh"
printf 'Colorization-C1-single complete: %s/combined\n' "$RESULT_ROOT"
