#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-your path}"
VARIANT="${VARIANT:-hdr_d}"
RESULT_ROOT="${RESULT_ROOT:?set RESULT_ROOT}"

[[ "${CONFIRM_FULL:-}" == "YES" ]] || {
  printf 'Full %s run is locked. Set CONFIRM_FULL=YES.\n' "$VARIANT" >&2
  exit 2
}
[[ "$VARIANT" == "hdr_d" ]] || {
  printf 'Only the frozen HDR-D configuration is supported\n' >&2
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
  env CUDA_VISIBLE_DEVICES="$gpu" CODE_ROOT="$CODE_ROOT" RESUME=1 SAVE_RAW_PT=0 \
    "$CODE_ROOT/run_hdr_range.sh" "$VARIANT" "$start" "$end" cuda:0 "$shard" \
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
  "your path" - "$shard/summary.json" "$start" "$end" "$VARIANT" <<'PY'
import json
import sys

path, start, end, variant = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
record = json.load(open(path, encoding="utf-8"))
assert variant == "hdr_d", variant
assert record["status"] == "complete", record
assert record["start"] == start and record["end"] == end, record
assert record["count"] == end - start, record
assert record["extrapolation_mode"] == "adaptive", record
PY
  for name in raw_decoded reconstructed reconstructed_pt diagnostics; do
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
  "$CODE_ROOT/merge_hdr_shards.sh"
printf '%s complete: %s/combined\n' "$VARIANT" "$RESULT_ROOT"
