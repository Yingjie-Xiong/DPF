#!/usr/bin/env bash
set -euo pipefail

# Compatibility verifier. Formal outputs stay in their non-overlapping shard
# directories, so no second 1000-image copy is created.
RESULT_ROOT="${RESULT_ROOT:-your path}"
EXPECTED_PER_SHARD="${EXPECTED_PER_SHARD:-250}"

declare -a shards=(
  "$RESULT_ROOT/shard_0000_0250"
  "$RESULT_ROOT/shard_0250_0500"
  "$RESULT_ROOT/shard_0500_0750"
  "$RESULT_ROOT/shard_0750_1000"
)

for shard in "${shards[@]}"; do
  [[ -f "$shard/summary.json" ]] || {
    echo "Incomplete shard: missing $shard/summary.json" >&2
    exit 1
  }
  for name in raw_decoded reconstructed diagnostics; do
    [[ -d "$shard/$name" ]] || {
      echo "Incomplete shard: missing $shard/$name" >&2
      exit 1
    }
    count="$(find "$shard/$name" -maxdepth 1 -type f | wc -l)"
    [[ "$count" -eq "$EXPECTED_PER_SHARD" ]] || {
      echo "Count mismatch for $shard/$name: expected $EXPECTED_PER_SHARD, found $count" >&2
      exit 1
    }
  done
done

echo "All ND-C0 shard outputs verified in place under: $RESULT_ROOT"
echo "No duplicate combined directories were created."
