#!/usr/bin/env bash
set -euo pipefail

RESULT_ROOT="${RESULT_ROOT:?set RESULT_ROOT}"
EXPECTED="${EXPECTED:-1000}"
COMBINED="$RESULT_ROOT/combined"
shards=(
  "$RESULT_ROOT/shard_0_250"
  "$RESULT_ROOT/shard_250_500"
  "$RESULT_ROOT/shard_500_750"
  "$RESULT_ROOT/shard_750_1000"
)

for shard in "${shards[@]}"; do
  [[ -f "$shard/summary.json" ]] || {
    printf 'Incomplete HDR shard: %s\n' "$shard" >&2
    exit 1
  }
done

for name in raw_decoded reconstructed reconstructed_pt diagnostics; do
  target="$COMBINED/$name"
  mkdir -p "$target"
  for shard in "${shards[@]}"; do
    source="$shard/$name"
    count="$(find "$source" -maxdepth 1 -type f | wc -l)"
    [[ "$count" -eq 250 ]] || {
      printf 'Shard count mismatch for %s: %s\n' "$source" "$count" >&2
      exit 1
    }
    while IFS= read -r -d '' file; do
      ln -f "$file" "$target/$(basename "$file")"
    done < <(find "$source" -maxdepth 1 -type f -print0)
  done
  count="$(find "$target" -maxdepth 1 -type f | wc -l)"
  [[ "$count" -eq "$EXPECTED" ]] || {
    printf 'Combined count mismatch for %s: %s\n' "$name" "$count" >&2
    exit 1
  }
done

cp "${shards[0]}/config.json" "$COMBINED/config.json"
printf 'Hard-linked HDR outputs under %s\n' "$COMBINED"
