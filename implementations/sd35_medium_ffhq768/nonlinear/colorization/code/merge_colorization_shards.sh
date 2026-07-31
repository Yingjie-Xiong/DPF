#!/usr/bin/env bash
set -euo pipefail

RESULT_ROOT="${RESULT_ROOT:?set RESULT_ROOT}"
EXPECTED="${EXPECTED:-1000}"
COMBINED="$RESULT_ROOT/combined"
NAMES=(raw_decoded reconstructed reconstructed_unclipped_pt diagnostics)

mkdir -p "$COMBINED"
for name in "${NAMES[@]}"; do
  mkdir -p "$COMBINED/$name"
done

for spec in "0 250" "250 500" "500 750" "750 1000"; do
  read -r start end <<<"$spec"
  shard="$RESULT_ROOT/shard_${start}_${end}"
  for name in "${NAMES[@]}"; do
    find "$shard/$name" -maxdepth 1 -type f -exec ln -f {} "$COMBINED/$name/" \;
  done
done

for name in "${NAMES[@]}"; do
  count="$(find "$COMBINED/$name" -maxdepth 1 -type f | wc -l)"
  [[ "$count" -eq "$EXPECTED" ]] || {
    printf 'Combined count mismatch in %s: %s (expected %s)\n' "$name" "$count" "$EXPECTED" >&2
    exit 1
  }
done

"your path" - "$RESULT_ROOT" "$COMBINED/summary.json" <<'PY'
import json
import sys
from pathlib import Path

root, output = Path(sys.argv[1]), Path(sys.argv[2])
records = []
for start, end in ((0, 250), (250, 500), (500, 750), (750, 1000)):
    summary = json.loads((root / f"shard_{start}_{end}" / "summary.json").read_text())
    records.extend(summary["records"])
records.sort(key=lambda row: row["image_index"])
assert [row["image_index"] for row in records] == list(range(1000))
output.write_text(json.dumps({
    "status": "complete",
    "method": "Colorization-C1-single",
    "count": len(records),
    "records": records,
}, indent=2), encoding="utf-8")
PY

cp -f "$RESULT_ROOT/shard_0_250/config.json" "$COMBINED/config.json"
