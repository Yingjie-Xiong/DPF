#!/usr/bin/env python3
"""Build an integrity manifest for the exact FFHQ768 evaluation subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


SUBSETS = (
    "validation_500_seed20260705",
    "test_500_seed20260706",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subset_by_filename: dict[str, str] = {}
    source_by_filename: dict[str, Path] = {}

    for subset in SUBSETS:
        subset_dir = args.source_root / subset
        metadata = json.loads(
            (subset_dir / "selected_indices.json").read_text(encoding="utf-8")
        )
        for idx in metadata["indices"]:
            filename = f"{int(idx):05d}.png"
            if filename in subset_by_filename:
                raise ValueError(f"duplicate FFHQ index: {filename}")
            subset_by_filename[filename] = subset
            source_by_filename[filename] = subset_dir / filename

    prepared = sorted(args.prepared_root.glob("*.png"), key=lambda path: path.name)
    if len(prepared) != 1000 or set(path.name for path in prepared) != set(
        subset_by_filename
    ):
        raise ValueError("prepared FFHQ768 directory does not match selected indices")

    records: list[dict[str, object]] = []
    for experiment_index, prepared_path in enumerate(prepared):
        filename = prepared_path.name
        source_path = source_by_filename[filename]
        with Image.open(source_path) as source_image:
            source_size = list(source_image.size)
            source_mode = source_image.mode
        with Image.open(prepared_path) as prepared_image:
            prepared_size = list(prepared_image.size)
            prepared_mode = prepared_image.mode
        if source_size != [1024, 1024] or prepared_size != [768, 768]:
            raise ValueError(f"unexpected image size for {filename}")

        subset = subset_by_filename[filename]
        records.append(
            {
                "experiment_index": experiment_index,
                "filename": filename,
                "ffhq_index": int(prepared_path.stem),
                "subset": subset,
                "source_relative_path": f"{subset}/{filename}",
                "source_size": source_size,
                "source_mode": source_mode,
                "source_bytes": source_path.stat().st_size,
                "source_sha256": sha256_file(source_path),
                "prepared_size": prepared_size,
                "prepared_mode": prepared_mode,
                "prepared_bytes": prepared_path.stat().st_size,
                "prepared_sha256": sha256_file(prepared_path),
            }
        )

    output = {
        "dataset": "FFHQ",
        "count": 1000,
        "formal_order": "lexicographic filename order",
        "source_index_range": [60000, 69999],
        "selection": {
            "validation": {
                "count": 500,
                "seed": 20260705,
                "rule": "sorted(random.Random(seed).sample(range(60000, 70000), 500))",
            },
            "held_out": {
                "count": 500,
                "seed": 20260706,
                "rule": (
                    "exclude validation indices, then sorted(random.Random(seed)."
                    "sample(remaining_indices, 500))"
                ),
            },
        },
        "preprocessing": {
            "decode": "PIL Image.open(...).convert('RGB')",
            "resize": "PIL Image.Resampling.LANCZOS",
            "source_size": [1024, 1024],
            "output_size": [768, 768],
            "output": "PNG, compress_level=4",
            "tensor": "float32 RGB, x / 127.5 - 1.0, BCHW",
        },
        "items": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
