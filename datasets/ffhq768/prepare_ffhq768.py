#!/usr/bin/env python3
"""Create the exact 1,000-image FFHQ768 set used by the SD3.5 experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


VALIDATION_DIR = "validation_500_seed20260705"
HELD_OUT_DIR = "test_500_seed20260706"
EXPECTED_PER_SUBSET = 500
OUTPUT_SIZE = (768, 768)


def read_indices(directory: Path) -> list[int]:
    metadata_path = directory / "selected_indices.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    indices = [int(value) for value in metadata["indices"]]
    if len(indices) != EXPECTED_PER_SUBSET or len(set(indices)) != len(indices):
        raise ValueError(f"invalid index manifest: {metadata_path}")
    return indices


def resize_one(source: Path, destination: Path) -> None:
    with Image.open(source) as image:
        if image.size != (1024, 1024):
            raise ValueError(f"expected 1024x1024 source, got {image.size}: {source}")
        resized = image.convert("RGB").resize(
            OUTPUT_SIZE,
            resample=Image.Resampling.LANCZOS,
        )
        resized.save(destination, format="PNG", compress_level=4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validation_dir = args.source_root / VALIDATION_DIR
    held_out_dir = args.source_root / HELD_OUT_DIR
    subsets = [
        (VALIDATION_DIR, validation_dir, read_indices(validation_dir)),
        (HELD_OUT_DIR, held_out_dir, read_indices(held_out_dir)),
    ]

    validation_set = set(subsets[0][2])
    held_out_set = set(subsets[1][2])
    if validation_set & held_out_set:
        raise ValueError("the two FFHQ subsets overlap")
    if len(validation_set | held_out_set) != 1000:
        raise ValueError("expected exactly 1,000 distinct FFHQ indices")

    args.output_root.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, object]] = []
    for subset_name, source_dir, indices in subsets:
        for idx in indices:
            filename = f"{idx:05d}.png"
            source = source_dir / filename
            destination = args.output_root / filename
            if not source.is_file():
                raise FileNotFoundError(source)
            if args.overwrite or not destination.exists():
                resize_one(source, destination)
            with Image.open(destination) as image:
                if image.mode != "RGB" or image.size != OUTPUT_SIZE:
                    raise ValueError(f"invalid prepared image: {destination}")
            items.append(
                {
                    "filename": filename,
                    "subset": subset_name,
                    "source": f"your path/FFHQ/{subset_name}/{filename}",
                    "size": list(OUTPUT_SIZE),
                }
            )

    output_images = sorted(args.output_root.glob("*.png"))
    if len(output_images) != 1000:
        raise RuntimeError(f"expected 1,000 output PNGs, got {len(output_images)}")

    manifest = {
        "count": 1000,
        "resize": (
            "PIL Image.Resampling.LANCZOS 1024x1024 -> 768x768; "
            "RGB PNG compress_level=4"
        ),
        "items": items,
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
