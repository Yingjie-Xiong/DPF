#!/usr/bin/env python3
"""Portable loader for the frozen FFHQ768 evaluation set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


EXPECTED_COUNT = 1000
EXPECTED_SIZE = (768, 768)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def list_formal_images(data_root: Path) -> list[Path]:
    images = sorted(data_root.glob("*.png"), key=lambda path: path.name)
    if len(images) != EXPECTED_COUNT:
        raise ValueError(f"expected {EXPECTED_COUNT} PNGs, got {len(images)}")
    return images


def load_image(path: Path, device: torch.device | str = "cpu") -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != EXPECTED_SIZE:
            raise ValueError(
                f"expected a frozen 768x768 image, got {image.size}: {path}"
            )
        array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("ffhq768_manifest.json"),
    )
    parser.add_argument("--verify-sha256", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = json.loads(args.manifest.read_text(encoding="utf-8"))["items"]
    images = list_formal_images(args.data_root)
    if [path.name for path in images] != [record["filename"] for record in records]:
        raise ValueError("dataset filenames/order do not match the formal manifest")

    selected = list(range(len(images))) if args.verify_all else [0, len(images) - 1]
    for index in selected:
        path = images[index]
        tensor = load_image(path)
        if tuple(tensor.shape) != (1, 3, 768, 768) or not torch.isfinite(tensor).all():
            raise ValueError(f"invalid tensor produced from {path}")
        if args.verify_sha256:
            actual = sha256_file(path)
            expected = records[index]["prepared_sha256"]
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch: {path}")

    print(
        f"verified {len(selected)}/{len(images)} FFHQ768 images; "
        f"formal order is lexicographic filename order"
    )


if __name__ == "__main__":
    main()
