#!/usr/bin/env python3
"""Select and download the two FFHQ subsets used by the SD3.5 experiments."""

from __future__ import annotations

import argparse
import io
import json
import random
import tarfile
from collections import defaultdict
from pathlib import Path

import requests
from huggingface_hub import hf_hub_url
from PIL import Image


REPO_ID = "gaunernst/ffhq-1024-wds"
INDEX_START = 60_000
INDEX_STOP = 70_000


def sample_validation(seed: int, count: int) -> list[int]:
    return sorted(random.Random(seed).sample(range(INDEX_START, INDEX_STOP), count))


def sample_held_out(seed: int, count: int, excluded: set[int]) -> list[int]:
    available = [idx for idx in range(INDEX_START, INDEX_STOP) if idx not in excluded]
    return sorted(random.Random(seed).sample(available, count))


def member_index(name: str) -> int | None:
    stem = Path(name).stem
    return int(stem) if len(stem) == 5 and stem.isdigit() else None


def convert_member_to_png(fileobj, destination: Path) -> None:
    data = fileobj.read()
    with Image.open(io.BytesIO(data)) as image:
        image.convert("RGB").save(
            destination,
            format="PNG",
            compress_level=4,
        )


def extract_shard(shard_start: int, wanted: set[int], output_dir: Path) -> int:
    filename = f"{shard_start:05d}.tar"
    url = hf_hub_url(REPO_ID, filename, repo_type="dataset")
    found = 0

    print(f"streaming {filename}: requested={len(wanted)}", flush=True)
    with requests.get(url, stream=True, timeout=(30, 300)) as response:
        response.raise_for_status()
        response.raw.decode_content = True
        with tarfile.open(fileobj=response.raw, mode="r|*") as archive:
            for member in archive:
                idx = member_index(member.name)
                if idx is None or idx not in wanted:
                    continue

                destination = output_dir / f"{idx:05d}.png"
                if not destination.exists() or destination.stat().st_size == 0:
                    source = archive.extractfile(member)
                    if source is None:
                        continue
                    convert_member_to_png(source, destination)

                found += 1
                if found == len(wanted):
                    break
    return found


def write_subset_metadata(
    output_dir: Path,
    *,
    subset_name: str,
    seed: int,
    indices: list[int],
    excluded_subset: str | None = None,
) -> None:
    metadata: dict[str, object] = {
        "subset": subset_name,
        "seed": seed,
        "source_range": "60000-69999",
        "source_mirror": REPO_ID,
        "indices": indices,
    }
    if excluded_subset is not None:
        metadata["excluded_previous_subset"] = excluded_subset

    (output_dir / "selected_indices.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "selected_indices.txt").write_text(
        "\n".join(f"{idx:05d}" for idx in indices) + "\n",
        encoding="utf-8",
    )


def download_subset(output_dir: Path, indices: list[int]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_shard: dict[int, set[int]] = defaultdict(set)
    for idx in indices:
        by_shard[(idx // 1000) * 1000].add(idx)

    total_found = 0
    for shard_start in sorted(by_shard):
        total_found += extract_shard(shard_start, by_shard[shard_start], output_dir)

    images = sorted(output_dir.glob("*.png"))
    if len(images) != len(indices) or total_found != len(indices):
        raise RuntimeError(
            f"incomplete subset: images={len(images)}, extracted={total_found}, "
            f"expected={len(indices)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--validation-seed", type=int, default=20260705)
    parser.add_argument("--held-out-seed", type=int, default=20260706)
    parser.add_argument("--count-per-subset", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validation_name = (
        f"validation_{args.count_per_subset}_seed{args.validation_seed}"
    )
    held_out_name = f"test_{args.count_per_subset}_seed{args.held_out_seed}"
    validation_dir = args.output_root / validation_name
    held_out_dir = args.output_root / held_out_name

    validation = sample_validation(args.validation_seed, args.count_per_subset)
    held_out = sample_held_out(
        args.held_out_seed,
        args.count_per_subset,
        set(validation),
    )
    if set(validation) & set(held_out):
        raise AssertionError("validation and held-out subsets overlap")

    write_subset_metadata(
        validation_dir,
        subset_name="validation",
        seed=args.validation_seed,
        indices=validation,
    )
    write_subset_metadata(
        held_out_dir,
        subset_name="held_out",
        seed=args.held_out_seed,
        indices=held_out,
        excluded_subset=validation_name,
    )
    download_subset(validation_dir, validation)
    download_subset(held_out_dir, held_out)


if __name__ == "__main__":
    main()
