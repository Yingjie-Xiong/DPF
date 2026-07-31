#!/usr/bin/env python3
"""Unified evaluator for the fixed SD3.5 inverse-problem benchmark.

Paired metrics intentionally match the historical DAPS evaluator:
  * piq.psnr(..., data_range=1.0)
  * piq.ssim(..., data_range=1.0)
  * piq.LPIPS(replace_pooling=True)

Distribution metrics intentionally match the historical DAPS fidelity scripts:
  * torch_fidelity.calculate_metrics
  * FID with the canonical Inception weights
  * fixed input ordering and RNG seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import piq
import torch
from torch.utils.data import DataLoader, Dataset
from torch_fidelity import calculate_metrics


DEFAULT_LIMIT = 1000
DEFAULT_PAIRED_BATCH_SIZE = 8
DEFAULT_FIDELITY_BATCH_SIZE = 64
DEFAULT_RNG_SEED = 42


def png_files(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".png")


def indexed_recon_files(path: Path, limit: int) -> list[Path]:
    files = png_files(path)
    by_index: dict[int, Path] = {}
    for file in files:
        try:
            index = int(file.stem)
        except ValueError as exc:
            raise RuntimeError(f"Reconstruction filename is not an integer index: {file}") from exc
        if index in by_index:
            raise RuntimeError(f"Duplicate reconstruction index {index} in {path}")
        by_index[index] = file
    expected = set(range(limit))
    actual = set(by_index)
    if actual != expected:
        missing = sorted(expected - actual)[:10]
        extra = sorted(actual - expected)[:10]
        raise RuntimeError(
            f"Expected exactly reconstruction indices 0..{limit - 1} in {path}; "
            f"missing={missing}, extra={extra}, count={len(files)}"
        )
    return [by_index[index] for index in range(limit)]


def load_rgb_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class PairedPngDataset(Dataset):
    def __init__(self, references: list[Path], reconstructions: list[Path]) -> None:
        if len(references) != len(reconstructions):
            raise ValueError("Reference and reconstruction counts differ")
        self.references = references
        self.reconstructions = reconstructions

    def __len__(self) -> int:
        return len(self.references)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        reference = load_rgb_tensor(self.references[index])
        reconstruction = load_rgb_tensor(self.reconstructions[index])
        if reference.shape != reconstruction.shape:
            raise RuntimeError(
                f"Shape mismatch at index {index}: reference={tuple(reference.shape)}, "
                f"reconstruction={tuple(reconstruction.shape)}"
            )
        return reference, reconstruction, index


@dataclass(frozen=True)
class TaskSpec:
    name: str
    recon_dir: Path
    seed_manifest: Path | None


def load_experiment_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"experiment_id", "reference_dir", "output_dir", "tasks"}
    missing = required - set(payload)
    if missing:
        raise RuntimeError(f"Manifest {path} is missing keys: {sorted(missing)}")
    return payload


def parse_task(payload: dict[str, Any], task_name: str) -> TaskSpec:
    tasks = payload["tasks"]
    if task_name not in tasks:
        raise RuntimeError(f"Unknown task {task_name!r}; choices={sorted(tasks)}")
    spec = tasks[task_name]
    seed_manifest = spec.get("seed_manifest")
    return TaskSpec(
        name=task_name,
        recon_dir=Path(spec["recon_dir"]),
        seed_manifest=Path(seed_manifest) if seed_manifest else None,
    )


def validate_seed_manifest(seed_manifest: Path, references: list[Path], reconstructions: list[Path]) -> None:
    rows = [json.loads(line) for line in seed_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != len(references):
        raise RuntimeError(f"Expected {len(references)} rows in {seed_manifest}, found {len(rows)}")
    for index, row in enumerate(rows):
        if int(row["output_index"]) != index:
            raise RuntimeError(f"Bad output_index at row {index} in {seed_manifest}")
        if Path(row["source_image"]).resolve() != references[index].resolve():
            raise RuntimeError(
                f"Reference mismatch at index {index}: manifest={row['source_image']} "
                f"expected={references[index]}"
            )
        if int(reconstructions[index].stem) != index:
            raise RuntimeError(f"Reconstruction mismatch at index {index}: {reconstructions[index]}")


def finite_or_string(value: Any) -> float | str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return number if math.isfinite(number) else str(number)


def summary_stats(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std_population": float(array.std(ddof=0)),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
        "count": int(array.size),
    }


def compute_paired_metrics(
    references: list[Path],
    reconstructions: list[Path],
    device: torch.device,
    batch_size: int,
    workers: int,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    dataset = PairedPngDataset(references, reconstructions)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    lpips_metric = piq.LPIPS(replace_pooling=True, reduction="none").to(device).eval()
    values: dict[str, list[float]] = {"psnr": [], "ssim": [], "lpips": []}
    rows: list[dict[str, Any]] = []

    with torch.inference_mode():
        for reference, reconstruction, indices in loader:
            reference = reference.to(device, non_blocking=True)
            reconstruction = reconstruction.to(device, non_blocking=True)
            psnr_values = piq.psnr(reference, reconstruction, data_range=1.0, reduction="none").reshape(-1)
            ssim_values = piq.ssim(reference, reconstruction, data_range=1.0, reduction="none").reshape(-1)
            lpips_values = lpips_metric(reference, reconstruction).reshape(reference.shape[0], -1).mean(dim=1)
            batch_metrics = {
                "psnr": psnr_values.detach().cpu().double().tolist(),
                "ssim": ssim_values.detach().cpu().double().tolist(),
                "lpips": lpips_values.detach().cpu().double().tolist(),
            }
            for name in values:
                values[name].extend(batch_metrics[name])
            for offset, index in enumerate(indices.tolist()):
                rows.append(
                    {
                        "index": index,
                        "reference": str(references[index]),
                        "reconstruction": str(reconstructions[index]),
                        "psnr": batch_metrics["psnr"][offset],
                        "ssim": batch_metrics["ssim"][offset],
                        "lpips": batch_metrics["lpips"][offset],
                    }
                )
    return {name: summary_stats(metric_values) for name, metric_values in values.items()}, rows


def compute_distribution_metrics(
    task: TaskSpec,
    reference_dir: Path,
    output_dir: Path,
    experiment_id: str,
    limit: int,
    batch_size: int,
    rng_seed: int,
) -> dict[str, float | str]:
    cache_root = output_dir / "torch_fidelity_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    metrics = calculate_metrics(
        input1=str(task.recon_dir),
        input2=str(reference_dir),
        cuda=torch.cuda.is_available(),
        isc=False,
        fid=True,
        kid=False,
        batch_size=batch_size,
        rng_seed=rng_seed,
        samples_shuffle=False,
        samples_find_deep=False,
        cache=True,
        cache_root=str(cache_root),
        input1_cache_name=f"{experiment_id}_{task.name}_{limit}_png",
        input2_cache_name=f"ffhq768_fixed_reference_{limit}_png",
        verbose=True,
    )
    return {key: finite_or_string(value) for key, value in metrics.items()}


def software_versions() -> dict[str, str]:
    import PIL
    import torch_fidelity

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "piq": piq.__version__,
        "torch_fidelity": torch_fidelity.__version__,
        "pillow": PIL.__version__,
        "numpy": np.__version__,
    }


def write_task_outputs(
    task_dir: Path,
    task: TaskSpec,
    reference_dir: Path,
    paired: dict[str, dict[str, float]],
    per_image: list[dict[str, Any]],
    distribution: dict[str, float | str],
    settings: dict[str, Any],
) -> None:
    task_dir.mkdir(parents=True, exist_ok=True)
    with (task_dir / "per_image_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "reference", "reconstruction", "psnr", "ssim", "lpips"])
        writer.writeheader()
        writer.writerows(per_image)
    payload = {
        "task": task.name,
        "reference_dir": str(reference_dir),
        "recon_dir": str(task.recon_dir),
        "seed_manifest": str(task.seed_manifest) if task.seed_manifest else None,
        "paired": paired,
        "distribution": distribution,
        "settings": settings,
        "versions": software_versions(),
    }
    (task_dir / "metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (task_dir / "metrics.md").open("w", encoding="utf-8") as handle:
        handle.write(f"# {task.name}\n\n")
        handle.write("| Metric | Value |\n|---|---:|\n")
        handle.write(f"| PSNR mean | {paired['psnr']['mean']:.6f} |\n")
        handle.write(f"| SSIM mean | {paired['ssim']['mean']:.6f} |\n")
        handle.write(f"| LPIPS mean | {paired['lpips']['mean']:.6f} |\n")
        handle.write(f"| FID | {float(distribution['frechet_inception_distance']):.6f} |\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--paired-batch-size", type=int, default=DEFAULT_PAIRED_BATCH_SIZE)
    parser.add_argument("--fidelity-batch-size", type=int, default=DEFAULT_FIDELITY_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rng-seed", type=int, default=DEFAULT_RNG_SEED)
    args = parser.parse_args()

    payload = load_experiment_manifest(args.manifest)
    task = parse_task(payload, args.task)
    reference_dir = Path(payload["reference_dir"])
    output_root = Path(payload["output_dir"])
    limit = args.limit or int(payload.get("limit", DEFAULT_LIMIT))
    references = png_files(reference_dir)
    if len(references) != limit:
        raise RuntimeError(f"Expected exactly {limit} PNG references in {reference_dir}, found {len(references)}")
    reconstructions = indexed_recon_files(task.recon_dir, limit)
    if task.seed_manifest:
        validate_seed_manifest(task.seed_manifest, references, reconstructions)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(args.rng_seed)
    np.random.seed(args.rng_seed)

    print(f"task={task.name} references={len(references)} reconstructions={len(reconstructions)} device={device}", flush=True)
    paired, per_image = compute_paired_metrics(
        references,
        reconstructions,
        device=device,
        batch_size=args.paired_batch_size,
        workers=args.workers,
    )
    print(f"task={task.name} paired={json.dumps(paired, sort_keys=True)}", flush=True)
    distribution = compute_distribution_metrics(
        task,
        reference_dir=reference_dir,
        output_dir=output_root / task.name,
        experiment_id=str(payload["experiment_id"]),
        limit=limit,
        batch_size=args.fidelity_batch_size,
        rng_seed=args.rng_seed,
    )
    print(f"task={task.name} distribution={json.dumps(distribution, sort_keys=True)}", flush=True)
    settings = {
        "image_domain": "RGB PNG decoded to float32 [0,1] without crop or resize",
        "pairing": "integer reconstruction index matched to lexicographically sorted fixed FFHQ768 PNG",
        "psnr": "piq.psnr(data_range=1.0, reduction='none')",
        "ssim": "piq.ssim(data_range=1.0, reduction='none')",
        "lpips": "piq.LPIPS(replace_pooling=True, reduction='none')",
        "distribution": "torch_fidelity.calculate_metrics(isc=False,fid=True,kid=False)",
        "paired_batch_size": args.paired_batch_size,
        "fidelity_batch_size": args.fidelity_batch_size,
        "rng_seed": args.rng_seed,
        "samples_shuffle": False,
        "samples_find_deep": False,
        "limit": limit,
    }
    write_task_outputs(output_root / task.name, task, reference_dir, paired, per_image, distribution, settings)
    print(f"task={task.name} output={output_root / task.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
