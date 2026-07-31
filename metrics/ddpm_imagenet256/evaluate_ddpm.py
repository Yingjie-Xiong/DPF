#!/usr/bin/env python3
"""Evaluate the fixed DDPM / ImageNet-256 inverse-problem benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import piq
import torch
from torch.utils.data import DataLoader, Dataset
from torch_fidelity import calculate_metrics
from torchvision import transforms


DEFAULT_LIMIT = 1000
DEFAULT_PAIRED_BATCH_SIZE = 16
DEFAULT_FIDELITY_BATCH_SIZE = 64
DEFAULT_RNG_SEED = 42


def image_transform():
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def load_tensor(path: Path) -> torch.Tensor:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, torch.Tensor):
        raise RuntimeError(f"Expected a tensor in {path}, found {type(value).__name__}")
    value = value.detach().cpu().float()
    if value.ndim == 4:
        if value.shape[0] != 1:
            raise RuntimeError(f"Expected a singleton batch in {path}, got {tuple(value.shape)}")
        value = value[0]
    if value.shape != (3, 256, 256):
        raise RuntimeError(f"Expected [3,256,256] in {path}, got {tuple(value.shape)}")
    if not torch.isfinite(value).all():
        raise RuntimeError(f"Non-finite reconstruction tensor: {path}")
    return value


def tensor_to_uint8_image(tensor: torch.Tensor) -> Image.Image:
    tensor = ((tensor.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    array = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def normalized_01(tensor: torch.Tensor) -> torch.Tensor:
    return (tensor * 0.5 + 0.5).clip(0.0, 1.0)


@dataclass(frozen=True)
class ImageRecord:
    index: int
    image_id: str
    source_path: Path


@dataclass(frozen=True)
class TaskSpec:
    name: str
    tensor_dir: Path
    png_dir: Path
    tensor_pattern: str

    def tensor_path(self, image_id: str) -> Path:
        return self.tensor_dir / self.tensor_pattern.format(image_id=image_id)

    def png_path(self, image_id: str) -> Path:
        return self.png_dir / f"{image_id}.png"


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "experiment_id",
        "imagenet_root",
        "imagenet_manifest",
        "output_dir",
        "tasks",
    }
    missing = required - set(payload)
    if missing:
        raise RuntimeError(f"Manifest {path} is missing keys: {sorted(missing)}")
    return payload


def load_image_records(
    imagenet_root: Path,
    manifest_path: Path,
    limit: int,
) -> list[ImageRecord]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_records = payload["records"]
    if len(source_records) != limit:
        raise RuntimeError(
            f"Expected exactly {limit} records in {manifest_path}, found {len(source_records)}"
        )
    records = []
    for expected_index, record in enumerate(source_records):
        index = int(record["idx"])
        if index != expected_index:
            raise RuntimeError(
                f"Non-contiguous ImageNet manifest index: expected {expected_index}, got {index}"
            )
        image_id = str(record["image_id"])
        if image_id != f"{expected_index:05d}":
            raise RuntimeError(
                f"Unexpected image_id at index {expected_index}: {image_id}"
            )
        source_path = imagenet_root / record["relative_path"]
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        records.append(ImageRecord(index, image_id, source_path))
    return records


def parse_task(payload: dict[str, Any], task_name: str) -> TaskSpec:
    tasks = payload["tasks"]
    if task_name not in tasks:
        raise RuntimeError(f"Unknown task {task_name!r}; choices={sorted(tasks)}")
    spec = tasks[task_name]
    return TaskSpec(
        name=task_name,
        tensor_dir=Path(spec["recon_tensor_dir"]),
        png_dir=Path(spec["recon_png_dir"]),
        tensor_pattern=spec.get("tensor_pattern", "{image_id}.pt"),
    )


def validate_task_files(task: TaskSpec, records: list[ImageRecord]) -> None:
    expected_tensors = {task.tensor_path(record.image_id).resolve() for record in records}
    expected_pngs = {task.png_path(record.image_id).resolve() for record in records}
    actual_tensors = {path.resolve() for path in task.tensor_dir.glob("*.pt")}
    actual_pngs = {path.resolve() for path in task.png_dir.glob("*.png")}
    if actual_tensors != expected_tensors:
        missing = sorted(str(path) for path in expected_tensors - actual_tensors)[:10]
        extra = sorted(str(path) for path in actual_tensors - expected_tensors)[:10]
        raise RuntimeError(
            f"Tensor set mismatch for {task.name}: missing={missing}, extra={extra}, "
            f"count={len(actual_tensors)}"
        )
    if actual_pngs != expected_pngs:
        missing = sorted(str(path) for path in expected_pngs - actual_pngs)[:10]
        extra = sorted(str(path) for path in actual_pngs - expected_pngs)[:10]
        raise RuntimeError(
            f"PNG set mismatch for {task.name}: missing={missing}, extra={extra}, "
            f"count={len(actual_pngs)}"
        )


class PairedTensorDataset(Dataset):
    def __init__(self, records: list[ImageRecord], task: TaskSpec) -> None:
        self.records = records
        self.task = task
        self.transform = image_transform()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        record = self.records[index]
        with Image.open(record.source_path) as image:
            reference = self.transform(image.convert("RGB"))
        reconstruction = load_tensor(self.task.tensor_path(record.image_id))
        return reference, reconstruction, index


def summary_stats(values: list[float]) -> dict[str, float | int]:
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
    records: list[ImageRecord],
    task: TaskSpec,
    device: torch.device,
    batch_size: int,
    workers: int,
) -> tuple[dict[str, dict[str, float | int]], list[dict[str, Any]]]:
    loader = DataLoader(
        PairedTensorDataset(records, task),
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
            reference = normalized_01(reference.to(device, non_blocking=True))
            reconstruction = normalized_01(reconstruction.to(device, non_blocking=True))
            psnr_values = piq.psnr(
                reference, reconstruction, data_range=1.0, reduction="none"
            ).reshape(-1)
            ssim_values = piq.ssim(
                reference, reconstruction, data_range=1.0, reduction="none"
            ).reshape(-1)
            lpips_values = lpips_metric(reference, reconstruction).reshape(
                reference.shape[0], -1
            ).mean(dim=1)
            batch_metrics = {
                "psnr": psnr_values.detach().cpu().double().tolist(),
                "ssim": ssim_values.detach().cpu().double().tolist(),
                "lpips": lpips_values.detach().cpu().double().tolist(),
            }
            for name in values:
                values[name].extend(batch_metrics[name])
            for offset, index in enumerate(indices.tolist()):
                record = records[index]
                rows.append(
                    {
                        "index": index,
                        "image_id": record.image_id,
                        "reference": str(record.source_path),
                        "reconstruction_tensor": str(task.tensor_path(record.image_id)),
                        "psnr": batch_metrics["psnr"][offset],
                        "ssim": batch_metrics["ssim"][offset],
                        "lpips": batch_metrics["lpips"][offset],
                    }
                )
    return {name: summary_stats(metric_values) for name, metric_values in values.items()}, rows


def prepare_reference_pngs(records: list[ImageRecord], reference_dir: Path) -> None:
    reference_dir.mkdir(parents=True, exist_ok=True)
    transform = image_transform()
    expected = {reference_dir / f"{record.image_id}.png" for record in records}
    actual = set(reference_dir.glob("*.png"))
    if actual == expected:
        return
    for path in actual:
        path.unlink()
    for record in records:
        with Image.open(record.source_path) as image:
            reference = transform(image.convert("RGB"))
        tensor_to_uint8_image(reference).save(reference_dir / f"{record.image_id}.png")


def finite_or_string(value: Any) -> float | str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return number if math.isfinite(number) else str(number)


def compute_fid(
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
        input1=str(task.png_dir),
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
        input2_cache_name=f"imagenet256_fixed_reference_{limit}_png",
        verbose=True,
    )
    return {key: finite_or_string(value) for key, value in metrics.items()}


def software_versions() -> dict[str, str]:
    import PIL
    import torch_fidelity
    import torchvision

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "piq": piq.__version__,
        "torch_fidelity": torch_fidelity.__version__,
        "pillow": PIL.__version__,
        "numpy": np.__version__,
    }


def write_outputs(
    task_dir: Path,
    task: TaskSpec,
    paired: dict[str, dict[str, float | int]],
    per_image: list[dict[str, Any]],
    fid: dict[str, float | str],
    settings: dict[str, Any],
) -> None:
    task_dir.mkdir(parents=True, exist_ok=True)
    with (task_dir / "per_image_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_image[0]))
        writer.writeheader()
        writer.writerows(per_image)
    payload = {
        "task": task.name,
        "recon_tensor_dir": str(task.tensor_dir),
        "recon_png_dir": str(task.png_dir),
        "paired": paired,
        "distribution": fid,
        "settings": settings,
        "versions": software_versions(),
    }
    (task_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (task_dir / "metrics.md").open("w", encoding="utf-8") as handle:
        handle.write(f"# {task.name}\n\n")
        handle.write("| Metric | Value |\n|---|---:|\n")
        handle.write(f"| PSNR mean | {float(paired['psnr']['mean']):.6f} |\n")
        handle.write(f"| SSIM mean | {float(paired['ssim']['mean']):.6f} |\n")
        handle.write(f"| LPIPS mean | {float(paired['lpips']['mean']):.6f} |\n")
        handle.write(f"| FID | {float(fid['frechet_inception_distance']):.6f} |\n")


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

    payload = load_manifest(args.manifest)
    limit = args.limit or int(payload.get("limit", DEFAULT_LIMIT))
    task = parse_task(payload, args.task)
    records = load_image_records(
        Path(payload["imagenet_root"]),
        Path(payload["imagenet_manifest"]),
        limit,
    )
    validate_task_files(task, records)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(args.rng_seed)
    np.random.seed(args.rng_seed)

    paired, per_image = compute_paired_metrics(
        records,
        task,
        device=device,
        batch_size=args.paired_batch_size,
        workers=args.workers,
    )
    output_root = Path(payload["output_dir"])
    reference_dir = output_root / "_reference_imagenet256"
    prepare_reference_pngs(records, reference_dir)
    fid = compute_fid(
        task,
        reference_dir,
        output_root / task.name,
        str(payload["experiment_id"]),
        limit,
        args.fidelity_batch_size,
        args.rng_seed,
    )
    settings = {
        "paired_domain": "float reconstruction tensors in [-1,1], mapped and clipped to [0,1]",
        "reference_preprocess": "RGB, Resize(256), CenterCrop(256), ToTensor, Normalize(0.5,0.5)",
        "pairing": "five-digit image_id from the fixed 1,000-image ImageNet manifest",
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
    write_outputs(output_root / task.name, task, paired, per_image, fid, settings)
    print(f"task={task.name} paired={json.dumps(paired, sort_keys=True)}")
    print(f"task={task.name} fid={json.dumps(fid, sort_keys=True)}")
    print(f"task={task.name} output={output_root / task.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
