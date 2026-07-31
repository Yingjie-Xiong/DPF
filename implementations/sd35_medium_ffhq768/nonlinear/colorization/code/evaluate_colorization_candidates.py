#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import piq
import torch

PUBLIC_OPERATOR_ROOT = Path("your path")
if str(PUBLIC_OPERATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(PUBLIC_OPERATOR_ROOT))

from fixed_sd35_operators import load_operator_and_measurement  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fixed colorization candidates")
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="LABEL=/absolute/path/to/PNG/directory",
    )
    parser.add_argument("--data_root", default="your path")
    parser.add_argument("--degraded_root", default="your path")
    parser.add_argument("--dataset", default="FFHQ768")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None, help="exclusive")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def color_metrics(reference: torch.Tensor, estimate: torch.Tensor) -> dict[str, float]:
    from skimage.color import rgb2hsv, rgb2lab

    reference_array = reference[0].detach().cpu().permute(1, 2, 0).numpy()
    estimate_array = estimate[0].detach().cpu().permute(1, 2, 0).numpy()
    reference_lab = rgb2lab(reference_array)
    estimate_lab = rgb2lab(estimate_array)
    difference = estimate_lab - reference_lab
    reference_chroma = np.linalg.norm(reference_lab[..., 1:3], axis=-1)
    estimate_chroma = np.linalg.norm(estimate_lab[..., 1:3], axis=-1)
    return {
        "delta_e76": float(np.linalg.norm(difference, axis=-1).mean()),
        "ab_error": float(np.linalg.norm(difference[..., 1:3], axis=-1).mean()),
        "mean_lab_chroma": float(estimate_chroma.mean()),
        "reference_mean_lab_chroma": float(reference_chroma.mean()),
        "lab_chroma_ratio": float(
            estimate_chroma.mean() / max(float(reference_chroma.mean()), 1.0e-12)
        ),
        "mean_hsv_saturation": float(rgb2hsv(estimate_array)[..., 1].mean()),
        "reference_mean_hsv_saturation": float(
            rgb2hsv(reference_array)[..., 1].mean()
        ),
    }


def main() -> None:
    args = parse_args()
    candidates: dict[str, Path] = {}
    for item in args.candidate:
        label, separator, directory = item.partition("=")
        if not separator or not label or label in candidates:
            raise ValueError(f"invalid candidate: {item}")
        candidates[label] = Path(directory)

    references = sorted(Path(args.data_root).glob("*.png"))
    index_by_name = {path.name: index for index, path in enumerate(references)}
    selected_names = {path.name for path in references[args.start : args.end]}
    name_sets = [
        set(path.name for path in directory.glob("*.png")) & selected_names
        for directory in candidates.values()
    ]
    common_names = set.intersection(*name_sets)
    if not common_names or any(names != common_names for names in name_sets):
        raise ValueError("candidate PNG sets are empty or differ")
    names = sorted(common_names, key=index_by_name.__getitem__)

    device = torch.device(args.device)
    lpips_metric = piq.LPIPS(replace_pooling=True, reduction="none").to(device).eval()
    records: dict[str, list[dict[str, Any]]] = {label: [] for label in candidates}
    with torch.inference_mode():
        for name in names:
            image_index = index_by_name[name]
            reference = load_image(Path(args.data_root) / name, device)
            operator, measurement, record = load_operator_and_measurement(
                "colorization",
                dataset=args.dataset,
                index=image_index,
                degraded_root=args.degraded_root,
                device=device,
            )
            if record.source_name != name:
                raise RuntimeError(f"operator/image mismatch: {record.source_name} != {name}")
            reference_chroma = reference - reference.mean(dim=1, keepdim=True)
            for label, directory in candidates.items():
                estimate = load_image(directory / name, device)
                psnr = float(piq.psnr(reference, estimate, data_range=1.0).cpu())
                ssim = float(piq.ssim(reference, estimate, data_range=1.0).cpu())
                lpips = float(lpips_metric(reference, estimate).reshape(-1).mean().cpu())
                color = color_metrics(reference, estimate)
                estimate_chroma = estimate - estimate.mean(dim=1, keepdim=True)
                chroma_rmse = float(
                    (estimate_chroma - reference_chroma).square().mean().sqrt().cpu()
                )
                predicted_chroma_rms = float(
                    estimate_chroma.square().mean().sqrt().cpu()
                )
                estimate_signed = estimate * 2.0 - 1.0
                measurement_rms = float(
                    (operator.A(estimate_signed) - measurement)
                    .square()
                    .mean()
                    .sqrt()
                    .cpu()
                )
                records[label].append(
                    {
                        "name": name,
                        "image_index": image_index,
                        "psnr": psnr,
                        "ssim": ssim,
                        "lpips": lpips,
                        **color,
                        "chroma_rmse": chroma_rmse,
                        "predicted_chroma_rms": predicted_chroma_rms,
                        "png_measurement_rms": measurement_rms,
                    }
                )

    metrics = (
        "psnr",
        "ssim",
        "lpips",
        "delta_e76",
        "ab_error",
        "mean_lab_chroma",
        "reference_mean_lab_chroma",
        "lab_chroma_ratio",
        "mean_hsv_saturation",
        "reference_mean_hsv_saturation",
        "chroma_rmse",
        "predicted_chroma_rms",
        "png_measurement_rms",
    )
    means = {
        label: {
            metric: float(np.mean([row[metric] for row in rows]))
            for metric in metrics
        }
        for label, rows in records.items()
    }
    labels = list(candidates)
    wins: dict[str, Any] = {}
    if len(labels) == 2:
        first, second = labels
        higher_is_better = {"psnr", "ssim"}
        wins = {"pair": [first, second]}
        for metric in metrics:
            if metric in higher_is_better:
                wins[metric] = sum(
                    a[metric] > b[metric]
                    for a, b in zip(records[first], records[second])
                )
            else:
                wins[metric] = sum(
                    a[metric] < b[metric]
                    for a, b in zip(records[first], records[second])
                )

    payload = {"count": len(names), "means": means, "wins": wins, "records": records}
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(names), "means": means, "wins": wins}, indent=2))


if __name__ == "__main__":
    main()
