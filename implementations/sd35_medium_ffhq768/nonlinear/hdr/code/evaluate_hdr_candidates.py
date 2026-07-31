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
import torch.nn.functional as F

PUBLIC_OPERATOR_ROOT = Path("your path")
if str(PUBLIC_OPERATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(PUBLIC_OPERATOR_ROOT))

from fixed_sd35_operators import load_operator_and_measurement  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fixed HDR candidates")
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
                "hdr_restoration",
                dataset=args.dataset,
                index=image_index,
                degraded_root=args.degraded_root,
                device=device,
            )
            if record.source_name != name:
                raise RuntimeError(f"operator/image mismatch: {record.source_name} != {name}")
            for label, directory in candidates.items():
                estimate = load_image(directory / name, device)
                psnr = float(piq.psnr(reference, estimate, data_range=1.0).cpu())
                ssim = float(piq.ssim(reference, estimate, data_range=1.0).cpu())
                lpips = float(lpips_metric(reference, estimate).reshape(-1).mean().cpu())
                estimate_signed = estimate * 2.0 - 1.0
                saturated = (measurement.abs() >= 1.0 - 1.0e-6).float()
                saturated_count = saturated.sum().clamp_min(1.0)
                saturated_error = (reference - estimate) * saturated
                saturated_mse = float(
                    saturated_error.square().sum().div(saturated_count).cpu()
                )
                saturated_psnr = (
                    float("inf")
                    if saturated_mse == 0.0
                    else float(-10.0 * np.log10(saturated_mse))
                )
                saturated_mae = float(
                    saturated_error.abs().sum().div(saturated_count).cpu()
                )
                saturated_union = saturated.max(dim=1, keepdim=True).values
                saturated_dilated = F.max_pool2d(
                    saturated_union,
                    kernel_size=33,
                    stride=1,
                    padding=16,
                )
                localized_estimate = (
                    saturated_dilated * estimate
                    + (1.0 - saturated_dilated) * reference
                )
                saturated_dilated_lpips = float(
                    lpips_metric(reference, localized_estimate)
                    .reshape(-1)
                    .mean()
                    .cpu()
                )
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
                        "saturated_psnr": saturated_psnr,
                        "saturated_mae": saturated_mae,
                        "saturated_dilated_lpips": saturated_dilated_lpips,
                        "saturated_ratio": float(saturated.mean().cpu()),
                        "png_measurement_rms": measurement_rms,
                    }
                )

    metrics = (
        "psnr",
        "ssim",
        "lpips",
        "saturated_psnr",
        "saturated_mae",
        "saturated_dilated_lpips",
        "saturated_ratio",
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
        wins = {
            "pair": [first, second],
            "psnr": sum(
                a["psnr"] > b["psnr"]
                for a, b in zip(records[first], records[second])
            ),
            "ssim": sum(
                a["ssim"] > b["ssim"]
                for a, b in zip(records[first], records[second])
            ),
            "lpips": sum(
                a["lpips"] < b["lpips"]
                for a, b in zip(records[first], records[second])
            ),
            "saturated_psnr": sum(
                a["saturated_psnr"] > b["saturated_psnr"]
                for a, b in zip(records[first], records[second])
            ),
            "saturated_mae": sum(
                a["saturated_mae"] < b["saturated_mae"]
                for a, b in zip(records[first], records[second])
            ),
            "saturated_dilated_lpips": sum(
                a["saturated_dilated_lpips"] < b["saturated_dilated_lpips"]
                for a, b in zip(records[first], records[second])
            ),
        }
    payload = {"count": len(names), "means": means, "wins": wins, "records": records}
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(names), "means": means, "wins": wins}, indent=2))


if __name__ == "__main__":
    main()
