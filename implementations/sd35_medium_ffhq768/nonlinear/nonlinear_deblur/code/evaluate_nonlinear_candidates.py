#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
    parser = argparse.ArgumentParser(description="Evaluate nonlinear-deblur candidates")
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="LABEL=/absolute/path/to/png_directory",
    )
    parser.add_argument("--data_root", default="your path")
    parser.add_argument("--degraded_root", default="your path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def detail_metrics(
    reference: torch.Tensor,
    estimate: torch.Tensor,
) -> dict[str, float]:
    gradient_x = estimate[..., :, 1:] - estimate[..., :, :-1]
    gradient_y = estimate[..., 1:, :] - estimate[..., :-1, :]
    ref_gradient_x = reference[..., :, 1:] - reference[..., :, :-1]
    ref_gradient_y = reference[..., 1:, :] - reference[..., :-1, :]
    gradient_energy = 0.5 * (
        gradient_x.square().mean() + gradient_y.square().mean()
    )
    gradient_rmse = (
        0.5
        * (
            (gradient_x - ref_gradient_x).square().mean()
            + (gradient_y - ref_gradient_y).square().mean()
        )
    ).sqrt()

    channels = estimate.shape[1]
    laplacian_kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=estimate.device,
        dtype=estimate.dtype,
    ).view(1, 1, 3, 3).expand(channels, 1, 3, 3)
    laplacian = F.conv2d(estimate, laplacian_kernel, padding=1, groups=channels)

    spectrum = torch.fft.fftshift(
        torch.fft.fft2(estimate, norm="ortho"),
        dim=(-2, -1),
    )
    height, width = estimate.shape[-2:]
    fy = torch.arange(height, device=estimate.device) - height // 2
    fx = torch.arange(width, device=estimate.device) - width // 2
    radius = torch.sqrt(
        (fy[:, None] / (height / 2.0)).square()
        + (fx[None, :] / (width / 2.0)).square()
    )
    high_mask = radius >= 0.25
    power = spectrum.abs().square()
    high_frequency_ratio = power[..., high_mask].sum() / power.sum().clamp_min(1e-20)
    return {
        "gradient_energy": float(gradient_energy.cpu()),
        "gradient_rmse": float(gradient_rmse.cpu()),
        "laplacian_variance": float(laplacian.var(unbiased=False).cpu()),
        "high_frequency_ratio": float(high_frequency_ratio.cpu()),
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
    selected = references[args.start : args.end]
    expected_names = {path.name for path in selected}
    name_sets = [
        {path.name for path in directory.glob("*.png")} & expected_names
        for directory in candidates.values()
    ]
    common_names = set.intersection(*name_sets)
    if not common_names or any(names != common_names for names in name_sets):
        raise ValueError("candidate PNG sets are empty or differ")
    names = sorted(common_names, key=index_by_name.__getitem__)

    device = torch.device(args.device)
    lpips_metric = piq.LPIPS(replace_pooling=True, reduction="none").to(device).eval()
    records = {label: [] for label in candidates}
    with torch.inference_mode():
        for name in names:
            image_index = index_by_name[name]
            reference = load_image(Path(args.data_root) / name, device)
            operator, measurement, record = load_operator_and_measurement(
                "nonlinear_deblur",
                dataset="FFHQ768",
                index=image_index,
                degraded_root=args.degraded_root,
                device=device,
            )
            if record.source_name != name:
                raise RuntimeError(f"operator/image mismatch: {record.source_name} != {name}")
            for label, directory in candidates.items():
                estimate = load_image(directory / name, device)
                estimate_signed = estimate * 2.0 - 1.0
                records[label].append(
                    {
                        "name": name,
                        "image_index": image_index,
                        "psnr": float(piq.psnr(reference, estimate, data_range=1.0).cpu()),
                        "ssim": float(piq.ssim(reference, estimate, data_range=1.0).cpu()),
                        "lpips": float(
                            lpips_metric(reference, estimate).reshape(-1).mean().cpu()
                        ),
                        "measurement_rms": float(
                            (operator.forward(estimate_signed, skip_clamp=False) - measurement)
                            .square()
                            .mean()
                            .sqrt()
                            .cpu()
                        ),
                    }
                    | detail_metrics(reference, estimate)
                )

    metrics = (
        "psnr",
        "ssim",
        "lpips",
        "measurement_rms",
        "gradient_energy",
        "gradient_rmse",
        "laplacian_variance",
        "high_frequency_ratio",
    )
    means = {
        label: {
            metric: float(np.mean([row[metric] for row in rows]))
            for metric in metrics
        }
        for label, rows in records.items()
    }
    payload = {"count": len(names), "means": means, "records": records}
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(names), "means": means}, indent=2))


if __name__ == "__main__":
    main()
