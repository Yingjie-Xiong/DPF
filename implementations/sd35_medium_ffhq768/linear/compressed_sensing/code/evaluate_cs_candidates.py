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
    parser = argparse.ArgumentParser(description="Evaluate fixed Fourier-CS candidates")
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="LABEL=/absolute/path/to/reconstructed",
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
    selected_references = references[args.start : args.end]
    selected_names = {path.name for path in selected_references}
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
                "compressed_sensing",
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
                measurement_rms = float(
                    (operator.A(estimate_signed) - measurement)
                    .abs()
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
                        "clipped_png_measurement_rms": measurement_rms,
                    }
                )

    metrics = ("psnr", "ssim", "lpips", "clipped_png_measurement_rms")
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
