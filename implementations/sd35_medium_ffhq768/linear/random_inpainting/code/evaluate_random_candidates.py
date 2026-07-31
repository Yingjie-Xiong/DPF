#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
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

from fixed_sd35_operators import load_fixed_operator  # noqa: E402
from sd35_dpf.solver import boundary_jump_rms  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare small fixed random-inpainting DPF candidates"
    )
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="LABEL=/absolute/path/to/reconstructed; repeat for each candidate",
    )
    parser.add_argument("--data_root", default="your path")
    parser.add_argument("--degraded_root", default="your path")
    parser.add_argument("--dataset", default="FFHQ768")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def main() -> None:
    args = parse_args()
    candidates: dict[str, Path] = {}
    for item in args.candidate:
        if "=" not in item:
            raise ValueError(f"invalid --candidate {item!r}; expected LABEL=PATH")
        label, directory = item.split("=", 1)
        if not label or label in candidates:
            raise ValueError(f"invalid or duplicate candidate label: {label!r}")
        candidates[label] = Path(directory)

    reference_paths = sorted(Path(args.data_root).glob("*.png"))
    index_by_name = {path.name: index for index, path in enumerate(reference_paths)}
    names_by_candidate = {
        label: {path.name for path in directory.glob("*.png")}
        for label, directory in candidates.items()
    }
    common_names = set.intersection(*names_by_candidate.values())
    if not common_names:
        raise ValueError("candidate directories do not share any PNG filenames")
    for label, names in names_by_candidate.items():
        if names != common_names:
            raise ValueError(
                f"candidate filename mismatch for {label}: "
                f"expected {len(common_names)}, got {len(names)}"
            )
    ordered_names = sorted(common_names, key=index_by_name.__getitem__)

    device = torch.device(args.device)
    lpips_metric = piq.LPIPS(replace_pooling=True, reduction="none").to(device).eval()
    records: dict[str, list[dict[str, Any]]] = {label: [] for label in candidates}
    with torch.inference_mode():
        for name in ordered_names:
            image_index = index_by_name[name]
            reference = load_image(Path(args.data_root) / name, device)
            operator = load_fixed_operator(
                "random_inpainting",
                dataset=args.dataset,
                index=image_index,
                degraded_root=args.degraded_root,
                device=device,
            )
            mask = operator.mask.to(device=device, dtype=reference.dtype)
            if mask.shape[1] == 1 and reference.shape[1] != 1:
                mask = mask.expand(-1, reference.shape[1], -1, -1)
            missing = 1.0 - mask
            missing_count = missing.sum().clamp_min(1.0)

            for label, directory in candidates.items():
                reconstruction = load_image(directory / name, device)
                psnr = float(
                    piq.psnr(
                        reference, reconstruction, data_range=1.0, reduction="mean"
                    ).cpu()
                )
                ssim = float(
                    piq.ssim(
                        reference, reconstruction, data_range=1.0, reduction="mean"
                    ).cpu()
                )
                lpips = float(
                    lpips_metric(reference, reconstruction).reshape(-1).mean().cpu()
                )
                missing_mse = float(
                    ((reference - reconstruction).square() * missing)
                    .sum()
                    .div(missing_count)
                    .cpu()
                )
                missing_psnr = (
                    float("inf")
                    if missing_mse == 0.0
                    else -10.0 * math.log10(missing_mse)
                )
                records[label].append(
                    {
                        "name": name,
                        "image_index": image_index,
                        "observed_fraction": float(mask[:, :1].mean().cpu()),
                        "psnr": psnr,
                        "ssim": ssim,
                        "lpips": lpips,
                        "missing_psnr": missing_psnr,
                        "boundary_jump_rms": boundary_jump_rms(
                            reconstruction * 2.0 - 1.0, mask
                        ),
                    }
                )

    means = {
        label: {
            metric: mean([float(row[metric]) for row in rows])
            for metric in (
                "psnr",
                "ssim",
                "lpips",
                "missing_psnr",
                "boundary_jump_rms",
            )
        }
        for label, rows in records.items()
    }
    first_label = next(iter(candidates))
    paired_wins: dict[str, dict[str, int]] = {}
    for label in list(candidates)[1:]:
        paired_wins[f"{label}_vs_{first_label}"] = {
            "psnr": sum(
                new["psnr"] > base["psnr"]
                for base, new in zip(records[first_label], records[label])
            ),
            "ssim": sum(
                new["ssim"] > base["ssim"]
                for base, new in zip(records[first_label], records[label])
            ),
            "lpips": sum(
                new["lpips"] < base["lpips"]
                for base, new in zip(records[first_label], records[label])
            ),
            "missing_psnr": sum(
                new["missing_psnr"] > base["missing_psnr"]
                for base, new in zip(records[first_label], records[label])
            ),
        }

    payload = {
        "count": len(ordered_names),
        "means": means,
        "paired_wins": paired_wins,
        "records": records,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(ordered_names), "means": means}, indent=2))


if __name__ == "__main__":
    main()
