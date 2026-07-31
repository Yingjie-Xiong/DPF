#!/usr/bin/env python3
"""Evaluate JPEG DPF outputs with one fixed PSNR/SSIM/LPIPS protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lpips
import numpy as np
import piq
import torch
from PIL import Image


def load_tensor(path: Path) -> torch.Tensor:
    value: Any = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(value, dict):
        for key in ("image", "tensor", "measurement", "x", "sample"):
            if key in value:
                value = value[key]
                break
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"No tensor found in {path}")
    if value.ndim == 3:
        value = value.unsqueeze(0)
    return value.float()


def load_clean(path: Path) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0


def image_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    perceptual: lpips.LPIPS,
) -> dict[str, float]:
    prediction = prediction.clamp(-1.0, 1.0)
    target = target.clamp(-1.0, 1.0)
    prediction_01 = (prediction + 1.0) / 2.0
    target_01 = (target + 1.0) / 2.0
    with torch.no_grad():
        return {
            "psnr": float(piq.psnr(prediction_01, target_01, data_range=1.0)),
            "ssim": float(piq.ssim(prediction_01, target_01, data_range=1.0)),
            "lpips": float(perceptual(prediction, target).item()),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--clean-dir", type=Path, default=Path("your path"))
    parser.add_argument(
        "--degraded-dir",
        type=Path,
        default=Path("your path"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    device = torch.device(args.device)
    perceptual = lpips.LPIPS(net="alex").to(device).eval()
    diagnostic_paths = sorted((args.result_dir / "diagnostics").glob("*.json"))
    if not diagnostic_paths:
        raise FileNotFoundError(f"No diagnostics found under {args.result_dir}")

    rows: list[dict[str, Any]] = []
    for diagnostic_path in diagnostic_paths:
        diagnostic = json.loads(diagnostic_path.read_text())
        stem = diagnostic["source_stem"]
        clean = load_clean(args.clean_dir / diagnostic["source_name"]).to(device)
        tensors = {
            "degraded": load_tensor(args.degraded_dir / f"{stem}.pt").to(device),
            "raw": load_tensor(args.result_dir / "raw_decoded_pt" / f"{stem}.pt").to(device),
            "terminal": load_tensor(args.result_dir / "reconstructed_pt" / f"{stem}.pt").to(device),
        }
        rows.append(
            {
                "stem": stem,
                **{name: image_metrics(value, clean, perceptual) for name, value in tensors.items()},
            }
        )

    names = ("degraded", "raw", "terminal")
    metrics = ("psnr", "ssim", "lpips")
    means = {
        name: {
            metric: float(np.mean([row[name][metric] for row in rows]))
            for metric in metrics
        }
        for name in names
    }
    terminal_vs_degraded_wins = {
        metric: int(
            sum(
                row["terminal"][metric] > row["degraded"][metric]
                if metric != "lpips"
                else row["terminal"][metric] < row["degraded"][metric]
                for row in rows
            )
        )
        for metric in metrics
    }
    terminal_vs_raw_wins = {
        metric: int(
            sum(
                row["terminal"][metric] > row["raw"][metric]
                if metric != "lpips"
                else row["terminal"][metric] < row["raw"][metric]
                for row in rows
            )
        )
        for metric in metrics
    }
    output = {
        "result_dir": str(args.result_dir),
        "count": len(rows),
        "means": means,
        "terminal_vs_degraded_wins": terminal_vs_degraded_wins,
        "terminal_vs_raw_wins": terminal_vs_raw_wins,
        "rows": rows,
    }
    output_path = args.output or args.result_dir / "evaluation_psnr_ssim_lpips.json"
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
