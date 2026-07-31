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
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL

PUBLIC_OPERATOR_ROOT = Path("your path")
if str(PUBLIC_OPERATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(PUBLIC_OPERATOR_ROOT))

from fixed_sd35_operators import load_operator_and_measurement  # noqa: E402
from sd35_dpf.solver import boundary_jump_rms  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Oracle SD3.5 VAE/random-mask compatibility diagnostic"
    )
    parser.add_argument("--model_path", default="your path")
    parser.add_argument("--data_root", default="your path")
    parser.add_argument("--degraded_root", default="your path")
    parser.add_argument("--dataset", default="FFHQ768")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output_dir",
        default="your path",
    )
    return parser.parse_args()


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def save_image(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (
        ((image.detach().float().cpu()[0].permute(1, 2, 0) + 1.0) * 127.5)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .numpy()
    )
    Image.fromarray(array).save(path)


def masked_rms(error: torch.Tensor, mask: torch.Tensor) -> float:
    expanded = mask
    if expanded.shape[1] == 1 and error.shape[1] != 1:
        expanded = expanded.expand(-1, error.shape[1], -1, -1)
    denominator = expanded.sum().clamp_min(1.0)
    return float((error.float().square() * expanded).sum().div(denominator).sqrt().cpu())


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def main() -> None:
    args = parse_args()
    if not 0 <= args.start < args.end <= 1000:
        raise ValueError("require 0 <= start < end <= 1000")
    device = torch.device(args.device)
    vae = AutoencoderKL.from_pretrained(
        args.model_path,
        subfolder="vae",
        torch_dtype=torch.float32,
        local_files_only=True,
    ).eval().to(device)
    vae.requires_grad_(False)

    references = sorted(Path(args.data_root).glob("*.png"))
    output_dir = Path(args.output_dir)
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for image_index in range(args.start, args.end):
            operator, measurement, record = load_operator_and_measurement(
                "random_inpainting",
                dataset=args.dataset,
                index=image_index,
                degraded_root=args.degraded_root,
                device=device,
            )
            reference_path = references[image_index]
            if reference_path.name != record.source_name:
                raise RuntimeError(
                    f"reference/operator mismatch: {reference_path.name} != {record.source_name}"
                )
            reference = load_image(reference_path, device)
            latent = vae.encode(reference).latent_dist.mode()
            raw_vae = vae.decode(latent, return_dict=False)[0].float().clamp(-1.0, 1.0)
            mask = operator.mask.to(device=device, dtype=reference.dtype)
            if mask.shape[1] == 1 and reference.shape[1] != 1:
                mask_rgb = mask.expand(-1, reference.shape[1], -1, -1)
            else:
                mask_rgb = mask
            missing_rgb = 1.0 - mask_rgb
            oracle_feasible = (
                mask_rgb * measurement + missing_rgb * raw_vae
            ).clamp(-1.0, 1.0)

            latent_h, latent_w = latent.shape[-2:]
            if reference.shape[-2] % latent_h or reference.shape[-1] % latent_w:
                raise RuntimeError(
                    f"non-integral VAE cell size: image={reference.shape[-2:]}, "
                    f"latent={latent.shape[-2:]}"
                )
            cell_h = reference.shape[-2] // latent_h
            cell_w = reference.shape[-1] // latent_w
            observed_fraction_per_cell = F.avg_pool2d(
                mask[:, :1], kernel_size=(cell_h, cell_w), stride=(cell_h, cell_w)
            )
            mixed_cells = (
                (observed_fraction_per_cell > 0.0)
                & (observed_fraction_per_cell < 1.0)
            ).float()

            vae_error = raw_vae - reference
            row = {
                "image_index": image_index,
                "source_name": record.source_name,
                "observed_fraction": float(mask[:, :1].mean().cpu()),
                "vae_latent_shape": list(latent.shape),
                "vae_cell_size": [cell_h, cell_w],
                "mixed_latent_cell_fraction": float(mixed_cells.mean().cpu()),
                "vae_rms_all": float(vae_error.square().mean().sqrt().cpu()),
                "vae_rms_observed": masked_rms(vae_error, mask),
                "vae_rms_missing": masked_rms(vae_error, 1.0 - mask),
                "raw_measurement_rms": float(
                    (operator.A(raw_vae) - measurement).square().mean().sqrt().cpu()
                ),
                "oracle_measurement_rms": float(
                    (operator.A(oracle_feasible) - measurement)
                    .square()
                    .mean()
                    .sqrt()
                    .cpu()
                ),
                "raw_boundary_jump_rms": boundary_jump_rms(raw_vae, mask),
                "oracle_boundary_jump_rms": boundary_jump_rms(oracle_feasible, mask),
            }
            rows.append(row)
            save_image(raw_vae, output_dir / "raw_vae" / record.source_name)
            save_image(
                oracle_feasible,
                output_dir / "oracle_feasible" / record.source_name,
            )
            print(json.dumps(row), flush=True)

    keys = (
        "observed_fraction",
        "mixed_latent_cell_fraction",
        "vae_rms_all",
        "vae_rms_observed",
        "vae_rms_missing",
        "raw_measurement_rms",
        "oracle_measurement_rms",
        "raw_boundary_jump_rms",
        "oracle_boundary_jump_rms",
    )
    summary = {
        "count": len(rows),
        "start": args.start,
        "end": args.end,
        "means": {key: mean(rows, key) for key in keys},
        "records": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["means"], indent=2))


if __name__ == "__main__":
    main()
