#!/usr/bin/env python3
"""One-image prior-only diagnostic for finite SD3.5 flow schedules."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

PUBLIC_OPERATOR_ROOT = Path("your path")
sys.path.insert(0, str(PUBLIC_OPERATOR_ROOT))

from fixed_sd35_operators import load_operator_and_measurement  # noqa: E402
from sd35_dpf import SD35CleanPredictor  # noqa: E402


def save_image(tensor: torch.Tensor, path: Path) -> None:
    array = (
        ((tensor.detach().float().cpu()[0].permute(1, 2, 0) + 1.0) * 127.5)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .numpy()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, nargs="+", default=[5, 10, 28])
    parser.add_argument("--schedule_mode", default="scheduler_finite")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--base_seed", type=int, default=20260706)
    parser.add_argument("--tau_anchor", type=float, default=0.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    prompt = Path(
        str(Path(__file__).resolve().with_name("paper_prompt.txt"))
    ).read_text(encoding="utf-8").strip()
    model = SD35CleanPredictor(
        "your path",
        prompt,
        device=device,
        model_dtype=torch.bfloat16,
    )
    operator, measurement, record = load_operator_and_measurement(
        "random_inpainting",
        dataset="FFHQ768",
        index=args.index,
        degraded_root="your path",
        device=device,
    )
    anchor = operator.At(measurement).float()
    anchor_latent = model.encode_image(anchor)
    generator = torch.Generator(device=device).manual_seed(args.base_seed + args.index)
    epsilon = torch.randn(
        anchor_latent.shape,
        generator=generator,
        device=device,
        dtype=torch.float32,
    )

    for steps in args.steps:
        flow_s, model_timesteps = model.flow_schedule(
            steps, mode=args.schedule_mode
        )
        additive_sigma = flow_s / (1.0 - flow_s)
        zbar = anchor_latent + additive_sigma[0] * epsilon
        for index in range(steps):
            with torch.no_grad():
                clean = model.clean_prediction(
                    zbar, flow_s[index], model_timesteps[index]
                )
            ratio = additive_sigma[index + 1] / additive_sigma[index]
            zbar = clean + ratio * (zbar - clean)
        with torch.no_grad():
            raw = model.decode_latent(zbar).float().clamp(-1.0, 1.0)
            mask = operator.mask.to(raw.device, dtype=raw.dtype)
            feasible = mask * measurement + (1.0 - mask) * raw
        stem = f"{args.schedule_mode}_steps{steps}_{record.source_stem}"
        save_image(raw, args.output_dir / f"{stem}_raw.png")
        save_image(feasible, args.output_dir / f"{stem}_feasible.png")
        print(
            {
                "steps": steps,
                "flow_s": [float(value) for value in flow_s.cpu()],
                "model_timesteps": [float(value) for value in model_timesteps.cpu()],
                "additive_sigma": [float(value) for value in additive_sigma.cpu()],
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
