#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

PUBLIC_OPERATOR_ROOT = Path("your path")
if str(PUBLIC_OPERATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(PUBLIC_OPERATOR_ROOT))

from _vendor.guided_diffusion.jpeg_torch import jpeg_encode  # noqa: E402
from fixed_sd35_operators import load_operator_and_measurement  # noqa: E402
from sd35_dpf.jpeg_operator import JPEGIntervalOperator  # noqa: E402


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device) / 127.5 - 1.0


def coefficient_mismatch(a, b) -> list[float]:
    return [float((x != y).float().mean().cpu()) for x, y in zip(a, b)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output",
        default="your path",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    clean_path = sorted(Path("your path").glob("*.png"))[0]
    clean = load_image(clean_path, device)
    public, measurement, record = load_operator_and_measurement(
        "jpeg_restoration",
        dataset="FFHQ768",
        index=0,
        degraded_root="your path",
        device=device,
    )
    operator = JPEGIntervalOperator(measurement, qf=10)
    with torch.no_grad():
        replay_rms = float(
            (public.forward(clean) - measurement).square().mean().sqrt().cpu()
        )
        true_q_mismatch = coefficient_mismatch(
            jpeg_encode(clean, 10), operator.observed_coeffs
        )

    generator = torch.Generator(device=device).manual_seed(20260714)
    base = (
        measurement
        + 0.15
        * torch.randn(
            measurement.shape,
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
    ).clamp(-1.0, 1.0)
    direction = torch.randn(
        base.shape, generator=generator, device=device, dtype=torch.float32
    )
    direction = direction / direction.square().mean().sqrt()
    base_for_grad = base.detach().requires_grad_(True)
    prediction = operator.A(base_for_grad)
    weights = torch.randn(
        prediction.shape,
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    vjp = torch.autograd.grad(
        prediction,
        base_for_grad,
        grad_outputs=weights,
        create_graph=False,
    )[0]
    with torch.no_grad():
        _, exact_jvp = torch.func.jvp(
            lambda value: operator.A(value),
            (base.detach(),),
            (direction,),
        )
    left = (exact_jvp * weights).sum()
    right = (direction * vjp).sum()
    adjoint_relative_error = float(
        ((left - right).abs() / torch.maximum(left.abs(), right.abs()).clamp_min(1e-12)).cpu()
    )
    result = {
        "source_name": record.source_name,
        "qf": int(public.qf),
        "public_operator_replay_rms": replay_rms,
        "recovered_coefficients": operator.recovered_coefficient_diagnostics(),
        "recovered_vs_generation_coeff_mismatch": {
            "luma": true_q_mismatch[0],
            "chroma": true_q_mismatch[1],
        },
        "saved_measurement_interval": operator.interval_metrics(measurement),
        "saved_measurement_mismatch": operator.coefficient_mismatch(measurement),
        "jvp_vjp_adjoint_relative_error": adjoint_relative_error,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
