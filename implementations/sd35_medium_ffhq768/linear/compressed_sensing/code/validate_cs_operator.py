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

from fixed_sd35_operators import load_operator_and_measurement  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the frozen Fourier CS operator")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", default="your path")
    return parser.parse_args()


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def rms(value: torch.Tensor) -> float:
    return float(value.detach().abs().square().mean().sqrt().cpu())


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    operator, measurement, record = load_operator_and_measurement(
        "compressed_sensing",
        dataset="FFHQ768",
        index=args.index,
        degraded_root="your path",
        device=device,
    )
    reference = load_image(
        Path("your path") / record.source_name,
        device,
    )

    mask = operator.mask.cpu().bool()
    n = mask.shape[0]
    partner_indices = (-torch.arange(n)) % n
    partner = mask.index_select(0, partner_indices).index_select(1, partner_indices)
    shifted = torch.fft.fftshift(mask)
    center_count = int(shifted[n // 2 - 16 : n // 2 + 17, n // 2 - 16 : n // 2 + 17].sum())
    self_bins = [(0, 0), (0, n // 2), (n // 2, 0), (n // 2, n // 2)]

    generator = torch.Generator(device=device).manual_seed(20260713)
    x = torch.randn(reference.shape, generator=generator, device=device)
    z = torch.complex(
        torch.randn(measurement.shape, generator=generator, device=device),
        torch.randn(measurement.shape, generator=generator, device=device),
    ).to(torch.complex64)
    ax = operator.A(x)
    atz = operator.At(z)
    left = torch.real(torch.sum(torch.conj(ax) * z))
    right = torch.sum(x * atz)
    adjoint_relative_error = float(
        (left - right).abs()
        / torch.maximum(
            torch.maximum(left.abs(), right.abs()),
            torch.tensor(1.0e-12, device=device),
        )
    )

    pinv = operator.At(measurement)
    projected = operator.project(x, measurement)
    dense = torch.zeros(
        *measurement.shape[:-1],
        n * n,
        dtype=torch.complex64,
        device=device,
    )
    dense.index_copy_(-1, operator.sampled_indices, measurement)
    dense = dense.reshape(*measurement.shape[:-1], n, n)
    imaginary_leakage = float(
        torch.fft.ifft2(dense, norm="ortho").imag.abs().max().cpu()
    )

    gradient_input = torch.randn(
        reference.shape,
        generator=generator,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    prediction = operator.A(gradient_input)
    loss = (prediction - measurement).abs().square().mean()
    gradient = torch.autograd.grad(loss, gradient_input)[0]

    payload = {
        "protocol": operator.protocol,
        "sample_count": int(mask.sum()),
        "center_count": center_count,
        "conjugate_symmetric": bool(torch.equal(mask, partner)),
        "self_conjugate_bins": {
            f"{i},{j}": bool(mask[i, j]) for i, j in self_bins
        },
        "measurement_shape": list(measurement.shape),
        "measurement_dtype": str(measurement.dtype),
        "saved_measurement_mismatch_rms": rms(operator.A(reference) - measurement),
        "adjoint_relative_error": adjoint_relative_error,
        "valid_pseudoinverse_rms": rms(operator.A(pinv) - measurement),
        "projection_rms": rms(operator.A(projected) - measurement),
        "imaginary_leakage_max": imaginary_leakage,
        "complex_loss": float(loss.detach().cpu()),
        "gradient_present": gradient is not None,
        "gradient_finite": bool(torch.isfinite(gradient).all()),
        "gradient_rms": rms(gradient),
    }
    if payload["sample_count"] != 147456:
        raise RuntimeError(payload)
    if payload["center_count"] != 1089:
        raise RuntimeError(payload)
    if not payload["conjugate_symmetric"]:
        raise RuntimeError(payload)
    if not all(payload["self_conjugate_bins"].values()):
        raise RuntimeError(payload)
    if not payload["gradient_finite"]:
        raise RuntimeError(payload)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
