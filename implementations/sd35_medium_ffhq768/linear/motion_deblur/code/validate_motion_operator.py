#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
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
    parser = argparse.ArgumentParser(description="Validate frozen motion blur")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument(
        "--output",
        default="your path",
    )
    return parser.parse_args()


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rms(value: torch.Tensor) -> float:
    return float(value.detach().float().square().mean().sqrt().cpu())


def adjoint(value: torch.Tensor, operator, image_shape: torch.Size) -> torch.Tensor:
    base = torch.zeros(
        image_shape,
        device=value.device,
        dtype=torch.float32,
        requires_grad=True,
    )
    with torch.enable_grad():
        prediction = operator.A(base)
        response = torch.autograd.grad(
            prediction,
            base,
            grad_outputs=value.float(),
        )[0]
    return response.detach()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    operator, measurement, record = load_operator_and_measurement(
        "motion_deblur",
        dataset="FFHQ768",
        index=args.index,
        degraded_root="your path",
        device=device,
    )
    reference = load_image(
        Path("your path") / record.source_name,
        device,
    )
    kernel_path = Path(
        "your path"
    )
    kernel = torch.load(kernel_path, map_location="cpu").float()

    generator = torch.Generator(device=device).manual_seed(20260714)
    x = torch.randn(reference.shape, generator=generator, device=device)
    v = torch.randn(measurement.shape, generator=generator, device=device)
    hx = operator.A(x)
    htv = adjoint(v, operator, x.shape)
    left = torch.sum(hx * v)
    right = torch.sum(x * htv)
    adjoint_relative_error = float(
        (left - right).abs()
        / (left.abs() + right.abs() + 1.0e-12)
    )

    gradient_input = torch.randn(
        reference.shape,
        generator=generator,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    loss = (operator.A(gradient_input) - measurement).square().mean()
    gradient = torch.autograd.grad(loss, gradient_input)[0]

    payload = {
        "protocol": "motion_blur_61_intensity0p5_reflect_fixed",
        "shared_kernel_for_all_images": True,
        "kernel_shape": list(kernel.shape),
        "kernel_dtype": str(kernel.dtype),
        "kernel_sum": float(kernel.sum()),
        "kernel_min": float(kernel.min()),
        "kernel_max": float(kernel.max()),
        "kernel_nonzero_count": int((kernel != 0).sum()),
        "kernel_sha256": sha256(kernel_path),
        "operator_pad": int(operator.pad),
        "measurement_shape": list(measurement.shape),
        "measurement_dtype": str(measurement.dtype),
        "measurement_min": float(measurement.min()),
        "measurement_max": float(measurement.max()),
        "saved_measurement_mismatch_rms": rms(operator.A(reference) - measurement),
        "adjoint_relative_error": adjoint_relative_error,
        "gradient_present": gradient is not None,
        "gradient_finite": bool(torch.isfinite(gradient).all()),
        "gradient_rms": rms(gradient),
    }
    if payload["kernel_shape"] != [61, 61]:
        raise RuntimeError(payload)
    if abs(payload["kernel_sum"] - 1.0) > 1.0e-6:
        raise RuntimeError(payload)
    if payload["operator_pad"] != 30:
        raise RuntimeError(payload)
    if payload["measurement_shape"] != [1, 3, 768, 768]:
        raise RuntimeError(payload)
    if payload["saved_measurement_mismatch_rms"] > 1.0e-6:
        raise RuntimeError(payload)
    if payload["adjoint_relative_error"] >= 1.0e-5:
        raise RuntimeError(payload)
    if not payload["gradient_finite"]:
        raise RuntimeError(payload)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
