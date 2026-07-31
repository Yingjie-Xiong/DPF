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
    parser = argparse.ArgumentParser(description="Validate frozen full-image BKSE")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fd_rms", type=float, default=1.0e-3)
    parser.add_argument(
        "--output",
        default="your path",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    references = sorted(Path("your path").glob("*.png"))
    reference_path = references[args.index]
    with Image.open(reference_path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    reference = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)
    operator, measurement, record = load_operator_and_measurement(
        "nonlinear_deblur",
        dataset="FFHQ768",
        index=args.index,
        degraded_root="your path",
        device=device,
    )

    generator = torch.Generator(device=device)
    generator.manual_seed(20260714)
    direction = torch.randn(reference.shape, generator=generator, device=device)
    direction = direction / direction.square().mean().sqrt().clamp_min(1.0e-20)
    weights = torch.randn(reference.shape, generator=generator, device=device)
    weights = weights / weights.square().mean().sqrt().clamp_min(1.0e-20)
    base = reference.detach().requires_grad_(True)
    formal = operator.forward(base, skip_clamp=False)
    vjp = torch.autograd.grad(
        formal,
        base,
        grad_outputs=weights,
        retain_graph=False,
        create_graph=False,
    )[0]
    step = args.fd_rms
    with torch.enable_grad():
        _, exact_jvp = torch.autograd.functional.jvp(
            lambda value: operator.forward(value, skip_clamp=False),
            reference.detach().requires_grad_(True),
            direction,
            create_graph=False,
            strict=False,
        )
    with torch.no_grad():
        plus = operator.forward(reference + step * direction, skip_clamp=False)
        minus = operator.forward(reference - step * direction, skip_clamp=False)
        fd_jvp = (plus - minus) / (2.0 * step)
        repeated = operator.forward(reference, skip_clamp=False)
        preclamp = operator.forward(reference, skip_clamp=True)

    left = (exact_jvp.float() * weights.float()).sum()
    right = (direction.float() * vjp.float()).sum()
    directional_adjoint_error = float(
        (left - right).abs()
        / (left.abs() + right.abs()).clamp_min(1.0e-20)
    )
    kernel_path = (
        Path("your path")
        / f"{record.local_index:05d}.pt"
    )
    try:
        state = torch.load(kernel_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(kernel_path, map_location="cpu")
    kernel = state["kernel_latent"].float()
    payload = {
        "protocol": state["protocol"],
        "image_index": args.index,
        "source_name": record.source_name,
        "kernel_state_path": str(kernel_path),
        "kernel_state_sha256": sha256(kernel_path),
        "kernel_seed": int(state["seed"]),
        "kernel_scale": float(state["scale"]),
        "kernel_shape": list(kernel.shape),
        "kernel_mean": float(kernel.mean()),
        "kernel_std": float(kernel.std()),
        "measurement_shape": list(measurement.shape),
        "measurement_dtype": str(measurement.dtype),
        "saved_measurement_mismatch_rms": float(
            (formal.detach() - measurement).square().mean().sqrt().cpu()
        ),
        "repeat_determinism_max_abs": float(
            (formal.detach() - repeated).abs().max().cpu()
        ),
        "preclamp_saturation_fraction": float(
            ((preclamp < -1.0) | (preclamp > 1.0)).float().mean().cpu()
        ),
        "preclamp_min": float(preclamp.min().cpu()),
        "preclamp_max": float(preclamp.max().cpu()),
        "directional_adjoint_relative_error": directional_adjoint_error,
        "fd_jvp_relative_to_exact_rms": float(
            (fd_jvp - exact_jvp).square().mean().sqrt()
            / exact_jvp.square().mean().sqrt().clamp_min(1.0e-20)
        ),
        "fd_rms": args.fd_rms,
        "gradient_present": vjp is not None,
        "gradient_finite": bool(torch.isfinite(vjp).all()),
        "gradient_rms": float(vjp.square().mean().sqrt().cpu()),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["repeat_determinism_max_abs"] != 0.0:
        raise RuntimeError("frozen BKSE operator is not repeat deterministic")
    if not payload["gradient_finite"]:
        raise RuntimeError("BKSE VJP is non-finite")
    if directional_adjoint_error > 5.0e-3:
        raise RuntimeError(
            f"finite-difference JVP/VJP check failed: {directional_adjoint_error}"
        )


if __name__ == "__main__":
    main()
