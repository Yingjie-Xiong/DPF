#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


PUBLIC_OPERATOR_ROOT = Path("your path")
if str(PUBLIC_OPERATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(PUBLIC_OPERATOR_ROOT))

from fixed_sd35_operators import load_operator_and_measurement  # noqa: E402
from sd35_dpf.colorization_solver import ColorizationConstraint  # noqa: E402


def rms(value: torch.Tensor) -> float:
    return float(value.detach().float().square().mean().sqrt().cpu())


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    public_operator, measurement, _ = load_operator_and_measurement(
        "colorization",
        dataset="FFHQ768",
        index=0,
        degraded_root="your path",
        device=device,
    )
    constraint = ColorizationConstraint(public_operator, measurement)
    generator = torch.Generator(device=device).manual_seed(20260715)
    image = torch.randn(
        (1, 3, 768, 768), generator=generator, device=device, dtype=torch.float32
    )
    residual = torch.randn(
        measurement.shape, generator=generator, device=device, dtype=torch.float32
    )
    lhs = (constraint.A(image) * residual).sum()
    rhs = (image * constraint.At(residual)).sum()
    adjoint_relative_error = float(
        ((lhs - rhs).abs() / torch.maximum(lhs.abs(), rhs.abs()).clamp_min(1.0e-12))
        .detach()
        .cpu()
    )
    anchor = constraint.anchor()
    unbounded = constraint.project(image, mode="pseudoinverse")
    bounded = constraint.project(image, mode="bounded_pseudoinverse")
    report = {
        "weights": constraint.statistics()["weights"],
        "adjoint_relative_error": adjoint_relative_error,
        "anchor_measurement_rms": rms(constraint.A(anchor) - measurement),
        "unbounded_projection_measurement_rms": rms(
            constraint.A(unbounded) - measurement
        ),
        "bounded_projection_measurement_rms": rms(
            constraint.A(bounded) - measurement
        ),
        "bounded_min": float(bounded.min().detach().cpu()),
        "bounded_max": float(bounded.max().detach().cpu()),
    }
    if adjoint_relative_error > 1.0e-5:
        raise RuntimeError(report)
    if report["bounded_projection_measurement_rms"] > 1.0e-6:
        raise RuntimeError(report)
    if report["bounded_min"] < -1.0 or report["bounded_max"] > 1.0:
        raise RuntimeError(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
