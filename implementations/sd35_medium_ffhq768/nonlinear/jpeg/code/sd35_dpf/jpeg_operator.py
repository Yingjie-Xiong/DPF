from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from _vendor.guided_diffusion.dct import LinearDCT, apply_linear_2d
from _vendor.guided_diffusion.jpeg_quantization import quantization_matrix
from _vendor.guided_diffusion.jpeg_torch import (
    chroma_subsample,
    jpeg_decode,
    jpeg_encode,
    jpeg_project,
    torch_rgb2ycbcr,
)


def _rms(value: torch.Tensor) -> float:
    return float(value.detach().float().square().mean().sqrt().cpu())


@contextmanager
def _jpeg_fp32_precision(device: torch.device):
    """Keep JPEG DCT analysis out of autocast and TF32 rounding."""
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        autocast = torch.autocast(device_type="cuda", enabled=False)
    else:
        autocast = nullcontext()
    try:
        with autocast:
            yield
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32


@dataclass
class JPEGProjectionResult:
    image: torch.Tensor
    trace: list[dict[str, Any]]
    selected_iteration: int


class JPEGIntervalOperator:
    """Differentiable local realization of the QF=10 JPEG round-trip map.

    The forward value uses rounded codec coefficients. The backward derivative
    uses a straight-through quantizer, providing the local matrix-free JPEG
    Jacobian required by the paper.
    """

    task = "jpeg_restoration"

    def __init__(self, measurement: torch.Tensor, *, qf: int = 10) -> None:
        if tuple(measurement.shape) != (1, 3, 768, 768):
            raise ValueError(
                "expected saved JPEG measurement [1,3,768,768], got "
                f"{tuple(measurement.shape)}"
            )
        self.measurement = measurement.detach().float()
        self.qf = int(qf)
        self.device = measurement.device
        self.dct = LinearDCT(8, "dct", norm="ortho").to(self.device)
        q_luma, q_chroma = quantization_matrix(self.qf)
        self.quant_luma = q_luma.to(self.device, dtype=torch.float32)
        self.quant_chroma = q_chroma.to(self.device, dtype=torch.float32)
        with _jpeg_fp32_precision(self.device), torch.no_grad():
            self.observed_coeffs = tuple(
                value.detach().float()
                for value in jpeg_encode(self.measurement, self.qf)
            )

    @staticmethod
    def clone_coeffs(coeffs: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
        return [value.clone() for value in coeffs]

    @staticmethod
    def pack(coeffs: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([value.flatten(1) for value in coeffs], dim=1)

    def target(self) -> torch.Tensor:
        return self.measurement

    def continuous_packed(self, image: torch.Tensor) -> torch.Tensor:
        return self.pack(self.continuous_coeffs(image))

    def interval_bounds(
        self,
        *,
        interior_margin: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0.0 <= interior_margin < 0.5:
            raise ValueError("interior_margin must lie in [0, 0.5)")
        observed = self.pack(self.observed_coeffs)
        radius = 0.5 - float(interior_margin)
        return observed - radius, observed + radius

    def continuous_coeffs(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalized pre-round JPEG coefficients in codec spatial layout."""
        with _jpeg_fp32_precision(self.device):
            value = (image.float() + 1.0) * 127.5
            batch, _, size, width = value.shape
            if size != 768 or width != 768:
                raise ValueError(f"JPEG benchmark expects 768x768, got {size}x{width}")
            ycbcr = torch_rgb2ycbcr(value)
            luma, chroma = chroma_subsample(ycbcr)
            unfold = nn.Unfold(kernel_size=(8, 8), stride=(8, 8))
            luma = unfold(luma).transpose(2, 1).reshape(-1, 8, 8) - 128.0
            chroma = unfold(chroma).transpose(2, 1).reshape(-1, 8, 8) - 128.0
            luma = apply_linear_2d(luma, self.dct).view(-1, 1, 8, 8)
            chroma = apply_linear_2d(chroma, self.dct).view(-1, 2, 8, 8)
            luma = luma / self.quant_luma.view(1, 8, 8)
            chroma = chroma / self.quant_chroma.view(1, 8, 8)
            luma = luma.reshape(batch, (size // 8) ** 2, 64).transpose(2, 1)
            chroma = chroma.reshape(batch, (size // 16) ** 2, 128).transpose(2, 1)
            fold_luma = nn.Fold(
                output_size=(size, size), kernel_size=(8, 8), stride=(8, 8)
            )
            fold_chroma = nn.Fold(
                output_size=(size // 2, size // 2),
                kernel_size=(8, 8),
                stride=(8, 8),
            )
            return fold_luma(luma), fold_chroma(chroma)

    def interval_violation_coeffs(
        self,
        image: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        coeffs = self.continuous_coeffs(image)
        violations: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for value, observed in zip(coeffs, self.observed_coeffs):
            lower = observed - 0.5
            upper = observed + 0.5
            projected = value.clamp(min=lower, max=upper)
            violation = value - projected
            violations.append(violation)
            masks.append((violation != 0.0).to(value.dtype))
        return (violations[0], violations[1]), (masks[0], masks[1])

    def ste_roundtrip(self, image: torch.Tensor) -> torch.Tensor:
        continuous = self.continuous_coeffs(image)
        quantized = tuple(
            value + (value.round() - value).detach() for value in continuous
        )
        with _jpeg_fp32_precision(self.device):
            return jpeg_decode(list(quantized), self.qf).clamp(-1.0, 1.0)

    def A(self, image: torch.Tensor) -> torch.Tensor:
        return self.ste_roundtrip(image)

    def interval_metrics(self, image: torch.Tensor) -> dict[str, float]:
        with torch.no_grad():
            violations, masks = self.interval_violation_coeffs(image)
            packed = self.pack(violations)
        return {
            "interval_rms": _rms(packed),
            "active_fraction_total": float(
                torch.cat([mask.flatten() for mask in masks]).mean().cpu()
            ),
            "active_fraction_luma": float(masks[0].mean().cpu()),
            "active_fraction_chroma": float(masks[1].mean().cpu()),
        }

    def coefficient_mismatch(self, image: torch.Tensor) -> dict[str, float]:
        with _jpeg_fp32_precision(self.device), torch.no_grad():
            predicted = jpeg_encode(image.float(), self.qf)
        mismatches = [
            (value != observed).float()
            for value, observed in zip(predicted, self.observed_coeffs)
        ]
        total_bad = sum(float(value.sum().cpu()) for value in mismatches)
        total_count = sum(value.numel() for value in mismatches)
        return {
            "mismatch_fraction_total": total_bad / max(total_count, 1),
            "mismatch_fraction_luma": float(mismatches[0].mean().cpu()),
            "mismatch_fraction_chroma": float(mismatches[1].mean().cpu()),
        }

    def roundtrip(self, image: torch.Tensor) -> torch.Tensor:
        with _jpeg_fp32_precision(self.device):
            return jpeg_decode(jpeg_encode(image.float(), self.qf), self.qf).clamp(
                -1.0, 1.0
            )

    def roundtrip_rms(self, image: torch.Tensor) -> float:
        with torch.no_grad():
            return _rms(self.roundtrip(image) - self.measurement)

    def recovered_coefficient_diagnostics(self) -> dict[str, Any]:
        with _jpeg_fp32_precision(self.device), torch.no_grad():
            redecoded = jpeg_decode(
                self.clone_coeffs(self.observed_coeffs), self.qf
            )
            reencoded = jpeg_encode(redecoded, self.qf)
        fixed = []
        for value, observed in zip(reencoded, self.observed_coeffs):
            difference = value - observed
            fixed.append(
                {
                    "mismatch_fraction": float((difference != 0).float().mean().cpu()),
                    "mean_abs_difference": float(difference.abs().mean().cpu()),
                    "max_abs_difference": float(difference.abs().max().cpu()),
                }
            )
        return {
            "qf": self.qf,
            "luma_shape": list(self.observed_coeffs[0].shape),
            "chroma_shape": list(self.observed_coeffs[1].shape),
            "redecoded_saved_measurement_rms": _rms(
                redecoded - self.measurement
            ),
            "fixed_point": {"luma": fixed[0], "chroma": fixed[1]},
        }

    def project_iteratively(
        self,
        image: torch.Tensor,
        *,
        iterations: int,
    ) -> JPEGProjectionResult:
        """Apply the public coefficient projector and keep its best iterate.

        RGB/YCbCr conversion and pixel clipping make exact Euclidean interval
        projection unavailable. We therefore select the iterate with the
        smallest true interval violation and report, rather than hide, any
        remaining coefficient mismatch.
        """
        current = image.detach().float().clamp(-1.0, 1.0)
        best = current
        best_rms = float("inf")
        selected_iteration = 0
        trace: list[dict[str, Any]] = []
        for iteration in range(iterations + 1):
            interval = self.interval_metrics(current)
            mismatch = self.coefficient_mismatch(current)
            row = {"iteration": iteration, **interval, **mismatch}
            trace.append(row)
            if interval["interval_rms"] < best_rms:
                best = current
                best_rms = interval["interval_rms"]
                selected_iteration = iteration
            if mismatch["mismatch_fraction_total"] == 0.0:
                break
            if iteration < iterations:
                with _jpeg_fp32_precision(self.device), torch.no_grad():
                    current = jpeg_project(
                        current,
                        self.clone_coeffs(self.observed_coeffs),
                        self.qf,
                    ).clamp(-1.0, 1.0)
        return JPEGProjectionResult(
            image=best.detach(),
            trace=trace,
            selected_iteration=selected_iteration,
        )

    def project_nearest_pdhg(
        self,
        image: torch.Tensor,
        *,
        iterations: int,
        primal_step: float = 0.55,
        dual_step: float = 0.55,
        over_relaxation: float = 1.0,
        interior_margin: float = 0.0,
        feasibility_tolerance: float | None = None,
        require_exact_coefficients: bool = False,
    ) -> JPEGProjectionResult:
        """Project near ``image`` with a convex primal-dual iteration.

        This solves the convex problem

            min_x 0.5 ||x-image||^2
            s.t. lower <= T_Q(x) <= upper and -1 <= x <= 1,

        where ``T_Q`` is the affine, pre-round JPEG analysis transform. For the
        frozen QF=10 codec its measured operator norm is about 1.70, so the
        default steps satisfy tau * sigma * ||T_Q||^2 < 1.
        """
        if iterations <= 0:
            raise ValueError("iterations must be positive")
        if primal_step <= 0.0 or dual_step <= 0.0:
            raise ValueError("primal and dual steps must be positive")
        if not 0.0 <= over_relaxation <= 1.0:
            raise ValueError("over_relaxation must lie in [0, 1]")
        if feasibility_tolerance is not None and feasibility_tolerance < 0.0:
            raise ValueError("feasibility_tolerance must be nonnegative")

        reference = image.detach().float().clamp(-1.0, 1.0)
        current = reference.clone()
        extrapolated = current.clone()
        lower, upper = self.interval_bounds(interior_margin=interior_margin)
        dual = torch.zeros_like(lower)
        trace: list[dict[str, Any]] = []

        def append_trace(iteration: int, value: torch.Tensor) -> dict[str, Any]:
            interval = self.interval_metrics(value)
            mismatch = self.coefficient_mismatch(value)
            row = {
                "iteration": iteration,
                **interval,
                **mismatch,
                "distance_from_raw_rms": _rms(value - reference),
            }
            trace.append(row)
            return row

        def is_feasible(row: dict[str, Any]) -> bool:
            interval_ok = (
                feasibility_tolerance is None
                or row["interval_rms"] <= feasibility_tolerance
            )
            coefficients_ok = (
                not require_exact_coefficients
                or row["mismatch_fraction_total"] == 0.0
            )
            return interval_ok and coefficients_ok

        adaptive_stop = (
            feasibility_tolerance is not None or require_exact_coefficients
        )
        initial_row = append_trace(0, current)
        if adaptive_stop and is_feasible(initial_row):
            return JPEGProjectionResult(
                image=current.detach(),
                trace=trace,
                selected_iteration=0,
            )

        selected_iteration = iterations
        for iteration in range(1, iterations + 1):
            with torch.no_grad():
                dual_trial = dual + dual_step * self.continuous_packed(
                    extrapolated
                )
                projected = (dual_trial / dual_step).clamp(
                    min=lower,
                    max=upper,
                )
                dual = dual_trial - dual_step * projected

            probe = current.detach().requires_grad_(True)
            coefficients = self.continuous_packed(probe)
            adjoint_dual = torch.autograd.grad(
                coefficients,
                probe,
                grad_outputs=dual,
                create_graph=False,
                retain_graph=False,
            )[0]
            with torch.no_grad():
                proximal_input = current - primal_step * adjoint_dual
                updated = (
                    (proximal_input + primal_step * reference)
                    / (1.0 + primal_step)
                ).clamp(-1.0, 1.0)
                extrapolated = updated + over_relaxation * (updated - current)
                current = updated

            should_trace = (
                adaptive_stop
                or iteration <= 8
                or iteration == iterations
                or iteration & (iteration - 1) == 0
            )
            row = append_trace(iteration, current) if should_trace else None
            if adaptive_stop and row is not None and is_feasible(row):
                selected_iteration = iteration
                break

        return JPEGProjectionResult(
            image=current.detach(),
            trace=trace,
            selected_iteration=selected_iteration,
        )
