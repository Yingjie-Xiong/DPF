from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from .linear_solvers import truncated_pcg
from .model import SD35CleanPredictor
from .solver import (
    InpaintingDPFConfig,
    InpaintingDPFSolver,
    _BranchState,
    _rms,
)


@dataclass
class MotionDeblurDPFConfig(InpaintingDPFConfig):
    steps: int = 10
    schedule_mode: str = "flowdps_finite"
    tau_anchor: float = 0.5
    covariance_mode: str = "iso"
    linear_solver: str = "pcg"
    linear_iterations: int = 3
    extrapolation_mode: str = "adaptive"
    particles: int = 1
    anchor_regularization: float = 1.0e-3
    anchor_cg_iterations: int = 50
    anchor_cg_tolerance: float = 1.0e-5
    anchor_clip: bool = True

    def validate(self) -> None:
        super().validate()
        if self.particles != 1:
            raise ValueError("Motion deblur currently requires particles=1")
        if self.covariance_mode == "iso" and self.linear_solver != "pcg":
            raise ValueError("isotropic covariance requires PCG")
        if self.covariance_mode != "iso" and self.linear_solver == "pcg":
            raise ValueError("non-PSD Tweedie actions must not use PCG")
        if self.anchor_regularization <= 0:
            raise ValueError("anchor_regularization must be positive")
        if self.anchor_cg_iterations <= 0 or self.anchor_cg_tolerance < 0:
            raise ValueError("invalid anchor CG settings")


@dataclass
class MotionDeblurDPFResult:
    raw_unclipped: torch.Tensor
    raw_clipped: torch.Tensor
    pixel_anchor_unclipped: torch.Tensor
    pixel_anchor: torch.Tensor
    anchor_latent: torch.Tensor
    final_latent: torch.Tensor
    trace: list[dict[str, Any]]
    diagnostics: dict[str, Any]


class MotionDeblurDPFSolver(InpaintingDPFSolver):
    """Latent DPF for the frozen reflect-padded 61x61 motion blur."""

    def __init__(
        self,
        model: SD35CleanPredictor,
        config: MotionDeblurDPFConfig,
    ) -> None:
        config.validate()
        super().__init__(model, config)
        self.config = config

    def _pixel_adjoint(
        self,
        value: torch.Tensor,
        operator,
        image_shape: torch.Size,
    ) -> torch.Tensor:
        value = value.detach().float()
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
                grad_outputs=value,
                create_graph=False,
                retain_graph=False,
            )[0]
        return response.detach().float()

    def _solve_hht(
        self,
        rhs: torch.Tensor,
        operator,
        image_shape: torch.Size,
        *,
        regularization: float,
        iterations: int,
        tolerance: float,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        rhs = rhs.detach().float()

        def system(value: torch.Tensor) -> torch.Tensor:
            adjoint = self._pixel_adjoint(value, operator, image_shape)
            return operator.A(adjoint).float() + regularization * value.float()

        solution, info = truncated_pcg(
            system,
            rhs,
            iterations=iterations,
            tolerance=tolerance,
        )
        info = dict(info)
        info.update(
            {
                "regularization": float(regularization),
                "requested_iterations": int(iterations),
                "requested_relative_tolerance": float(tolerance),
                "rhs_rms": _rms(rhs),
                "true_residual_rms": _rms(rhs - system(solution)),
            }
        )
        return solution.float(), info

    def _pixel_anchor(
        self,
        measurement: torch.Tensor,
        operator,
        image_shape: torch.Size,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        weights, solve_info = self._solve_hht(
            measurement,
            operator,
            image_shape,
            regularization=self.config.anchor_regularization,
            iterations=self.config.anchor_cg_iterations,
            tolerance=self.config.anchor_cg_tolerance,
        )
        anchor_unclipped = self._pixel_adjoint(weights, operator, image_shape)
        anchor = (
            anchor_unclipped.clamp(-1.0, 1.0)
            if self.config.anchor_clip
            else anchor_unclipped
        )
        return anchor_unclipped.float(), anchor.float(), {
            "type": "tikhonov_reflect_blur_inverse",
            "solve": solve_info,
            "unclipped_measurement_rms": _rms(
                operator.A(anchor_unclipped) - measurement
            ),
            "used_measurement_rms": _rms(operator.A(anchor) - measurement),
            "unclipped_min": float(anchor_unclipped.min().detach().cpu()),
            "unclipped_max": float(anchor_unclipped.max().detach().cpu()),
            "used_min": float(anchor.min().detach().cpu()),
            "used_max": float(anchor.max().detach().cpu()),
            "clipped": bool(self.config.anchor_clip),
        }

    def reconstruct(
        self,
        measurement: torch.Tensor,
        operator,
        *,
        sample_seed: int,
        image_shape: torch.Size = torch.Size((1, 3, 768, 768)),
    ) -> MotionDeblurDPFResult:
        measurement = measurement.to(self.model.device, dtype=torch.float32)
        if tuple(measurement.shape) != tuple(image_shape):
            raise ValueError(
                f"expected a full-resolution motion-blur measurement {tuple(image_shape)}, "
                f"got {tuple(measurement.shape)}"
            )

        pixel_anchor_unclipped, pixel_anchor, pixel_anchor_info = self._pixel_anchor(
            measurement, operator, image_shape
        )
        initial_anchor_latent = self.model.encode_image(pixel_anchor)
        anchor_latent, anchor_refine_trace = self._refine_anchor(
            initial_anchor_latent,
            measurement,
            operator,
        )
        with torch.no_grad():
            initial_vae_anchor_rms = _rms(
                self._measurement(initial_anchor_latent, operator) - measurement
            )
            used_vae_anchor_rms = _rms(
                self._measurement(anchor_latent, operator) - measurement
            )

        s_levels, model_timesteps = self.model.flow_schedule(
            self.config.steps,
            mode=self.config.schedule_mode,
        )
        sigma_levels = s_levels / (1.0 - s_levels)
        t_levels = sigma_levels / (sigma_levels + self.config.tau_anchor)
        if not bool(torch.all(s_levels[:-1] < 1.0)):
            raise RuntimeError(f"Motion schedule contains singular s=1: {s_levels}")

        generator = torch.Generator(device=self.model.device)
        generator.manual_seed(int(sample_seed))
        epsilon = torch.randn(
            anchor_latent.shape,
            generator=generator,
            device=self.model.device,
            dtype=torch.float32,
        )
        initial_zbar_expected = anchor_latent + sigma_levels[0] * epsilon
        initial_bridge_expected = (
            anchor_latent + t_levels[0] * self.config.tau_anchor * epsilon
        )
        state = _BranchState(
            particle_id=0,
            zbar=initial_zbar_expected,
            bridge_state=(
                (1.0 - t_levels[0]) * initial_zbar_expected
                + t_levels[0] * anchor_latent
            ),
            previous_u=None,
            previous_corrected_endpoint=None,
            trace=[],
        )
        initial_u = 1.0 / t_levels[0]
        initialization_zbar_rms = _rms(state.zbar - initial_zbar_expected)
        initialization_bridge_rms = _rms(
            state.bridge_state - initial_bridge_expected
        )

        for step_index in range(self.config.steps):
            s = s_levels[step_index]
            s_next = s_levels[step_index + 1]
            sigma = sigma_levels[step_index]
            sigma_next = sigma_levels[step_index + 1]
            t = t_levels[step_index]
            t_next = t_levels[step_index + 1]
            model_timestep = model_timesteps[step_index]
            model_timestep_next = model_timesteps[step_index + 1]
            state = self._advance_branch(
                state,
                step_index=step_index,
                s=s,
                s_next=s_next,
                sigma=sigma,
                sigma_next=sigma_next,
                t=t,
                t_next=t_next,
                model_timestep=model_timestep,
                model_timestep_next=model_timestep_next,
                initial_u=initial_u,
                measurement=measurement,
                operator=operator,
                anchor_latent=anchor_latent,
            )
            with torch.no_grad():
                actual_next_clean = self.model.clean_prediction(
                    state.zbar,
                    s_next,
                    model_timestep_next,
                )
                actual_next_residual = measurement - self._measurement(
                    actual_next_clean,
                    operator,
                )
            state.trace[-1]["actual_next_measurement_rms"] = _rms(
                actual_next_residual
            )
            before = state.trace[-1]["next_linear_residual_before_rms"]
            state.trace[-1]["transport_residual_ratio"] = (
                _rms(actual_next_residual) / max(float(before), 1.0e-20)
            )

        final_latent = state.zbar
        raw_unclipped = self.model.decode_latent(final_latent).float()
        raw_clipped = raw_unclipped.clamp(-1.0, 1.0)

        eta_values = [float(row["eta_used"]) for row in state.trace]
        kernel = operator.kernel.detach().float().cpu()
        raw_measurement_rms = _rms(operator.A(raw_unclipped) - measurement)
        diagnostics = {
            "operator_name": "motion_blur_61_intensity0p5_reflect_fixed",
            "kernel_shape": list(kernel.shape),
            "kernel_sum": float(kernel.sum()),
            "kernel_min": float(kernel.min()),
            "kernel_max": float(kernel.max()),
            "kernel_nonzero_count": int((kernel != 0).sum()),
            "observation_noise": 0.005,
            "extra_source_noise": "none",
            "bridge_noise": "enabled",
            "sample_seed": int(sample_seed),
            "config": asdict(self.config),
            "scheduler_class": type(self.model.scheduler).__name__,
            "scheduler_shift": self.model.last_schedule_shift,
            "flow_s": [float(value) for value in s_levels.detach().cpu()],
            "model_timesteps": [
                float(value) for value in model_timesteps.detach().cpu()
            ],
            "additive_sigma": [
                float(value) for value in sigma_levels.detach().cpu()
            ],
            "dpf_t": [float(value) for value in t_levels.detach().cpu()],
            "initialization_zbar_rms": initialization_zbar_rms,
            "initialization_bridge_rms": initialization_bridge_rms,
            "pixel_anchor": pixel_anchor_info,
            "initial_vae_anchor_measurement_rms": initial_vae_anchor_rms,
            "used_vae_anchor_measurement_rms": used_vae_anchor_rms,
            "anchor_refine_trace": anchor_refine_trace,
            "raw_unclipped_measurement_rms": raw_measurement_rms,
            "raw_clipped_measurement_rms": _rms(
                operator.A(raw_clipped) - measurement
            ),
            "raw_unclipped_min": float(raw_unclipped.min().detach().cpu()),
            "raw_unclipped_max": float(raw_unclipped.max().detach().cpu()),
            "formal_output": "direct_decode_D_Z_t0",
            "eta_mean": float(sum(eta_values) / max(len(eta_values), 1)),
            "eta_min": float(min(eta_values)) if eta_values else 0.0,
            "eta_max": float(max(eta_values)) if eta_values else 0.0,
            "eta_hit_min_ratio": float(
                sum(value <= self.config.eta_min + 1.0e-8 for value in eta_values)
                / max(len(eta_values), 1)
            ),
            "eta_hit_max_ratio": float(
                sum(value >= self.config.eta_max - 1.0e-8 for value in eta_values)
                / max(len(eta_values), 1)
            ),
        }
        return MotionDeblurDPFResult(
            raw_unclipped=raw_unclipped.detach(),
            raw_clipped=raw_clipped.detach(),
            pixel_anchor_unclipped=pixel_anchor_unclipped.detach(),
            pixel_anchor=pixel_anchor.detach(),
            anchor_latent=anchor_latent.detach(),
            final_latent=final_latent.detach(),
            trace=state.trace,
            diagnostics=diagnostics,
        )
