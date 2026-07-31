from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .linear_solvers import truncated_pcg
from .model import SD35CleanPredictor
from .solver import (
    InpaintingDPFConfig,
    InpaintingDPFSolver,
    _BranchState,
    _rms,
)


@dataclass
class SRDPFConfig(InpaintingDPFConfig):
    steps: int = 10
    schedule_mode: str = "flowdps_finite"
    tau_anchor: float = 0.5
    extrapolation_mode: str = "adaptive"
    particles: int = 1
    anchor_refine_steps: int = 0
    anchor_epsilon: float = 1.0e-6
    anchor_cg_iterations: int = 100
    anchor_cg_tolerance: float = 1.0e-6

    def validate(self) -> None:
        super().validate()
        if self.particles != 1:
            raise ValueError("the frozen first-round SR solver requires particles=1")
        if self.anchor_refine_steps != 0:
            raise ValueError("the frozen first-round SR solver disables anchor refinement")
        if self.anchor_epsilon < 0:
            raise ValueError("pixel anchor damping must be nonnegative")
        if self.anchor_cg_iterations <= 0:
            raise ValueError("pixel anchor CG iterations must be positive")
        if self.anchor_cg_tolerance < 0:
            raise ValueError("pixel anchor CG tolerance must be nonnegative")


@dataclass
class SRDPFResult:
    raw_unclipped: torch.Tensor
    raw_clipped: torch.Tensor
    pixel_anchor: torch.Tensor
    anchor_latent: torch.Tensor
    final_latent: torch.Tensor
    trace: list[dict[str, Any]]
    diagnostics: dict[str, Any]


class SRDPFSolver(InpaintingDPFSolver):
    """Latent DPF with an exact-adjoint cubic x12 SR observation map."""

    def __init__(self, model: SD35CleanPredictor, config: SRDPFConfig) -> None:
        config.validate()
        super().__init__(model, config)
        self.config = config

    def _pixel_adjoint(
        self,
        value: torch.Tensor,
        operator,
        image_shape: torch.Size,
    ) -> torch.Tensor:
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
                create_graph=False,
                retain_graph=False,
            )[0]
        return response.detach().float()

    def _solve_pixel_normal(
        self,
        rhs: torch.Tensor,
        operator,
        image_shape: torch.Size,
        *,
        epsilon: float,
        iterations: int,
        tolerance: float,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        def system(value: torch.Tensor) -> torch.Tensor:
            adjoint = self._pixel_adjoint(value, operator, image_shape)
            return operator.A(adjoint).float() + epsilon * value.float()

        solution, info = truncated_pcg(
            system,
            rhs.float(),
            iterations=iterations,
            tolerance=tolerance,
        )
        info = dict(info)
        info.update(
            {
                "epsilon": float(epsilon),
                "requested_iterations": int(iterations),
                "requested_relative_tolerance": float(tolerance),
                "rhs_rms": _rms(rhs),
                "true_residual_rms": _rms(rhs.float() - system(solution)),
            }
        )
        return solution.float(), info

    def _pixel_anchor(
        self,
        measurement: torch.Tensor,
        operator,
        image_shape: torch.Size,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        upsampled = F.interpolate(
            measurement.float(),
            size=image_shape[-2:],
            mode="bicubic",
            align_corners=False,
        )
        residual = measurement.float() - operator.A(upsampled).float()
        weights, solve_info = self._solve_pixel_normal(
            residual,
            operator,
            image_shape,
            epsilon=self.config.anchor_epsilon,
            iterations=self.config.anchor_cg_iterations,
            tolerance=self.config.anchor_cg_tolerance,
        )
        anchor = upsampled + self._pixel_adjoint(weights, operator, image_shape)
        return anchor.float(), {
            "upsampled_measurement_rms": _rms(operator.A(upsampled) - measurement),
            "pixel_anchor_measurement_rms": _rms(operator.A(anchor) - measurement),
            "solve": solve_info,
            "anchor_min": float(anchor.min().detach().cpu()),
            "anchor_max": float(anchor.max().detach().cpu()),
        }

    def reconstruct(
        self,
        measurement: torch.Tensor,
        operator,
        *,
        sample_seed: int,
        image_shape: torch.Size = torch.Size((1, 3, 768, 768)),
    ) -> SRDPFResult:
        measurement = measurement.to(self.model.device, dtype=torch.float32)
        if tuple(measurement.shape[-2:]) != (64, 64):
            raise ValueError(
                f"expected the frozen cubic x12 64x64 measurement, got {measurement.shape}"
            )

        pixel_anchor, pixel_anchor_info = self._pixel_anchor(
            measurement, operator, image_shape
        )
        anchor_latent = self.model.encode_image(pixel_anchor)
        with torch.no_grad():
            vae_anchor_measurement_rms = _rms(
                self._measurement(anchor_latent, operator) - measurement
            )

        s_levels, model_timesteps = self.model.flow_schedule(
            self.config.steps,
            mode=self.config.schedule_mode,
        )
        sigma_levels = s_levels / (1.0 - s_levels)
        t_levels = sigma_levels / (sigma_levels + self.config.tau_anchor)
        if not bool(torch.all(s_levels[:-1] < 1.0)):
            raise RuntimeError(f"SR schedule contains singular s=1: {s_levels}")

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
                    state.zbar, s_next, model_timestep_next
                )
                actual_next_residual = measurement - self._measurement(
                    actual_next_clean, operator
                )
            state.trace[-1]["actual_next_measurement_rms"] = _rms(
                actual_next_residual
            )

        final_latent = state.zbar
        raw_unclipped = self.model.decode_latent(final_latent).float()
        raw_clipped = raw_unclipped.clamp(-1.0, 1.0)

        eta_values = [float(row["eta_used"]) for row in state.trace]
        diagnostics = {
            "operator_name": "sr_cubic_x12",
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
            "vae_anchor_measurement_rms": vae_anchor_measurement_rms,
            "raw_unclipped_measurement_rms": _rms(
                operator.A(raw_unclipped) - measurement
            ),
            "raw_clipped_measurement_rms": _rms(
                operator.A(raw_clipped) - measurement
            ),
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
        return SRDPFResult(
            raw_unclipped=raw_unclipped.detach(),
            raw_clipped=raw_clipped.detach(),
            pixel_anchor=pixel_anchor.detach(),
            anchor_latent=anchor_latent.detach(),
            final_latent=final_latent.detach(),
            trace=state.trace,
            diagnostics=diagnostics,
        )
