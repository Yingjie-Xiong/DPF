from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from .model import SD35CleanPredictor
from .solver import (
    InpaintingDPFConfig,
    InpaintingDPFSolver,
    _BranchState,
    _rms,
)


class HDRClipConstraint:
    """A(x)=clip(2x,-1,1) measurement map backed by the public operator."""

    def __init__(self, public_operator, measurement: torch.Tensor) -> None:
        self.public_operator = public_operator
        self.measurement = measurement.detach().float()

    def A(self, image: torch.Tensor) -> torch.Tensor:
        return self.public_operator.A(image).float()

    def anchor(self) -> torch.Tensor:
        return (self.measurement / 2.0).float()

    def saturation_statistics(self) -> dict[str, float]:
        y = self.measurement
        return {
            "positive_saturated_ratio": float((y >= 1.0).float().mean().cpu()),
            "negative_saturated_ratio": float((y <= -1.0).float().mean().cpu()),
            "unsaturated_ratio": float((y.abs() < 1.0).float().mean().cpu()),
        }


@dataclass
class HDRDPFConfig(InpaintingDPFConfig):
    steps: int = 10
    schedule_mode: str = "flowdps_finite"
    tau_anchor: float = 0.5
    covariance_mode: str = "iso"
    linear_solver: str = "pcg"
    linear_iterations: int = 3
    extrapolation_mode: str = "adaptive"
    particles: int = 1
    posterior_outer_iterations: int = 1
    transport_residual_gating: bool = False
    transport_backtracking_steps: int = 4

    def validate(self) -> None:
        super().validate()
        if self.particles != 1:
            raise ValueError("HDR currently requires particles=1")
        if self.covariance_mode != "iso" or self.linear_solver != "pcg":
            raise ValueError("the HDR candidate uses isotropic covariance with PCG")


@dataclass
class HDRDPFResult:
    raw_unclipped: torch.Tensor
    raw_clipped: torch.Tensor
    pixel_anchor: torch.Tensor
    anchor_decoded: torch.Tensor
    anchor_latent: torch.Tensor
    final_latent: torch.Tensor
    trace: list[dict[str, Any]]
    diagnostics: dict[str, Any]


class HDRDPFSolver(InpaintingDPFSolver):
    """Latent DPF for the fixed HDR clipping operator."""

    def __init__(self, model: SD35CleanPredictor, config: HDRDPFConfig) -> None:
        config.validate()
        super().__init__(model, config)
        self.config = config

    def reconstruct(
        self,
        measurement: torch.Tensor,
        operator: HDRClipConstraint,
        *,
        sample_seed: int,
        image_shape: torch.Size = torch.Size((1, 3, 768, 768)),
    ) -> HDRDPFResult:
        measurement = measurement.to(self.model.device, dtype=torch.float32)
        if tuple(measurement.shape) != tuple(image_shape):
            raise ValueError(
                f"expected a full-resolution HDR measurement {tuple(image_shape)}, "
                f"got {tuple(measurement.shape)}"
            )

        pixel_anchor = operator.anchor().to(self.model.device)
        pixel_anchor_measurement_rms = _rms(operator.A(pixel_anchor) - measurement)
        initial_anchor_latent = self.model.encode_image(pixel_anchor)
        anchor_latent, anchor_refine_trace = self._refine_anchor(
            initial_anchor_latent,
            measurement,
            operator,
        )
        with torch.no_grad():
            anchor_decoded = self.model.decode_latent(anchor_latent).float()
            anchor_decoded_measurement_rms = _rms(
                operator.A(anchor_decoded) - measurement
            )

        s_levels, model_timesteps = self.model.flow_schedule(
            self.config.steps,
            mode=self.config.schedule_mode,
        )
        sigma_levels = s_levels / (1.0 - s_levels)
        t_levels = sigma_levels / (sigma_levels + self.config.tau_anchor)
        if not bool(torch.all(s_levels[:-1] < 1.0)):
            raise RuntimeError(f"HDR schedule contains singular s=1: {s_levels}")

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
            step_args = {
                "step_index": step_index,
                "s": s_levels[step_index],
                "s_next": s_levels[step_index + 1],
                "sigma": sigma_levels[step_index],
                "sigma_next": sigma_levels[step_index + 1],
                "t": t_levels[step_index],
                "t_next": t_levels[step_index + 1],
                "model_timestep": model_timesteps[step_index],
                "model_timestep_next": model_timesteps[step_index + 1],
                "initial_u": initial_u,
                "measurement": measurement,
                "operator": operator,
                "anchor_latent": anchor_latent,
            }
            state = self._advance_branch(state, **step_args)

        final_latent = state.zbar
        raw_unclipped = self.model.decode_latent(final_latent).float()
        raw_clipped = raw_unclipped.clamp(-1.0, 1.0)

        eta_values = [float(row["eta_used"]) for row in state.trace]
        diagnostics = {
            "operator_name": "hdr_clip_scale_0p5",
            "observation_noise": 0.005,
            "extra_source_noise": "none",
            "bridge_noise": "enabled",
            "sample_seed": int(sample_seed),
            "config": asdict(self.config),
            "saturation": operator.saturation_statistics(),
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
            "pixel_anchor_measurement_rms": pixel_anchor_measurement_rms,
            "anchor_decoded_measurement_rms": anchor_decoded_measurement_rms,
            "anchor_refine_trace": anchor_refine_trace,
            "raw_unclipped_measurement_rms": _rms(
                operator.A(raw_unclipped) - measurement
            ),
            "raw_clipped_measurement_rms": _rms(
                operator.A(raw_clipped) - measurement
            ),
            "raw_unclipped_min": float(raw_unclipped.min().detach().cpu()),
            "raw_unclipped_max": float(raw_unclipped.max().detach().cpu()),
            "eta_mean": float(sum(eta_values) / max(len(eta_values), 1)),
            "eta_min": float(min(eta_values)) if eta_values else 0.0,
            "eta_max": float(max(eta_values)) if eta_values else 0.0,
            "nonzero_alpha_steps": int(
                sum(abs(float(row["alpha"])) > 1.0e-12 for row in state.trace)
            ),
            "formal_output": "direct_decode_D_Z_t0",
        }
        return HDRDPFResult(
            raw_unclipped=raw_unclipped.detach(),
            raw_clipped=raw_clipped.detach(),
            pixel_anchor=pixel_anchor.detach(),
            anchor_decoded=anchor_decoded.detach(),
            anchor_latent=anchor_latent.detach(),
            final_latent=final_latent.detach(),
            trace=state.trace,
            diagnostics=diagnostics,
        )
