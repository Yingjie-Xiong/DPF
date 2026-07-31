from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from .model import SD35CleanPredictor
from .solver import InpaintingDPFConfig, InpaintingDPFSolver, _BranchState, _rms


CS_SAMPLE_COUNT = 147456


@dataclass
class CSDPFConfig(InpaintingDPFConfig):
    steps: int = 10
    schedule_mode: str = "flowdps_finite"
    tau_anchor: float = 0.5
    particles: int = 1
    anchor_refine_steps: int = 0

    def validate(self) -> None:
        super().validate()
        if self.particles != 1:
            raise ValueError("the first-round CS solver requires particles=1")
        if self.anchor_refine_steps != 0:
            raise ValueError("the first-round CS solver disables anchor refinement")


@dataclass
class CSDPFResult:
    raw_unclipped: torch.Tensor
    raw_clipped: torch.Tensor
    pixel_anchor: torch.Tensor
    anchor_latent: torch.Tensor
    final_latent: torch.Tensor
    trace: list[dict[str, Any]]
    diagnostics: dict[str, Any]


class CSDPFSolver(InpaintingDPFSolver):
    """Latent SD3.5 DPF for packed variable-density partial Fourier CS."""

    def __init__(self, model: SD35CleanPredictor, config: CSDPFConfig) -> None:
        config.validate()
        super().__init__(model, config)
        self.config = config

    def _measurement_vjp(
        self,
        base_latent: torch.Tensor,
        weights: torch.Tensor,
        operator,
    ) -> torch.Tensor:
        """Apply J_D^T A^* with the real inner product on complex measurements."""
        base = base_latent.detach().float().requires_grad_(True)
        pixel_weights = operator.At(weights).detach().float()
        with torch.enable_grad():
            decoded = self.model.decode_latent(base)
            response = torch.autograd.grad(
                decoded,
                base,
                grad_outputs=pixel_weights,
                create_graph=False,
                retain_graph=False,
            )[0]
        return response.detach().float()

    def reconstruct(
        self,
        measurement: torch.Tensor,
        operator,
        *,
        sample_seed: int,
        image_shape: torch.Size = torch.Size((1, 3, 768, 768)),
    ) -> CSDPFResult:
        measurement = measurement.to(self.model.device, dtype=torch.complex64)
        if tuple(measurement.shape[-2:]) != (3, CS_SAMPLE_COUNT):
            raise ValueError(
                "expected packed CS measurement [B,3,147456], got "
                f"{tuple(measurement.shape)}"
            )
        for method in ("A", "At"):
            if not hasattr(operator, method):
                raise TypeError(f"CS operator is missing required method {method}")

        pixel_anchor = operator.At(measurement).float()
        if tuple(pixel_anchor.shape) != tuple(image_shape):
            raise ValueError(
                f"CS anchor shape {tuple(pixel_anchor.shape)} != {tuple(image_shape)}"
            )
        anchor_latent = self.model.encode_image(pixel_anchor)
        with torch.no_grad():
            pixel_anchor_residual = _rms(operator.A(pixel_anchor) - measurement)
            vae_anchor_residual = _rms(
                self._measurement(anchor_latent, operator) - measurement
            )

        s_levels, model_timesteps = self.model.flow_schedule(
            self.config.steps,
            mode=self.config.schedule_mode,
        )
        sigma_levels = s_levels / (1.0 - s_levels)
        t_levels = sigma_levels / (sigma_levels + self.config.tau_anchor)
        if not bool(torch.all(s_levels[:-1] < 1.0)):
            raise RuntimeError(f"CS schedule contains singular s=1: {s_levels}")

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
            "operator_name": "variable_density_partial_fourier_25pct_v1",
            "measurement_dtype": str(measurement.dtype),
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
            "pixel_anchor_measurement_rms": pixel_anchor_residual,
            "vae_anchor_measurement_rms": vae_anchor_residual,
            "pixel_anchor_min": float(pixel_anchor.min().detach().cpu()),
            "pixel_anchor_max": float(pixel_anchor.max().detach().cpu()),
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
        return CSDPFResult(
            raw_unclipped=raw_unclipped.detach(),
            raw_clipped=raw_clipped.detach(),
            pixel_anchor=pixel_anchor.detach(),
            anchor_latent=anchor_latent.detach(),
            final_latent=final_latent.detach(),
            trace=state.trace,
            diagnostics=diagnostics,
        )
