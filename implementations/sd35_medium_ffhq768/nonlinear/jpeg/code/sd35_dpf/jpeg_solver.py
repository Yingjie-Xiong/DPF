from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from .jpeg_operator import JPEGIntervalOperator
from .model import SD35CleanPredictor
from .solver import (
    InpaintingDPFConfig,
    InpaintingDPFSolver,
    _BranchState,
    _rms,
)


@dataclass
class JPEGDPFConfig(InpaintingDPFConfig):
    steps: int = 10
    schedule_mode: str = "flowdps_finite"
    tau_anchor: float = 0.5
    covariance_mode: str = "iso"
    linear_solver: str = "gmres"
    linear_iterations: int = 3
    measurement_fd_rms: float = 1.0e-3
    extrapolation_mode: str = "adaptive"
    particles: int = 1
    posterior_outer_iterations: int = 1
    qf: int = 10
    max_additive_sigma: float | None = None

    def validate(self) -> None:
        super().validate()
        if self.particles != 1:
            raise ValueError("JPEG DPF currently requires particles=1")
        if self.qf != 10:
            raise ValueError("the frozen benchmark requires qf=10")
        if self.max_additive_sigma is not None and self.max_additive_sigma <= 0:
            raise ValueError("max_additive_sigma must be positive or None")


@dataclass
class JPEGDPFResult:
    raw_unclipped: torch.Tensor
    raw_clipped: torch.Tensor
    pixel_anchor: torch.Tensor
    anchor_latent: torch.Tensor
    final_latent: torch.Tensor
    trace: list[dict[str, Any]]
    diagnostics: dict[str, Any]


class JPEGDPFSolver(InpaintingDPFSolver):
    """Latent DPF with a locally linearized decoded JPEG measurement map."""

    def __init__(self, model: SD35CleanPredictor, config: JPEGDPFConfig) -> None:
        config.validate()
        super().__init__(model, config)
        self.config = config

    def _schedule(self) -> tuple[torch.Tensor, torch.Tensor]:
        requested_steps = self.config.steps
        if self.config.max_additive_sigma is not None:
            requested_steps += 1
        while True:
            s_all, timestep_all = self.model.flow_schedule(
                requested_steps,
                mode=self.config.schedule_mode,
            )
            if self.config.max_additive_sigma is None:
                return s_all, timestep_all
            positive_s = s_all[:-1]
            additive_sigma = positive_s / (1.0 - positive_s)
            valid_count = int(
                (
                    additive_sigma
                    <= self.config.max_additive_sigma + 1.0e-6
                ).sum()
            )
            if valid_count >= self.config.steps:
                break
            requested_steps += 1
            if requested_steps > self.config.steps * 8:
                raise RuntimeError("could not construct finite JPEG flow schedule")

        positive_s = s_all[:-1]
        positive_t = timestep_all[:-1]
        additive_sigma = positive_s / (1.0 - positive_s)
        valid = additive_sigma <= self.config.max_additive_sigma + 1.0e-6
        positive_s = positive_s[valid][: self.config.steps]
        positive_t = positive_t[valid][: self.config.steps]
        s_levels = torch.cat([positive_s, positive_s.new_zeros(1)])
        timesteps = torch.cat([positive_t, positive_t.new_zeros(1)])
        return s_levels, timesteps

    def reconstruct(
        self,
        saved_measurement: torch.Tensor,
        operator: JPEGIntervalOperator,
        *,
        sample_seed: int,
    ) -> JPEGDPFResult:
        saved_measurement = saved_measurement.to(
            self.model.device, dtype=torch.float32
        )
        if tuple(saved_measurement.shape) != (1, 3, 768, 768):
            raise ValueError(
                "expected saved JPEG measurement [1,3,768,768], got "
                f"{tuple(saved_measurement.shape)}"
            )

        # The decoded JPEG observation is both the paper anchor and the
        # measurement-space target of the local round-trip correction.
        target = operator.target().to(self.model.device, dtype=torch.float32)
        pixel_anchor = saved_measurement.detach().clone()
        initial_anchor_latent = self.model.encode_image(pixel_anchor)
        anchor_latent, anchor_refine_trace = self._refine_anchor(
            initial_anchor_latent,
            target,
            operator,
        )

        with torch.no_grad():
            initial_anchor_measurement_rms = _rms(
                self._measurement(initial_anchor_latent, operator) - target
            )
            used_anchor_measurement_rms = _rms(
                self._measurement(anchor_latent, operator) - target
            )

        s_levels, model_timesteps = self._schedule()
        if not bool(torch.all(s_levels[:-1] < 1.0)):
            raise RuntimeError(f"JPEG schedule contains singular s=1: {s_levels}")
        sigma_levels = s_levels / (1.0 - s_levels)
        t_levels = sigma_levels / (sigma_levels + self.config.tau_anchor)

        generator = torch.Generator(device=self.model.device)
        generator.manual_seed(int(sample_seed))
        epsilon = torch.randn(
            anchor_latent.shape,
            generator=generator,
            device=self.model.device,
            dtype=torch.float32,
        )
        initial_zbar = anchor_latent + sigma_levels[0] * epsilon
        initial_bridge = (
            (1.0 - t_levels[0]) * initial_zbar
            + t_levels[0] * anchor_latent
        )
        expected_bridge = (
            anchor_latent + t_levels[0] * self.config.tau_anchor * epsilon
        )
        state = _BranchState(
            particle_id=0,
            zbar=initial_zbar,
            bridge_state=initial_bridge,
            previous_u=None,
            previous_corrected_endpoint=None,
            trace=[],
        )
        initial_u = 1.0 / t_levels[0]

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
                measurement=target,
                operator=operator,
                anchor_latent=anchor_latent,
            )
            with torch.no_grad():
                actual_next_clean = self.model.clean_prediction(
                    state.zbar,
                    s_next,
                    model_timestep_next,
                )
                actual_next_prediction = self._measurement(
                    actual_next_clean,
                    operator,
                )
            actual_next_residual = target - actual_next_prediction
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
        diagnostics = {
            "task": "jpeg_restoration",
            "operator": "public_qf10_roundtrip_with_straight_through_local_jacobian",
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
            "initialization_zbar_rms": _rms(
                initial_zbar - (anchor_latent + sigma_levels[0] * epsilon)
            ),
            "initialization_bridge_rms": _rms(initial_bridge - expected_bridge),
            "recovered_coefficients": operator.recovered_coefficient_diagnostics(),
            "initial_vae_anchor_measurement_rms": initial_anchor_measurement_rms,
            "used_vae_anchor_measurement_rms": used_anchor_measurement_rms,
            "anchor_refine_trace": anchor_refine_trace,
            "saved_measurement": {
                **operator.interval_metrics(saved_measurement),
                **operator.coefficient_mismatch(saved_measurement),
                "roundtrip_rms": operator.roundtrip_rms(saved_measurement),
            },
            "raw_unclipped": {
                **operator.interval_metrics(raw_unclipped),
                **operator.coefficient_mismatch(raw_unclipped),
                "roundtrip_rms": operator.roundtrip_rms(raw_unclipped),
            },
            "raw_clipped": {
                **operator.interval_metrics(raw_clipped),
                **operator.coefficient_mismatch(raw_clipped),
                "roundtrip_rms": operator.roundtrip_rms(raw_clipped),
            },
            "formal_output": "direct_decode_D_Z_t0",
            "raw_unclipped_min": float(raw_unclipped.min().detach().cpu()),
            "raw_unclipped_max": float(raw_unclipped.max().detach().cpu()),
            "raw_output_clip_fraction": float(
                ((raw_unclipped < -1.0) | (raw_unclipped > 1.0))
                .float()
                .mean()
                .detach()
                .cpu()
            ),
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
        return JPEGDPFResult(
            raw_unclipped=raw_unclipped.detach(),
            raw_clipped=raw_clipped.detach(),
            pixel_anchor=pixel_anchor.detach(),
            anchor_latent=anchor_latent.detach(),
            final_latent=final_latent.detach(),
            trace=state.trace,
            diagnostics=diagnostics,
        )
