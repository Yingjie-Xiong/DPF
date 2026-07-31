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


@dataclass
class NonlinearDeblurDPFConfig(InpaintingDPFConfig):
    steps: int = 10
    schedule_mode: str = "flowdps_finite"
    tau_anchor: float = 0.5
    covariance_mode: str = "iso"
    linear_solver: str = "gmres"
    linear_iterations: int = 5
    measurement_fd_rms: float = 1.0e-2
    extrapolation_mode: str = "adaptive"
    particles: int = 1
    posterior_outer_iterations: int = 1
    operator_linearization_mode: str = "clamped"
    measurement_jvp_mode: str = "central_fd"
    max_additive_sigma: float | None = None

    def validate(self) -> None:
        super().validate()
        if self.particles != 1:
            raise ValueError("Nonlinear deblur currently requires particles=1")
        if self.covariance_mode == "iso" and self.linear_solver not in {
            "pcg",
            "gmres",
        }:
            raise ValueError("isotropic covariance requires PCG or GMRES")
        if self.covariance_mode != "iso" and self.linear_solver == "pcg":
            raise ValueError("non-PSD Tweedie actions must not use PCG")
        if self.operator_linearization_mode not in {"clamped", "unclamped"}:
            raise ValueError(
                "operator_linearization_mode must be clamped or unclamped"
            )
        if self.measurement_jvp_mode not in {"exact_forward_ad", "central_fd"}:
            raise ValueError(
                "measurement_jvp_mode must be exact_forward_ad or central_fd"
            )
        if self.max_additive_sigma is not None and self.max_additive_sigma <= 0.0:
            raise ValueError("max_additive_sigma must be positive or None")


@dataclass
class NonlinearDeblurDPFResult:
    raw_unclipped: torch.Tensor
    raw_clipped: torch.Tensor
    pixel_anchor: torch.Tensor
    anchor_latent: torch.Tensor
    final_latent: torch.Tensor
    trace: list[dict[str, Any]]
    diagnostics: dict[str, Any]


class NonlinearDeblurDPFSolver(InpaintingDPFSolver):
    """Latent DPF for the frozen full-image 768x768 BKSE operator."""

    def __init__(
        self,
        model: SD35CleanPredictor,
        config: NonlinearDeblurDPFConfig,
    ) -> None:
        config.validate()
        super().__init__(model, config)
        self.config = config

    def _measurement(self, latent: torch.Tensor, operator) -> torch.Tensor:
        """The formal benchmark map always includes the BKSE output clamp."""
        decoded = self.model.decode_latent(latent).float()
        return operator.forward(decoded, skip_clamp=False).float()

    def _linearized_measurement(
        self,
        latent: torch.Tensor,
        operator,
    ) -> torch.Tensor:
        decoded = self.model.decode_latent(latent).float()
        skip_clamp = self.config.operator_linearization_mode == "unclamped"
        return operator.forward(decoded, skip_clamp=skip_clamp).float()

    def _measurement_vjp(
        self,
        base_latent: torch.Tensor,
        weights: torch.Tensor,
        operator,
    ) -> torch.Tensor:
        base = base_latent.detach().float().requires_grad_(True)
        with torch.enable_grad(), torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_math=True,
            enable_mem_efficient=False,
        ):
            prediction = self._linearized_measurement(base, operator)
            response = torch.autograd.grad(
                prediction,
                base,
                grad_outputs=weights.float(),
                create_graph=False,
                retain_graph=False,
            )[0]
        return response.detach().float()

    def _measurement_jvp(
        self,
        base_latent: torch.Tensor,
        direction: torch.Tensor,
        operator,
    ) -> torch.Tensor:
        base = base_latent.detach().float()
        tangent = direction.detach().float()
        rms = tangent.square().mean().sqrt()
        if float(rms) < 1.0e-20:
            return torch.zeros_like(self._linearized_measurement(base, operator))
        if self.config.measurement_jvp_mode == "exact_forward_ad":
            with torch.no_grad(), torch.backends.cuda.sdp_kernel(
                enable_flash=False,
                enable_math=True,
                enable_mem_efficient=False,
            ):
                _, response = torch.func.jvp(
                    lambda value: self._linearized_measurement(value, operator),
                    (base,),
                    (tangent,),
                )
            return response.detach().float()
        step = self.config.measurement_fd_rms / float(rms)
        with torch.no_grad():
            plus = self._linearized_measurement(base + step * tangent, operator)
            minus = self._linearized_measurement(base - step * tangent, operator)
        return ((plus - minus) / (2.0 * step)).float()

    def reconstruct(
        self,
        measurement: torch.Tensor,
        operator,
        *,
        sample_seed: int,
    ) -> NonlinearDeblurDPFResult:
        measurement = measurement.to(self.model.device, dtype=torch.float32)
        expected_shape = (1, 3, 768, 768)
        if tuple(measurement.shape) != expected_shape:
            raise ValueError(
                f"expected nonlinear measurement {expected_shape}, "
                f"got {tuple(measurement.shape)}"
            )

        pixel_anchor = measurement.detach().clone()
        initial_anchor_latent = self.model.encode_image(pixel_anchor)
        anchor_latent, anchor_refine_trace = self._refine_anchor(
            initial_anchor_latent,
            measurement,
            operator,
        )
        with torch.no_grad():
            initial_anchor_rms = _rms(
                self._measurement(initial_anchor_latent, operator) - measurement
            )
            used_anchor_rms = _rms(
                self._measurement(anchor_latent, operator) - measurement
            )

        # A shifted FlowMatch grid can start above the task's finite additive
        # noise cap. Ask for one extra scheduler level, then filter paired
        # (flow time, model timestep) entries without synthesizing timesteps.
        requested_steps = self.config.steps
        if self.config.max_additive_sigma is not None:
            requested_steps += 1
        while True:
            s_levels_all, model_timesteps_all = self.model.flow_schedule(
                requested_steps,
                mode=self.config.schedule_mode,
            )
            if self.config.max_additive_sigma is None:
                break
            candidate_s = s_levels_all[:-1]
            candidate_sigma = candidate_s / (1.0 - candidate_s)
            count_below_cap = int(
                (candidate_sigma <= self.config.max_additive_sigma + 1.0e-6).sum()
            )
            if count_below_cap >= self.config.steps:
                break
            requested_steps += 1
            if requested_steps > self.config.steps * 8:
                raise RuntimeError(
                    "could not construct enough paired scheduler levels below "
                    f"additive sigma cap {self.config.max_additive_sigma}"
                )
        if self.config.max_additive_sigma is None:
            s_levels = s_levels_all
            model_timesteps = model_timesteps_all
        else:
            positive_s = s_levels_all[:-1]
            positive_t = model_timesteps_all[:-1]
            positive_sigma = positive_s / (1.0 - positive_s)
            valid = positive_sigma <= self.config.max_additive_sigma + 1.0e-6
            positive_s = positive_s[valid]
            positive_t = positive_t[valid]
            if positive_s.numel() < self.config.steps:
                raise RuntimeError(
                    "scheduler did not provide enough levels below additive "
                    f"sigma cap {self.config.max_additive_sigma}"
                )
            positive_s = positive_s[: self.config.steps]
            positive_t = positive_t[: self.config.steps]
            s_levels = torch.cat([positive_s, positive_s.new_zeros(1)])
            model_timesteps = torch.cat(
                [positive_t, positive_t.new_zeros(1)]
            )
        sigma_levels = s_levels / (1.0 - s_levels)
        t_levels = sigma_levels / (sigma_levels + self.config.tau_anchor)
        if not bool(torch.all(s_levels[:-1] < 1.0)):
            raise RuntimeError(f"Nonlinear schedule contains singular s=1: {s_levels}")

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
        with torch.no_grad():
            formal_raw = operator.forward(raw_unclipped, skip_clamp=False).float()
            formal_clipped = operator.forward(raw_clipped, skip_clamp=False).float()
            bkse_raw = operator.forward(raw_unclipped, skip_clamp=True).float()

        eta_values = [float(row["eta_used"]) for row in state.trace]
        kernel = operator.inner.random_kernel.detach().float().cpu()
        diagnostics = {
            "operator_name": "bkse_full_768_fresh_gaussian_6x6_v1",
            "operator_linearization_mode": self.config.operator_linearization_mode,
            "measurement_jvp_mode": self.config.measurement_jvp_mode,
            "kernel_shape": list(kernel.shape),
            "kernel_mean": float(kernel.mean()),
            "kernel_std": float(kernel.std()),
            "kernel_min": float(kernel.min()),
            "kernel_max": float(kernel.max()),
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
            "initial_vae_anchor_measurement_rms": initial_anchor_rms,
            "used_vae_anchor_measurement_rms": used_anchor_rms,
            "anchor_refine_trace": anchor_refine_trace,
            "raw_unclipped_measurement_rms": _rms(formal_raw - measurement),
            "raw_clipped_measurement_rms": _rms(formal_clipped - measurement),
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
            "bkse_preclamp_saturation_fraction": float(
                ((bkse_raw < -1.0) | (bkse_raw > 1.0))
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
        return NonlinearDeblurDPFResult(
            raw_unclipped=raw_unclipped.detach(),
            raw_clipped=raw_clipped.detach(),
            pixel_anchor=pixel_anchor.detach(),
            anchor_latent=anchor_latent.detach(),
            final_latent=final_latent.detach(),
            trace=state.trace,
            diagnostics=diagnostics,
        )
