from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from .model import SD35CleanPredictor
from .solver import InpaintingDPFConfig, InpaintingDPFSolver, _BranchState, _rms


class ColorizationConstraint:
    """Paper colorization map: clipped weighted RGB-to-gray observation."""

    def __init__(self, public_operator, measurement: torch.Tensor) -> None:
        self.public_operator = public_operator
        self.measurement = measurement.detach().float()
        self.weight = public_operator.weight.detach().float()

    def A(self, image: torch.Tensor) -> torch.Tensor:
        return self.public_operator.A(image).float().clamp(-0.9, 0.9)

    def At(self, residual: torch.Tensor) -> torch.Tensor:
        return residual.to(self.weight.device) * self.weight

    def anchor(self) -> torch.Tensor:
        # sum(weight) == 1, so the neutral RGB lift is exactly feasible.
        return self.measurement.repeat(1, 3, 1, 1) / self.weight.sum().clamp_min(1.0e-12)

    def pseudoinverse_lift(self, residual: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(residual.device, dtype=residual.dtype)
        return residual * weight / weight.square().sum().clamp_min(1.0e-12)

    def preserve_chroma_lift(self, residual: torch.Tensor) -> torch.Tensor:
        weight_sum = self.weight.to(residual.device, dtype=residual.dtype).sum()
        return residual.repeat(1, 3, 1, 1) / weight_sum.clamp_min(1.0e-12)

    def project(self, image: torch.Tensor, *, mode: str) -> torch.Tensor:
        residual = self.measurement.to(image.device, dtype=image.dtype) - self.A(image)
        if mode == "pseudoinverse":
            return image + self.pseudoinverse_lift(residual)
        if mode == "preserve_chroma":
            return image + self.preserve_chroma_lift(residual)
        if mode == "bounded_pseudoinverse":
            return self.bounded_pseudoinverse_project(image)
        raise ValueError(f"unknown colorization projection mode: {mode}")

    def bounded_pseudoinverse_project(
        self,
        image: torch.Tensor,
        *,
        iterations: int = 48,
    ) -> torch.Tensor:
        """Project onto A(x)=y and [-1,1]^3 by a per-pixel dual bisection."""
        if iterations <= 0:
            raise ValueError("bounded projection iterations must be positive")
        weight = self.weight.to(image.device, dtype=image.dtype)
        target = self.measurement.to(image.device, dtype=image.dtype)
        # x(lambda)=clip(image + lambda*w) is monotone in lambda because all
        # fixed benchmark weights are positive. Wide fixed brackets cover the
        # complete image range while keeping the update fully vectorized.
        lower = torch.full_like(target, -64.0)
        upper = torch.full_like(target, 64.0)
        for _ in range(iterations):
            midpoint = 0.5 * (lower + upper)
            candidate = (image + midpoint * weight).clamp(-1.0, 1.0)
            response = self.A(candidate)
            lower = torch.where(response < target, midpoint, lower)
            upper = torch.where(response < target, upper, midpoint)
        multiplier = 0.5 * (lower + upper)
        return (image + multiplier * weight).clamp(-1.0, 1.0)

    def statistics(self) -> dict[str, Any]:
        weight = self.weight.detach().cpu().flatten()
        return {
            "weights": [float(value) for value in weight],
            "weight_sum": float(weight.sum()),
            "weight_norm_sq": float(weight.square().sum()),
            "measurement_shape": list(self.measurement.shape),
        }


@dataclass
class ColorizationDPFConfig(InpaintingDPFConfig):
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
    color_anchor_mode: str = "prior_chroma_lifted"

    def validate(self) -> None:
        super().validate()
        if self.particles != 1:
            raise ValueError("the first colorization study requires particles=1")
        if self.covariance_mode != "iso" or self.linear_solver != "pcg":
            raise ValueError("the colorization candidate uses isotropic covariance with PCG")
        if self.color_anchor_mode not in {"grayscale", "prior_chroma_lifted"}:
            raise ValueError(f"unknown color anchor mode: {self.color_anchor_mode}")


@dataclass
class ColorizationDPFResult:
    raw_unclipped: torch.Tensor
    raw_clipped: torch.Tensor
    grayscale_anchor: torch.Tensor
    temporary_prior_proposal: torch.Tensor
    color_lifted_unbounded: torch.Tensor
    color_lifted_anchor: torch.Tensor
    pixel_anchor: torch.Tensor
    anchor_decoded: torch.Tensor
    anchor_latent: torch.Tensor
    final_latent: torch.Tensor
    trace: list[dict[str, Any]]
    diagnostics: dict[str, Any]


class ColorizationDPFSolver(InpaintingDPFSolver):
    """Latent DPF for the fixed clipped colorization measurement map."""

    def __init__(
        self,
        model: SD35CleanPredictor,
        config: ColorizationDPFConfig,
    ) -> None:
        config.validate()
        super().__init__(model, config)
        self.config = config

    def reconstruct(
        self,
        measurement: torch.Tensor,
        operator: ColorizationConstraint,
        *,
        sample_seed: int,
        image_shape: torch.Size = torch.Size((1, 3, 768, 768)),
    ) -> ColorizationDPFResult:
        measurement = measurement.to(self.model.device, dtype=torch.float32)
        expected_measurement_shape = (
            image_shape[0],
            1,
            image_shape[-2],
            image_shape[-1],
        )
        if tuple(measurement.shape) != tuple(expected_measurement_shape):
            raise ValueError(
                f"expected grayscale measurement {expected_measurement_shape}, "
                f"got {tuple(measurement.shape)}"
            )

        s_levels, model_timesteps = self.model.flow_schedule(
            self.config.steps,
            mode=self.config.schedule_mode,
        )
        sigma_levels = s_levels / (1.0 - s_levels)
        t_levels = sigma_levels / (sigma_levels + self.config.tau_anchor)
        if not bool(torch.all(s_levels[:-1] < 1.0)):
            raise RuntimeError(f"colorization schedule contains singular s=1: {s_levels}")

        grayscale_anchor = operator.anchor().to(self.model.device)
        grayscale_anchor_measurement_rms = _rms(
            operator.A(grayscale_anchor) - measurement
        )
        grayscale_anchor_latent = self.model.encode_image(grayscale_anchor)
        generator = torch.Generator(device=self.model.device)
        generator.manual_seed(int(sample_seed))
        epsilon = torch.randn(
            grayscale_anchor_latent.shape,
            generator=generator,
            device=self.model.device,
            dtype=torch.float32,
        )

        temporary_zbar = grayscale_anchor_latent + sigma_levels[0] * epsilon
        with torch.no_grad():
            temporary_prior_latent = self.model.clean_prediction(
                temporary_zbar,
                s_levels[0],
                model_timesteps[0],
            )
            temporary_prior_proposal = self.model.decode_latent(
                temporary_prior_latent
            ).float()
            color_lifted_unbounded = operator.project(
                temporary_prior_proposal,
                mode="pseudoinverse",
            ).float()
            color_lifted_anchor = operator.project(
                temporary_prior_proposal,
                mode="bounded_pseudoinverse",
            ).float()

        if self.config.color_anchor_mode == "prior_chroma_lifted":
            pixel_anchor = color_lifted_anchor
            initial_anchor_latent = self.model.encode_image(pixel_anchor)
        else:
            pixel_anchor = grayscale_anchor
            initial_anchor_latent = grayscale_anchor_latent
        pixel_anchor_measurement_rms = _rms(operator.A(pixel_anchor) - measurement)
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
            state = self._advance_branch(
                state,
                step_index=step_index,
                s=s_levels[step_index],
                s_next=s_levels[step_index + 1],
                sigma=sigma_levels[step_index],
                sigma_next=sigma_levels[step_index + 1],
                t=t_levels[step_index],
                t_next=t_levels[step_index + 1],
                model_timestep=model_timesteps[step_index],
                model_timestep_next=model_timesteps[step_index + 1],
                initial_u=initial_u,
                measurement=measurement,
                operator=operator,
                anchor_latent=anchor_latent,
            )

        final_latent = state.zbar
        raw_unclipped = self.model.decode_latent(final_latent).float()
        raw_clipped = raw_unclipped.clamp(-1.0, 1.0)

        eta_values = [float(row["eta_used"]) for row in state.trace]
        diagnostics = {
            "operator_name": "colorization_rgb_to_gray",
            "operator": operator.statistics(),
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
            "color_anchor_mode": self.config.color_anchor_mode,
            "grayscale_anchor_measurement_rms": grayscale_anchor_measurement_rms,
            "temporary_prior_proposal_measurement_rms": _rms(
                operator.A(temporary_prior_proposal) - measurement
            ),
            "color_lifted_unbounded_measurement_rms": _rms(
                operator.A(color_lifted_unbounded) - measurement
            ),
            "color_lifted_anchor_measurement_rms": _rms(
                operator.A(color_lifted_anchor) - measurement
            ),
            "color_lifted_anchor_out_of_range_fraction": float(
                (
                    (color_lifted_anchor < -1.0)
                    | (color_lifted_anchor > 1.0)
                )
                .float()
                .mean()
                .cpu()
            ),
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
        return ColorizationDPFResult(
            raw_unclipped=raw_unclipped.detach(),
            raw_clipped=raw_clipped.detach(),
            grayscale_anchor=grayscale_anchor.detach(),
            temporary_prior_proposal=temporary_prior_proposal.detach(),
            color_lifted_unbounded=color_lifted_unbounded.detach(),
            color_lifted_anchor=color_lifted_anchor.detach(),
            pixel_anchor=pixel_anchor.detach(),
            anchor_decoded=anchor_decoded.detach(),
            anchor_latent=anchor_latent.detach(),
            final_latent=final_latent.detach(),
            trace=state.trace,
            diagnostics=diagnostics,
        )
