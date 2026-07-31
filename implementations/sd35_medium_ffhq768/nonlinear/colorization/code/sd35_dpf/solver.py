from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .linear_solvers import truncated_bicgstab, truncated_gmres, truncated_pcg
from .model import SD35CleanPredictor


def _rms(value: torch.Tensor) -> float:
    return float(value.detach().float().square().mean().sqrt().cpu())


def _per_sample_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.float() * b.float()).flatten(1).sum(dim=1)


def _expanded_mask(mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    mask = mask.to(reference.device, dtype=reference.dtype)
    if mask.shape[1] == 1 and reference.shape[1] != 1:
        mask = mask.expand(-1, reference.shape[1], -1, -1)
    return torch.broadcast_to(mask, reference.shape)


@dataclass
class InpaintingDPFConfig:
    steps: int = 10
    schedule_mode: str = "flowdps_finite"
    tau_anchor: float = 0.5
    covariance_mode: str = "tweedie_fd_xs"
    linear_solver: str = "auto"
    linear_iterations: int = 3
    linear_tolerance: float = 0.0
    # Diagonal observation covariance Sigma_y for sigma_y=0.005.
    epsilon_post: float = 2.5e-5
    epsilon_eta: float = 1.0e-8
    epsilon_beta: float = 1.0e-8
    eta_min: float = 0.0
    eta_max: float = 2.0
    eta_schedule_mode: str = "constant"
    eta_switch_s: float = 0.3
    eta_low_max: float = 0.5
    transport_residual_gating: bool = False
    transport_backtracking_steps: int = 4
    extrapolation_mode: str = "adaptive"
    covariance_fd_rms: float = 1.0e-3
    covariance_fd_xs_rms: float = 1.0e-2
    measurement_fd_rms: float = 1.0e-3
    anchor_refine_steps: int = 0
    anchor_refine_lr: float = 0.1
    anchor_refine_weight: float = 1.0e-3
    anchor_mode: str = "backprojection"
    harmonic_iterations: int = 512
    particles: int = 1
    particle_select_s: float = 0.5
    particle_seed_stride: int = 1_000_003
    particle_score_mode: str = "observed_rms"
    particle_boundary_width: int = 1
    posterior_outer_iterations: int = 1
    iterated_gn_s_min: float = 0.3
    iterated_gn_s_max: float = 0.7
    iterated_gn_backtracking_steps: int = 4

    def validate(self) -> None:
        if self.steps <= 0:
            raise ValueError("steps must be positive")
        if self.schedule_mode not in {
            "custom_finite",
            "scheduler_finite",
            "flowdps_finite",
        }:
            raise ValueError(f"unsupported schedule_mode: {self.schedule_mode}")
        if self.tau_anchor <= 0:
            raise ValueError("tau_anchor must be positive")
        if self.covariance_mode not in {
            "iso",
            "tweedie_jvp",
            "tweedie_fd",
            "tweedie_fd_xs",
        }:
            raise ValueError(f"unsupported covariance_mode: {self.covariance_mode}")
        if self.covariance_fd_xs_rms <= 0:
            raise ValueError("covariance_fd_xs_rms must be positive")
        if self.linear_solver not in {"auto", "pcg", "bicgstab", "gmres"}:
            raise ValueError(f"unsupported linear_solver: {self.linear_solver}")
        if self.linear_iterations <= 0:
            raise ValueError("linear_iterations must be positive")
        if self.eta_schedule_mode not in {"constant", "late_cap"}:
            raise ValueError(
                f"unsupported eta_schedule_mode: {self.eta_schedule_mode}"
            )
        if not 0.0 <= self.eta_switch_s <= 1.0:
            raise ValueError("eta_switch_s must lie in [0, 1]")
        if self.eta_min > self.eta_max:
            raise ValueError("eta_min must not exceed eta_max")
        if self.eta_low_max < self.eta_min:
            raise ValueError("eta_low_max must not be below eta_min")
        if self.transport_backtracking_steps <= 0:
            raise ValueError("transport_backtracking_steps must be positive")
        if self.extrapolation_mode not in {"none", "adaptive"}:
            raise ValueError(
                f"unsupported extrapolation_mode: {self.extrapolation_mode}"
            )
        if self.epsilon_beta <= 0:
            raise ValueError("epsilon_beta must be positive")
        if self.anchor_mode not in {"backprojection", "harmonic"}:
            raise ValueError(f"unsupported anchor_mode: {self.anchor_mode}")
        if self.harmonic_iterations <= 0:
            raise ValueError("harmonic_iterations must be positive")
        if self.particles <= 0:
            raise ValueError("particles must be positive")
        if not 0.0 <= self.particle_select_s <= 1.0:
            raise ValueError("particle_select_s must lie in [0, 1]")
        if self.particle_seed_stride <= 0:
            raise ValueError("particle_seed_stride must be positive")
        if self.particle_score_mode not in {
            "global_rms",
            "observed_rms",
            "boundary_rms",
            "hybrid_rms",
        }:
            raise ValueError(
                f"unsupported particle_score_mode: {self.particle_score_mode}"
            )
        if self.particle_boundary_width <= 0:
            raise ValueError("particle_boundary_width must be positive")
        if self.posterior_outer_iterations <= 0:
            raise ValueError("posterior_outer_iterations must be positive")
        if not 0.0 <= self.iterated_gn_s_min <= self.iterated_gn_s_max <= 1.0:
            raise ValueError("iterated GN s range must lie in [0, 1]")
        if self.iterated_gn_backtracking_steps <= 0:
            raise ValueError("iterated_gn_backtracking_steps must be positive")


@dataclass
class InpaintingDPFResult:
    raw: torch.Tensor
    anchor: torch.Tensor
    anchor_latent: torch.Tensor
    final_latent: torch.Tensor
    trace: list[dict[str, Any]]
    diagnostics: dict[str, Any]


@dataclass
class _BranchState:
    particle_id: int
    zbar: torch.Tensor
    bridge_state: torch.Tensor
    previous_u: torch.Tensor | None
    previous_corrected_endpoint: torch.Tensor | None
    trace: list[dict[str, Any]]


class InpaintingDPFSolver:
    def __init__(self, model: SD35CleanPredictor, config: InpaintingDPFConfig) -> None:
        config.validate()
        self.model = model
        self.config = config

    def _measurement(self, latent: torch.Tensor, operator) -> torch.Tensor:
        return operator.A(self.model.decode_latent(latent).float()).float()

    def _harmonic_anchor(
        self,
        backprojection: torch.Tensor,
        observed_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Construct a deterministic smooth feasible lift of an inpainting observation."""
        image = backprojection.detach().float()
        mask = observed_mask.detach().to(image.device, dtype=image.dtype)
        if mask.shape[1] == 1 and image.shape[1] != 1:
            mask = mask.expand(-1, image.shape[1], -1, -1)
        if mask.shape != image.shape:
            mask = torch.broadcast_to(mask, image.shape)

        height, width = image.shape[-2:]
        observed_count = mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
        observed_mean = (image * mask).sum(dim=(-2, -1), keepdim=True) / observed_count
        filled = mask * image + (1.0 - mask) * observed_mean

        sizes: list[tuple[int, int]] = []
        for divisor in (8, 4, 2, 1):
            size = (max(1, height // divisor), max(1, width // divisor))
            if not sizes or size != sizes[-1]:
                sizes.append(size)
        iterations_per_level = max(1, self.config.harmonic_iterations // len(sizes))

        for size in sizes:
            level_image = F.interpolate(image, size=size, mode="nearest")
            level_mask = F.interpolate(mask, size=size, mode="nearest")
            filled = F.interpolate(
                filled, size=size, mode="bilinear", align_corners=False
            )
            filled = level_mask * level_image + (1.0 - level_mask) * filled
            for _ in range(iterations_per_level):
                padded = F.pad(filled, (1, 1, 1, 1), mode="replicate")
                neighbors = 0.25 * (
                    padded[..., 1:-1, :-2]
                    + padded[..., 1:-1, 2:]
                    + padded[..., :-2, 1:-1]
                    + padded[..., 2:, 1:-1]
                )
                filled = level_mask * level_image + (1.0 - level_mask) * neighbors

        return mask * image + (1.0 - mask) * filled

    def _measurement_vjp(
        self,
        base_latent: torch.Tensor,
        weights: torch.Tensor,
        operator,
    ) -> torch.Tensor:
        base = base_latent.detach().float().requires_grad_(True)
        with torch.enable_grad():
            prediction = self._measurement(base, operator)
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
        if float(rms) < 1e-20:
            return torch.zeros_like(self._measurement(base, operator))
        step = self.config.measurement_fd_rms / float(rms)
        # A centered JVP avoids the reverse-over-reverse VAE graph, which does
        # not fit at 768x768 on a 24 GB device. J^T below remains an exact VJP.
        with torch.no_grad():
            plus = self._measurement(base + step * tangent, operator)
            minus = self._measurement(base - step * tangent, operator)
        return ((plus - minus) / (2.0 * step)).float()

    def _covariance_apply(
        self,
        zbar_sigma: torch.Tensor,
        direction: torch.Tensor,
        *,
        s: torch.Tensor,
        sigma: torch.Tensor,
        model_timestep: torch.Tensor,
    ) -> torch.Tensor:
        scale = float(sigma.detach().cpu()) ** 2
        if self.config.covariance_mode == "iso":
            return scale * direction.float()
        if self.config.covariance_mode == "tweedie_jvp":
            action = self.model.clean_jvp(
                zbar_sigma, direction, s, model_timestep
            )
        elif self.config.covariance_mode == "tweedie_fd":
            action = self.model.clean_fd(
                zbar_sigma,
                direction,
                s,
                perturbation_rms=self.config.covariance_fd_rms,
                model_timestep=model_timestep,
            )
        else:
            action = self.model.clean_fd_xs(
                zbar_sigma,
                direction,
                s,
                perturbation_rms_xs=self.config.covariance_fd_xs_rms,
                model_timestep=model_timestep,
            )
        return scale * action.float()

    def _posterior_direction(
        self,
        zbar_sigma: torch.Tensor,
        mu_prior: torch.Tensor,
        residual: torch.Tensor,
        operator,
        *,
        s: torch.Tensor,
        sigma: torch.Tensor,
        model_timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        def covariance(value: torch.Tensor) -> torch.Tensor:
            return self._covariance_apply(
                zbar_sigma,
                value,
                s=s,
                sigma=sigma,
                model_timestep=model_timestep,
            )

        def system(weights: torch.Tensor) -> torch.Tensor:
            latent_backprojection = self._measurement_vjp(mu_prior, weights, operator)
            covariance_response = covariance(latent_backprojection)
            measurement_response = self._measurement_jvp(
                mu_prior, covariance_response, operator
            )
            return measurement_response + self.config.epsilon_post * weights.float()

        solver_name = self.config.linear_solver
        if solver_name == "auto":
            solver_name = "pcg" if self.config.covariance_mode == "iso" else "gmres"
        if solver_name == "pcg":
            weights, info = truncated_pcg(
                system,
                residual,
                iterations=self.config.linear_iterations,
                tolerance=self.config.linear_tolerance,
            )
        elif solver_name == "bicgstab":
            weights, info = truncated_bicgstab(
                system,
                residual,
                iterations=self.config.linear_iterations,
                tolerance=self.config.linear_tolerance,
            )
        else:
            weights, info = truncated_gmres(
                system,
                residual,
                iterations=self.config.linear_iterations,
                tolerance=self.config.linear_tolerance,
            )

        latent_backprojection = self._measurement_vjp(mu_prior, weights, operator)
        delta = covariance(latent_backprojection)
        info = dict(info)
        info.update(
            {
                "weights_rms": _rms(weights),
                "delta_rms": _rms(delta),
                "covariance_mode": self.config.covariance_mode,
            }
        )
        return delta.float(), info

    def _iterated_posterior_direction(
        self,
        zbar_sigma: torch.Tensor,
        mu_prior: torch.Tensor,
        residual: torch.Tensor,
        measurement: torch.Tensor,
        operator,
        *,
        s: torch.Tensor,
        sigma: torch.Tensor,
        model_timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Optionally relinearize the decoder at accepted mid-noise GN updates."""
        first_delta, first_info = self._posterior_direction(
            zbar_sigma,
            mu_prior,
            residual,
            operator,
            s=s,
            sigma=sigma,
            model_timestep=model_timestep,
        )
        s_value = float(s.detach().cpu())
        active = (
            self.config.posterior_outer_iterations > 1
            and self.config.iterated_gn_s_min <= s_value <= self.config.iterated_gn_s_max
        )
        info = dict(first_info)
        info.update(
            {
                "iterated_gn_active": active,
                "iterated_gn_requested": self.config.posterior_outer_iterations,
                "iterated_gn_accepted": 0,
                "iterated_gn_trace": [],
            }
        )
        if not active:
            return first_delta, info

        current = mu_prior.detach().float()
        current_residual = residual.detach().float()
        current_rms = _rms(current_residual)
        accepted_updates = 0
        outer_trace: list[dict[str, Any]] = []
        step_delta = first_delta
        step_info = first_info

        for outer_index in range(self.config.posterior_outer_iterations):
            if outer_index > 0:
                step_delta, step_info = self._posterior_direction(
                    zbar_sigma,
                    current,
                    current_residual,
                    operator,
                    s=s,
                    sigma=sigma,
                    model_timestep=model_timestep,
                )

            accepted = False
            accepted_gamma = 0.0
            candidate_rms = current_rms
            for backtrack_index in range(self.config.iterated_gn_backtracking_steps):
                gamma = 0.5**backtrack_index
                candidate = current + gamma * step_delta
                with torch.no_grad():
                    candidate_residual = measurement - self._measurement(
                        candidate, operator
                    )
                trial_rms = _rms(candidate_residual)
                if trial_rms < current_rms:
                    current = candidate.detach().float()
                    current_residual = candidate_residual.detach().float()
                    candidate_rms = trial_rms
                    accepted_gamma = gamma
                    accepted = True
                    accepted_updates += 1
                    break

            outer_trace.append(
                {
                    "outer_index": outer_index,
                    "accepted": accepted,
                    "gamma": accepted_gamma,
                    "residual_before_rms": current_rms,
                    "residual_after_rms": candidate_rms,
                    "linear_relative_residual": step_info.get("relative_residual"),
                    "delta_rms": _rms(step_delta),
                }
            )
            if not accepted:
                break
            current_rms = candidate_rms

        info["iterated_gn_accepted"] = accepted_updates
        info["iterated_gn_trace"] = outer_trace
        if accepted_updates == 0:
            # Preserve the established single-linearization direction when the
            # full nonlinear check rejects every proposed outer update.
            return first_delta, info
        refined_delta = current - mu_prior.detach().float()
        info["delta_rms"] = _rms(refined_delta)
        return refined_delta, info

    def _refine_anchor(
        self,
        initial_latent: torch.Tensor,
        measurement: torch.Tensor,
        operator,
    ) -> tuple[torch.Tensor, list[float]]:
        if self.config.anchor_refine_steps <= 0:
            return initial_latent.detach(), []
        reference = initial_latent.detach().float()
        latent = reference.clone()
        residuals: list[float] = []
        for _ in range(self.config.anchor_refine_steps):
            latent = latent.detach().requires_grad_(True)
            prediction = self._measurement(latent, operator)
            residual = prediction - measurement
            loss = 0.5 * residual.square().mean()
            loss = loss + 0.5 * self.config.anchor_refine_weight * (
                latent - reference
            ).square().mean()
            gradient = torch.autograd.grad(loss, latent)[0]
            latent = latent - self.config.anchor_refine_lr * gradient
            residuals.append(_rms(residual))
        return latent.detach().float(), residuals

    def _advance_branch(
        self,
        state: _BranchState,
        *,
        step_index: int,
        s: torch.Tensor,
        s_next: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        t: torch.Tensor,
        t_next: torch.Tensor,
        model_timestep: torch.Tensor,
        model_timestep_next: torch.Tensor,
        initial_u: torch.Tensor,
        measurement: torch.Tensor,
        operator,
        anchor_latent: torch.Tensor,
    ) -> _BranchState:
        zbar = (state.bridge_state - t * anchor_latent) / (1.0 - t)
        with torch.no_grad():
            mu_prior = self.model.clean_prediction(zbar, s, model_timestep)
            prediction = self._measurement(mu_prior, operator)
        residual = measurement - prediction
        delta, linear_info = self._iterated_posterior_direction(
            zbar,
            mu_prior,
            residual,
            measurement,
            operator,
            s=s,
            sigma=sigma,
            model_timestep=model_timestep,
        )

        rho_sigma = sigma_next / sigma
        zbar_prior = mu_prior + rho_sigma * (zbar - mu_prior)
        state_direction = (1.0 - rho_sigma) * delta

        with torch.no_grad():
            next_clean_0 = self.model.clean_prediction(
                zbar_prior, s_next, model_timestep_next
            )
        state_direction_rms = state_direction.square().mean().sqrt()
        eta_fd_step = 0.0
        if float(state_direction_rms.detach().cpu()) > 1.0e-20:
            eta_fd_step = self.config.measurement_fd_rms / float(
                state_direction_rms.detach().cpu()
            )
        with torch.no_grad():
            next_clean_1 = self.model.clean_prediction(
                zbar_prior + eta_fd_step * state_direction,
                s_next,
                model_timestep_next,
            )
            next_measurement_0 = self._measurement(next_clean_0, operator)
            next_measurement_1 = self._measurement(next_clean_1, operator)
        e = measurement - next_measurement_0
        h = (
            (next_measurement_1 - next_measurement_0) / eta_fd_step
            if eta_fd_step > 0.0
            else torch.zeros_like(next_measurement_0)
        )
        eta_numerator = _per_sample_dot(e, h)
        eta_denominator = _per_sample_dot(h, h) + self.config.epsilon_eta
        eta_raw_batch = eta_numerator / eta_denominator
        eta_raw_batch = torch.where(
            torch.isfinite(eta_raw_batch),
            eta_raw_batch,
            torch.zeros_like(eta_raw_batch),
        )
        eta_cap = self.config.eta_max
        if (
            self.config.eta_schedule_mode == "late_cap"
            and float(s.detach().cpu()) < self.config.eta_switch_s
        ):
            eta_cap = min(self.config.eta_max, self.config.eta_low_max)
        eta_batch = eta_raw_batch.clamp(self.config.eta_min, eta_cap)
        eta = eta_batch.reshape(-1, 1, 1, 1)

        true_next_residual_rms = _rms(e)
        transport_backtracking_count = 0
        with torch.no_grad():
            next_clean_eta = self.model.clean_prediction(
                zbar_prior + eta * state_direction,
                s_next,
                model_timestep_next,
            )
            next_measurement_eta = self._measurement(next_clean_eta, operator)
        true_next_residual = measurement - next_measurement_eta
        true_next_residual_rms = _rms(true_next_residual)
        baseline_next_residual_rms = _rms(e)

        if self.config.transport_residual_gating:
            for _ in range(self.config.transport_backtracking_steps):
                if true_next_residual_rms <= baseline_next_residual_rms + 1.0e-12:
                    break
                eta_batch = 0.5 * eta_batch
                eta = eta_batch.reshape(-1, 1, 1, 1)
                transport_backtracking_count += 1
                with torch.no_grad():
                    next_clean_eta = self.model.clean_prediction(
                        zbar_prior + eta * state_direction,
                        s_next,
                        model_timestep_next,
                    )
                    next_measurement_eta = self._measurement(next_clean_eta, operator)
                true_next_residual = measurement - next_measurement_eta
                true_next_residual_rms = _rms(true_next_residual)
            if true_next_residual_rms > baseline_next_residual_rms + 1.0e-12:
                eta_batch = torch.zeros_like(eta_batch)
                eta = eta_batch.reshape(-1, 1, 1, 1)
                true_next_residual = e
                true_next_residual_rms = baseline_next_residual_rms

        corrected_endpoint = mu_prior + eta * delta
        zbar_first = zbar_prior + eta * state_direction
        rho_t = t_next / t
        bridge_first = corrected_endpoint + rho_t * (
            state.bridge_state - corrected_endpoint
        )

        current_u = 1.0 / t
        delta_u_prev = 0.0
        delta_u_curr = 0.0
        extrapolation_scale = 0.0
        extrapolation_q = torch.zeros_like(corrected_endpoint)
        extrapolation_response = torch.zeros_like(measurement)
        first_order_residual = true_next_residual
        beta_raw_batch = torch.zeros_like(eta_raw_batch)
        beta_batch = torch.zeros_like(eta_raw_batch)

        if (
            self.config.extrapolation_mode == "adaptive"
            and state.previous_corrected_endpoint is not None
            and float(t_next.detach().cpu()) > 0.0
        ):
            assert state.previous_u is not None
            next_u = 1.0 / t_next
            delta_u_prev_tensor = current_u - state.previous_u
            delta_u_curr_tensor = next_u - current_u
            scale_tensor = (
                (1.0 - rho_t)
                * delta_u_curr_tensor
                / (2.0 * delta_u_prev_tensor)
            )
            extrapolation_q = scale_tensor * (
                corrected_endpoint - state.previous_corrected_endpoint
            )
            perturbation_direction = extrapolation_q / (1.0 - t_next)

            direction_rms = perturbation_direction.square().mean().sqrt()
            if float(direction_rms.detach().cpu()) > 1.0e-20:
                fd_step = self.config.measurement_fd_rms / float(
                    direction_rms.detach().cpu()
                )
                with torch.no_grad():
                    perturbed_clean = self.model.clean_prediction(
                        zbar_first + fd_step * perturbation_direction,
                        s_next,
                        model_timestep_next,
                    )
                    perturbed_measurement = self._measurement(
                        perturbed_clean, operator
                    )
                first_order_measurement = measurement - first_order_residual
                extrapolation_response = (
                    perturbed_measurement - first_order_measurement
                ) / fd_step
                beta_raw_batch = _per_sample_dot(
                    first_order_residual, extrapolation_response
                ) / (
                    _per_sample_dot(
                        extrapolation_response, extrapolation_response
                    )
                    + self.config.epsilon_beta
                )
                beta_raw_batch = torch.where(
                    torch.isfinite(beta_raw_batch),
                    beta_raw_batch,
                    torch.zeros_like(beta_raw_batch),
                )
                beta_batch = beta_raw_batch.clamp(0.0, 1.0)

            delta_u_prev = float(delta_u_prev_tensor.detach().cpu())
            delta_u_curr = float(delta_u_curr_tensor.detach().cpu())
            extrapolation_scale = float(scale_tensor.detach().cpu())

        beta = beta_batch.reshape(-1, 1, 1, 1)
        bridge_next = bridge_first + beta * extrapolation_q
        zbar_next = zbar_first + beta * extrapolation_q / (1.0 - t_next)
        bridge_from_coordinate = (
            (1.0 - t_next) * zbar_next + t_next * anchor_latent
        )
        bridge_equivalence_rms = _rms(bridge_next - bridge_from_coordinate)

        row = {
            "particle_id": state.particle_id,
            "step": step_index,
            "k": self.config.steps - step_index,
            "s": float(s.detach().cpu()),
            "s_next": float(s_next.detach().cpu()),
            "model_timestep": float(model_timestep.detach().cpu()),
            "model_timestep_next": float(model_timestep_next.detach().cpu()),
            "sigma": float(sigma.detach().cpu()),
            "sigma_next": float(sigma_next.detach().cpu()),
            "t": float(t.detach().cpu()),
            "t_next": float(t_next.detach().cpu()),
            "rho_sigma": float(rho_sigma.detach().cpu()),
            "rho_t": float(rho_t.detach().cpu()),
            "delta_u_prev": delta_u_prev,
            "delta_u_curr": delta_u_curr,
            "extrapolation_mode": self.config.extrapolation_mode,
            "extrapolation_scale": extrapolation_scale,
            "beta_raw": float(beta_raw_batch[0].detach().cpu()),
            "beta_used": float(beta_batch[0].detach().cpu()),
            "beta_hit_min": bool(
                float(beta_batch[0].detach().cpu()) <= 1.0e-8
            ),
            "beta_hit_max": bool(
                float(beta_batch[0].detach().cpu()) >= 1.0 - 1.0e-8
            ),
            "eta_raw": float(eta_raw_batch[0].detach().cpu()),
            "eta_used": float(eta_batch[0].detach().cpu()),
            "eta_jvp_fd_step": eta_fd_step,
            "eta_cap": float(eta_cap),
            "eta_hit_min": bool(
                float(eta_batch[0].detach().cpu())
                <= self.config.eta_min + 1.0e-8
            ),
            "eta_hit_max": bool(
                float(eta_batch[0].detach().cpu()) >= eta_cap - 1.0e-8
            ),
            "transport_residual_gating": bool(
                self.config.transport_residual_gating
            ),
            "transport_backtracking_steps": transport_backtracking_count,
            "raw_delta_rms": _rms(delta),
            "corrected_endpoint_rms": _rms(corrected_endpoint),
            "extrapolation_q_rms": _rms(extrapolation_q),
            "extrapolation_response_rms": _rms(extrapolation_response),
            "effective_state_gain": float(
                ((1.0 - rho_sigma) * eta_batch[0]).detach().cpu()
            ),
            "prior_measurement_rms": _rms(residual),
            "next_linear_residual_before_rms": _rms(e),
            "next_linear_residual_after_rms": _rms(e - eta * h),
            "actual_next_measurement_rms": true_next_residual_rms,
            "transport_residual_ratio": true_next_residual_rms
            / max(baseline_next_residual_rms, 1.0e-20),
            "extrapolation_residual_before_rms": _rms(first_order_residual),
            "extrapolation_residual_predicted_after_rms": _rms(
                first_order_residual - beta * extrapolation_response
            ),
            "bridge_equivalence_rms": bridge_equivalence_rms,
            **linear_info,
        }
        return _BranchState(
            particle_id=state.particle_id,
            zbar=zbar_next.detach(),
            bridge_state=bridge_next.detach(),
            previous_u=current_u.detach(),
            previous_corrected_endpoint=corrected_endpoint.detach(),
            trace=state.trace + [row],
        )

    def _branch_measurement_scores(
        self,
        state: _BranchState,
        *,
        s: torch.Tensor,
        model_timestep: torch.Tensor,
        measurement: torch.Tensor,
        operator,
    ) -> dict[str, float]:
        with torch.no_grad():
            clean = self.model.clean_prediction(state.zbar, s, model_timestep)
            residual = measurement - self._measurement(clean, operator)
        scores = {"global_rms": _rms(residual)}
        mask = operator.mask.to(residual.device, dtype=residual.dtype)
        if mask.shape[1] != 1:
            mask_single = mask[:, :1]
        else:
            mask_single = mask
        observed = mask_single
        if residual.shape[1] != 1:
            observed = observed.expand(-1, residual.shape[1], -1, -1)
        observed_denominator = observed.sum().clamp_min(1.0)
        observed_rms = float(
            (residual.float().square() * observed)
            .sum()
            .div(observed_denominator)
            .sqrt()
            .cpu()
        )
        scores["observed_rms"] = observed_rms
        missing = 1.0 - mask_single
        width = self.config.particle_boundary_width
        dilated_missing = F.max_pool2d(
            missing,
            kernel_size=2 * width + 1,
            stride=1,
            padding=width,
        )
        observed_band = mask_single * dilated_missing
        if residual.shape[1] != 1:
            observed_band = observed_band.expand(-1, residual.shape[1], -1, -1)
        denominator = observed_band.sum().clamp_min(1.0)
        boundary_rms = float(
            (residual.float().square() * observed_band).sum().div(denominator).sqrt().cpu()
        )
        scores["boundary_rms"] = boundary_rms
        scores["hybrid_rms"] = 0.5 * (observed_rms + boundary_rms)
        return scores

    def reconstruct(
        self,
        measurement: torch.Tensor,
        operator,
        *,
        sample_seed: int,
    ) -> InpaintingDPFResult:
        measurement = measurement.to(self.model.device, dtype=torch.float32)
        if not hasattr(operator, "mask") or not hasattr(operator, "At"):
            raise TypeError(
                "InpaintingDPFSolver requires the fixed inpainting mask operator"
            )

        # For a binary mask, A^dagger y = A^T y is the zero-filled lift.
        backprojection = operator.At(measurement).float()
        if self.config.anchor_mode == "harmonic":
            anchor = self._harmonic_anchor(backprojection, operator.mask)
        else:
            anchor = backprojection
        initial_anchor_latent = self.model.encode_image(anchor)
        anchor_latent, anchor_refine_trace = self._refine_anchor(
            initial_anchor_latent, measurement, operator
        )
        with torch.no_grad():
            encoded_anchor_residual = _rms(
                self._measurement(initial_anchor_latent, operator) - measurement
            )
            anchor_residual = _rms(self._measurement(anchor_latent, operator) - measurement)

        s_levels, model_timesteps = self.model.flow_schedule(
            self.config.steps,
            mode=self.config.schedule_mode,
        )
        sigma_levels = s_levels / (1.0 - s_levels)
        t_levels = sigma_levels / (sigma_levels + self.config.tau_anchor)

        initial_u = 1.0 / t_levels[0]
        branches: list[_BranchState] = []
        for particle_id in range(self.config.particles):
            generator = torch.Generator(device=self.model.device)
            generator.manual_seed(
                int(sample_seed + particle_id * self.config.particle_seed_stride)
            )
            epsilon = torch.randn(
                anchor_latent.shape,
                generator=generator,
                device=self.model.device,
                dtype=torch.float32,
            )
            zbar = anchor_latent + sigma_levels[0] * epsilon
            bridge_state = (
                (1.0 - t_levels[0]) * zbar + t_levels[0] * anchor_latent
            )
            branches.append(
                _BranchState(
                    particle_id=particle_id,
                    zbar=zbar,
                    bridge_state=bridge_state,
                    previous_u=None,
                    previous_corrected_endpoint=None,
                    trace=[],
                )
            )
        branch_selection: dict[str, Any] | None = None

        for step_index in range(self.config.steps):
            s = s_levels[step_index]
            s_next = s_levels[step_index + 1]
            sigma = sigma_levels[step_index]
            sigma_next = sigma_levels[step_index + 1]
            t = t_levels[step_index]
            t_next = t_levels[step_index + 1]
            model_timestep = model_timesteps[step_index]
            model_timestep_next = model_timesteps[step_index + 1]

            branches = [
                self._advance_branch(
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
                for state in branches
            ]
            if (
                len(branches) > 1
                and float(s_next.detach().cpu()) < self.config.particle_select_s
            ):
                score_rows = [
                    self._branch_measurement_scores(
                        state,
                        s=s_next,
                        model_timestep=model_timestep_next,
                        measurement=measurement,
                        operator=operator,
                    )
                    for state in branches
                ]
                selection_scores = [
                    row[self.config.particle_score_mode] for row in score_rows
                ]
                winner_index = min(
                    range(len(selection_scores)), key=selection_scores.__getitem__
                )
                branch_selection = {
                    "after_step": step_index,
                    "s_next": float(s_next.detach().cpu()),
                    "particle_ids": [state.particle_id for state in branches],
                    "score_mode": self.config.particle_score_mode,
                    "boundary_width": self.config.particle_boundary_width,
                    "scores": score_rows,
                    "selection_scores": selection_scores,
                    "selected_particle_id": branches[winner_index].particle_id,
                }
                branches = [branches[winner_index]]

        selected = branches[0]
        zbar = selected.zbar
        trace = selected.trace

        with torch.no_grad():
            raw = self.model.decode_latent(zbar).float().clamp(-1.0, 1.0)
            raw_measurement_rms = _rms(operator.A(raw) - measurement)

        diagnostics = {
            "sample_seed": int(sample_seed),
            "config": asdict(self.config),
            "schedule_mode": self.config.schedule_mode,
            "scheduler_class": type(self.model.scheduler).__name__,
            "scheduler_shift": self.model.last_schedule_shift,
            "flow_s": [float(value) for value in s_levels.detach().cpu()],
            "model_timesteps": [
                float(value) for value in model_timesteps.detach().cpu()
            ],
            "additive_sigma": [float(value) for value in sigma_levels.detach().cpu()],
            "dpf_t": [float(value) for value in t_levels.detach().cpu()],
            "encoded_anchor_measurement_rms": encoded_anchor_residual,
            "refined_anchor_measurement_rms": anchor_residual,
            "anchor_refine_trace": anchor_refine_trace,
            "branch_selection": branch_selection,
            "raw_measurement_rms": raw_measurement_rms,
            "formal_output": "direct_decode_D_Z_t0",
        }
        return InpaintingDPFResult(
            raw=raw,
            anchor=anchor,
            anchor_latent=anchor_latent,
            final_latent=zbar,
            trace=trace,
            diagnostics=diagnostics,
        )
