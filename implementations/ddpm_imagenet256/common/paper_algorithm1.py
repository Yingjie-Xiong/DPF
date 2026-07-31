from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


Tensor = torch.Tensor
CleanPredictor = Callable[[Tensor, float], Tensor]
MeasurementFunction = Callable[[Tensor], Tensor]
PosteriorDirection = Callable[
    [Tensor, Tensor, float],
    tuple[Tensor, dict[str, Any]],
]


def _per_sample_dot(a: Tensor, b: Tensor) -> Tensor:
    dims = tuple(range(1, a.ndim))
    product = torch.conj(a) * b if (a.is_complex() or b.is_complex()) else a * b
    return product.sum(dim=dims).real


def _per_sample_rms(x: Tensor) -> Tensor:
    dims = tuple(range(1, x.ndim))
    value = x.abs().square() if x.is_complex() else x.square()
    return value.mean(dim=dims).sqrt()


def _batch_view(values: Tensor, reference: Tensor) -> Tensor:
    return values.reshape((values.shape[0],) + (1,) * (reference.ndim - 1))


def _linearized_response(
    *,
    base_state: Tensor,
    direction: Tensor,
    sigma: float,
    clean_predictor: CleanPredictor,
    measurement_fn: MeasurementFunction,
) -> Tensor:
    """Apply J_A J_G to a state direction without materializing Jacobians."""
    with torch.enable_grad():
        state = base_state.detach().requires_grad_(True)

        def composed(value: Tensor) -> Tensor:
            return measurement_fn(clean_predictor(value, sigma))

        _, response = torch.autograd.functional.jvp(
            composed,
            state,
            direction.detach(),
            create_graph=False,
            strict=False,
        )
    return response.detach()


def tweedie_covariance_apply(
    *,
    state: Tensor,
    sigma: float,
    direction: Tensor,
    clean_predictor: CleanPredictor,
) -> Tensor:
    """Apply C_t v = sigma_t^2 J_G(state) v by automatic differentiation."""
    with torch.enable_grad():
        state_req = state.detach().requires_grad_(True)
        _, response = torch.autograd.functional.jvp(
            lambda value: clean_predictor(value, float(sigma)),
            state_req,
            direction.detach(),
            create_graph=False,
            strict=False,
        )
    return (float(sigma) ** 2 * response).detach()


def validate_sigma_schedule(sigmas: Tensor, *, steps: int) -> None:
    if sigmas.ndim != 1:
        raise ValueError("sigmas must be one-dimensional")
    if sigmas.numel() != steps + 1:
        raise ValueError(
            f"expected {steps + 1} sigma grid points for {steps} outer noise levels, "
            f"got {sigmas.numel()}"
        )
    if float(sigmas[-1].detach().cpu()) != 0.0:
        raise ValueError("the terminal additive-noise level must be exactly zero")
    if not bool(torch.all(sigmas[:-1] > sigmas[1:]).item()):
        raise ValueError("sigma levels must be strictly decreasing")


def run_pixel_dpf_algorithm1(
    *,
    anchor: Tensor,
    measurement: Tensor,
    sigmas: Tensor,
    tau_anchor: float,
    clean_predictor: CleanPredictor,
    measurement_fn: MeasurementFunction,
    posterior_direction: PosteriorDirection,
    noise: Tensor,
    eta_min: float,
    eta_max: float,
    epsilon_eta: float,
    epsilon_beta: float,
) -> tuple[Tensor, dict[str, Any]]:
    """Paper Algorithm 1 for a pixel-space DDPM.

    The callback ``posterior_direction`` returns the unscaled covariance-aware
    direction delta_t. This function alone owns eta calibration, corrected
    endpoint extrapolation, beta calibration, and bridge updates.
    """
    steps = int(sigmas.numel() - 1)
    validate_sigma_schedule(sigmas, steps=steps)
    if tau_anchor <= 0.0:
        raise ValueError("tau_anchor must be positive")
    if eta_min > eta_max:
        raise ValueError("eta_min must not exceed eta_max")
    if epsilon_eta <= 0.0 or epsilon_beta <= 0.0:
        raise ValueError("epsilon_eta and epsilon_beta must be positive")

    times = sigmas / (sigmas + float(tau_anchor))
    t_start = times[0]
    bridge_state = anchor + t_start * float(tau_anchor) * noise
    previous_corrected_endpoint: Tensor | None = None
    previous_u: Tensor | None = None
    trace: dict[str, Any] = {
        "algorithm": "paper_algorithm_1_pixel_ddpm",
        "sigma_grid": [float(v) for v in sigmas.detach().cpu()],
        "time_grid": [float(v) for v in times.detach().cpu()],
        "steps": [],
    }

    for step_index in range(steps):
        sigma = sigmas[step_index]
        sigma_next = sigmas[step_index + 1]
        t = times[step_index]
        t_next = times[step_index + 1]
        sigma_value = float(sigma.detach().cpu())
        sigma_next_value = float(sigma_next.detach().cpu())

        noisy_state = (bridge_state - t * anchor) / (1.0 - t)
        with torch.no_grad():
            mu_prior = clean_predictor(noisy_state, sigma_value)
            prior_measurement = measurement_fn(mu_prior)
        residual = measurement - prior_measurement
        delta, direction_info = posterior_direction(
            noisy_state,
            mu_prior,
            sigma_value,
        )

        rho_sigma = sigma_next / sigma
        next_state_zero = mu_prior + rho_sigma * (noisy_state - mu_prior)
        state_direction = (1.0 - rho_sigma) * delta
        with torch.no_grad():
            next_clean_zero = clean_predictor(
                next_state_zero,
                sigma_next_value,
            )
            next_measurement_zero = measurement_fn(next_clean_zero)
        eta_residual = measurement - next_measurement_zero
        eta_response = _linearized_response(
            base_state=next_state_zero,
            direction=state_direction,
            sigma=sigma_next_value,
            clean_predictor=clean_predictor,
            measurement_fn=measurement_fn,
        )
        eta_raw = _per_sample_dot(eta_residual, eta_response) / (
            _per_sample_dot(eta_response, eta_response) + float(epsilon_eta)
        )
        eta_raw = torch.where(
            torch.isfinite(eta_raw),
            eta_raw,
            torch.zeros_like(eta_raw),
        )
        eta_used = eta_raw.clamp(float(eta_min), float(eta_max))
        eta = _batch_view(eta_used, delta)

        corrected_endpoint = mu_prior + eta * delta
        gamma = t_next / t
        bridge_first = corrected_endpoint + gamma * (
            bridge_state - corrected_endpoint
        )
        next_state_first = next_state_zero + eta * state_direction
        with torch.no_grad():
            next_clean_first = clean_predictor(
                next_state_first,
                sigma_next_value,
            )
            next_measurement_first = measurement_fn(next_clean_first)
        first_residual = measurement - next_measurement_first

        current_u = 1.0 / t
        extrapolation_q = torch.zeros_like(corrected_endpoint)
        beta_raw = torch.zeros_like(eta_raw)
        beta_used = torch.zeros_like(eta_raw)
        beta_response = torch.zeros_like(measurement)
        delta_u_previous = 0.0
        delta_u_current = 0.0
        extrapolation_scale = 0.0

        if (
            previous_corrected_endpoint is not None
            and previous_u is not None
            and float(t_next.detach().cpu()) > 0.0
        ):
            next_u = 1.0 / t_next
            delta_u_previous_tensor = current_u - previous_u
            delta_u_current_tensor = next_u - current_u
            scale = (
                (1.0 - gamma)
                * delta_u_current_tensor
                / (2.0 * delta_u_previous_tensor)
            )
            extrapolation_q = scale * (
                corrected_endpoint - previous_corrected_endpoint
            )
            noisy_temporal_direction = extrapolation_q / (1.0 - t_next)
            beta_response = _linearized_response(
                base_state=next_state_first,
                direction=noisy_temporal_direction,
                sigma=sigma_next_value,
                clean_predictor=clean_predictor,
                measurement_fn=measurement_fn,
            )
            beta_raw = _per_sample_dot(first_residual, beta_response) / (
                _per_sample_dot(beta_response, beta_response)
                + float(epsilon_beta)
            )
            beta_raw = torch.where(
                torch.isfinite(beta_raw),
                beta_raw,
                torch.zeros_like(beta_raw),
            )
            beta_used = beta_raw.clamp(0.0, 1.0)
            delta_u_previous = float(
                delta_u_previous_tensor.detach().cpu()
            )
            delta_u_current = float(delta_u_current_tensor.detach().cpu())
            extrapolation_scale = float(scale.detach().cpu())

        beta = _batch_view(beta_used, extrapolation_q)
        bridge_next = bridge_first + beta * extrapolation_q
        if float(t_next.detach().cpu()) > 0.0:
            next_state_from_bridge = (
                bridge_next - t_next * anchor
            ) / (1.0 - t_next)
        else:
            next_state_from_bridge = bridge_next

        row = {
            "step": step_index,
            "k": steps - step_index,
            "sigma": sigma_value,
            "sigma_next": sigma_next_value,
            "t": float(t.detach().cpu()),
            "t_next": float(t_next.detach().cpu()),
            "rho_sigma": float(rho_sigma.detach().cpu()),
            "gamma": float(gamma.detach().cpu()),
            "eta_raw": [float(v) for v in eta_raw.detach().cpu()],
            "eta_used": [float(v) for v in eta_used.detach().cpu()],
            "eta_response_rms": [
                float(v)
                for v in _per_sample_rms(eta_response).detach().cpu()
            ],
            "beta_raw": [float(v) for v in beta_raw.detach().cpu()],
            "beta_used": [float(v) for v in beta_used.detach().cpu()],
            "beta_response_rms": [
                float(v)
                for v in _per_sample_rms(beta_response).detach().cpu()
            ],
            "delta_u_previous": delta_u_previous,
            "delta_u_current": delta_u_current,
            "extrapolation_scale": extrapolation_scale,
            "prior_measurement_rms": [
                float(v) for v in _per_sample_rms(residual).detach().cpu()
            ],
            "eta_residual_before_rms": [
                float(v)
                for v in _per_sample_rms(eta_residual).detach().cpu()
            ],
            "eta_residual_predicted_after_rms": [
                float(v)
                for v in _per_sample_rms(
                    eta_residual
                    - _batch_view(eta_used, eta_response) * eta_response
                )
                .detach()
                .cpu()
            ],
            "extrapolation_residual_before_rms": [
                float(v)
                for v in _per_sample_rms(first_residual).detach().cpu()
            ],
            "extrapolation_residual_predicted_after_rms": [
                float(v)
                for v in _per_sample_rms(
                    first_residual
                    - _batch_view(beta_used, beta_response) * beta_response
                )
                .detach()
                .cpu()
            ],
            "raw_delta_rms": [
                float(v) for v in _per_sample_rms(delta).detach().cpu()
            ],
            "corrected_endpoint_rms": [
                float(v)
                for v in _per_sample_rms(corrected_endpoint).detach().cpu()
            ],
            "extrapolation_q_rms": [
                float(v)
                for v in _per_sample_rms(extrapolation_q).detach().cpu()
            ],
            "bridge_coordinate_error_rms": [
                float(v)
                for v in _per_sample_rms(
                    bridge_next
                    - (
                        (1.0 - t_next) * next_state_from_bridge
                        + t_next * anchor
                    )
                )
                .detach()
                .cpu()
            ],
            **direction_info,
        }
        trace["steps"].append(row)
        bridge_state = bridge_next.detach()
        previous_corrected_endpoint = corrected_endpoint.detach()
        previous_u = current_u.detach()

    trace["formal_output"] = "Z_t0"
    trace["final_measurement_rms"] = [
        float(v)
        for v in _per_sample_rms(
            measurement - measurement_fn(bridge_state)
        )
        .detach()
        .cpu()
    ]
    return bridge_state, trace
