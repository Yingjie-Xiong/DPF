from __future__ import annotations

from collections.abc import Callable

import torch


TensorMap = Callable[[torch.Tensor], torch.Tensor]


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.real(torch.sum(torch.conj(a) * b))


def _norm(a: torch.Tensor) -> torch.Tensor:
    return _dot(a, a).clamp_min(0).sqrt()


def _work_tensor(value: torch.Tensor) -> torch.Tensor:
    return value.to(torch.complex64) if value.is_complex() else value.float()


def truncated_pcg(
    matvec: TensorMap,
    rhs: torch.Tensor,
    *,
    iterations: int,
    tolerance: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float | int | str]]:
    rhs = _work_tensor(rhs)
    x = torch.zeros_like(rhs)
    # The initial guess is exactly zero and the system map is linear.
    r = rhs.clone()
    p = r.clone()
    rr = _dot(r, r)
    rhs_norm = float(_norm(rhs))
    status = "max_iters"
    completed = 0

    for index in range(iterations):
        ap = _work_tensor(matvec(p))
        curvature = _dot(p, ap)
        if not torch.isfinite(curvature) or float(curvature) <= 0.0:
            status = "nonpositive_curvature"
            break
        alpha = rr / curvature
        x = x + alpha * p
        r = r - alpha * ap
        rr_new = _dot(r, r)
        completed = index + 1
        rel = float(rr_new.clamp_min(0).sqrt()) / max(rhs_norm, 1e-20)
        if tolerance > 0.0 and rel <= tolerance:
            rr = rr_new
            status = "converged"
            break
        beta = rr_new / rr.clamp_min(1e-30)
        p = r + beta * p
        rr = rr_new

    true_residual = rhs - _work_tensor(matvec(x))
    return x, {
        "solver": "pcg",
        "status": status,
        "iterations": completed,
        "relative_residual": float(_norm(true_residual)) / max(rhs_norm, 1e-20),
    }


def truncated_bicgstab(
    matvec: TensorMap,
    rhs: torch.Tensor,
    *,
    iterations: int,
    tolerance: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float | int | str]]:
    """Small-budget BiCGSTAB for a neural covariance action that is not SPD."""
    rhs = _work_tensor(rhs)
    x = torch.zeros_like(rhs)
    # The initial guess is exactly zero and the system map is linear.
    r = rhs.clone()
    r_hat = r.clone()
    p = torch.zeros_like(r)
    v = torch.zeros_like(r)
    rho_old = torch.tensor(1.0, device=rhs.device)
    alpha = torch.tensor(1.0, device=rhs.device)
    omega = torch.tensor(1.0, device=rhs.device)
    rhs_norm = float(_norm(rhs))
    status = "max_iters"
    completed = 0

    for index in range(iterations):
        rho = _dot(r_hat, r)
        if not torch.isfinite(rho) or abs(float(rho)) < 1e-30:
            status = "rho_breakdown"
            break
        if not torch.isfinite(omega) or abs(float(omega)) < 1e-30:
            status = "omega_breakdown"
            break
        beta = (rho / rho_old) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = _work_tensor(matvec(p))
        denom = _dot(r_hat, v)
        if not torch.isfinite(denom) or abs(float(denom)) < 1e-30:
            status = "alpha_breakdown"
            break
        alpha = rho / denom
        s = r - alpha * v
        if tolerance > 0.0 and float(_norm(s)) / max(rhs_norm, 1e-20) <= tolerance:
            x = x + alpha * p
            completed = index + 1
            status = "converged"
            r = s
            break
        t = _work_tensor(matvec(s))
        tt = _dot(t, t)
        if not torch.isfinite(tt) or float(tt) <= 1e-30:
            status = "omega_breakdown"
            break
        omega = _dot(t, s) / tt
        if not torch.isfinite(omega) or abs(float(omega)) < 1e-30:
            status = "omega_breakdown"
            break
        x = x + alpha * p + omega * s
        r = s - omega * t
        rho_old = rho
        completed = index + 1
        if tolerance > 0.0 and float(_norm(r)) / max(rhs_norm, 1e-20) <= tolerance:
            status = "converged"
            break

    true_residual = rhs - _work_tensor(matvec(x))
    return x, {
        "solver": "bicgstab",
        "status": status,
        "iterations": completed,
        "relative_residual": float(_norm(true_residual)) / max(rhs_norm, 1e-20),
    }


def truncated_gmres(
    matvec: TensorMap,
    rhs: torch.Tensor,
    *,
    iterations: int,
    tolerance: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float | int | str]]:
    """Small-budget unrestarted GMRES for a nonsymmetric neural operator."""
    rhs = _work_tensor(rhs)
    rhs_norm_tensor = _norm(rhs)
    rhs_norm = float(rhs_norm_tensor)
    if rhs_norm <= 1e-20:
        return torch.zeros_like(rhs), {
            "solver": "gmres",
            "status": "zero_rhs",
            "iterations": 0,
            "projected_relative_residual": 0.0,
            "relative_residual": 0.0,
        }

    basis = [rhs / rhs_norm_tensor]
    hessenberg = torch.zeros(
        (iterations + 1, iterations),
        device=rhs.device,
        dtype=torch.float32,
    )
    target = torch.zeros(iterations + 1, device=rhs.device, dtype=torch.float32)
    target[0] = rhs_norm_tensor
    status = "max_iters"
    completed = 0
    projected_relative_residual = 1.0

    for column in range(iterations):
        value = _work_tensor(matvec(basis[column]))
        # Two-pass modified Gram-Schmidt keeps a tiny Krylov basis stable.
        for _ in range(2):
            for row in range(column + 1):
                coefficient = _dot(basis[row], value)
                hessenberg[row, column] += coefficient
                value = value - coefficient * basis[row]
        next_norm = _norm(value)
        hessenberg[column + 1, column] = next_norm
        completed = column + 1

        h_small = hessenberg[: completed + 1, :completed]
        target_small = target[: completed + 1]
        coefficients = torch.linalg.lstsq(h_small, target_small).solution
        projected = target_small - h_small @ coefficients
        projected_relative_residual = float(_norm(projected)) / max(rhs_norm, 1e-20)
        if tolerance > 0.0 and projected_relative_residual <= tolerance:
            status = "converged_projected"
            break
        if not torch.isfinite(next_norm) or float(next_norm) <= 1e-20:
            status = "happy_breakdown"
            break
        if column + 1 < iterations:
            basis.append(value / next_norm)

    h_small = hessenberg[: completed + 1, :completed]
    target_small = target[: completed + 1]
    coefficients = torch.linalg.lstsq(h_small, target_small).solution
    x = torch.zeros_like(rhs)
    for index in range(completed):
        x = x + coefficients[index] * basis[index]

    true_residual = rhs - _work_tensor(matvec(x))
    return x, {
        "solver": "gmres",
        "status": status,
        "iterations": completed,
        "projected_relative_residual": projected_relative_residual,
        "relative_residual": float(_norm(true_residual)) / max(rhs_norm, 1e-20),
    }
