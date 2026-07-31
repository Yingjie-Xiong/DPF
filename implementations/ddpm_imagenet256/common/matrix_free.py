"""Task-agnostic matrix-free helpers used by the paper DPF implementation."""

import torch


def _batch_inner(a, b):
    return (a.flatten(1) * b.flatten(1)).sum(dim=1).view(-1, 1, 1, 1)


def _measurement_norm(value):
    return value.flatten(1).norm(dim=1).view(-1, 1, 1, 1)


def vjp_operator(operator, x_ref, vector):
    with torch.enable_grad():
        x = x_ref.detach().requires_grad_(True)
        output = operator(x)
        inner = (output * vector.detach()).sum()
        gradient = torch.autograd.grad(
            inner,
            x,
            allow_unused=False,
            create_graph=False,
        )[0]
    return gradient.detach()


def pcg_measurement(
    matvec,
    rhs,
    *,
    regularizer,
    max_iters,
    tol,
    psd_floor,
):
    solution = torch.zeros_like(rhs)
    residual = rhs.clone()
    rhs_norm = _measurement_norm(rhs).clamp_min(1e-12)
    inverse_preconditioner = 1.0 / max(float(regularizer), 1e-12)
    preconditioned = residual * inverse_preconditioner
    direction = preconditioned.clone()
    rz_old = _batch_inner(residual, preconditioned).clamp_min(0.0)
    relative_residual = _measurement_norm(residual) / rhs_norm
    used_iters = 0

    for iteration in range(int(max_iters)):
        mat_direction = matvec(direction)
        denominator = _batch_inner(direction, mat_direction)
        if psd_floor > 0:
            direction_norm_sq = _batch_inner(direction, direction).clamp_min(1e-12)
            curvature = denominator / direction_norm_sq
            floor_shift = (float(psd_floor) - curvature).clamp_min(0.0)
            mat_direction = mat_direction + floor_shift * direction
            denominator = denominator + floor_shift * direction_norm_sq

        active = denominator > 1e-12
        if not bool(active.any().item()):
            break
        alpha = torch.where(
            active,
            rz_old / denominator.clamp_min(1e-12),
            torch.zeros_like(denominator),
        )
        solution = solution + alpha * direction
        residual = residual - alpha * mat_direction
        relative_residual = _measurement_norm(residual) / rhs_norm
        used_iters = iteration + 1
        if float(relative_residual.max().item()) <= float(tol):
            break

        preconditioned = residual * inverse_preconditioner
        rz_new = _batch_inner(residual, preconditioned).clamp_min(0.0)
        beta = rz_new / rz_old.clamp_min(1e-30)
        direction = preconditioned + beta * direction
        rz_old = rz_new

    return solution, used_iters, relative_residual.view(-1)
