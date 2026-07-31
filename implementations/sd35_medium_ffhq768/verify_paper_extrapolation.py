from __future__ import annotations

import ast
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent

TASKS = {
    "box_inpainting": ROOT / "linear" / "box_inpainting" / "code",
    "random_inpainting": ROOT / "linear" / "random_inpainting" / "code",
    "super_resolution": ROOT / "linear" / "super_resolution" / "code",
    "compressed_sensing": ROOT / "linear" / "compressed_sensing" / "code",
    "gaussian_deblur": ROOT / "linear" / "gaussian_deblur" / "code",
    "motion_deblur": ROOT / "linear" / "motion_deblur" / "code",
    "nonlinear_deblur": ROOT / "nonlinear" / "nonlinear_deblur" / "code",
    "jpeg": ROOT / "nonlinear" / "jpeg" / "code",
    "hdr": ROOT / "nonlinear" / "hdr" / "code",
    "colorization": ROOT / "nonlinear" / "colorization" / "code",
}

FROZEN_CONFIGS = {
    "box_inpainting": TASKS["box_inpainting"] / "FROZEN_CONFIG.json",
    "random_inpainting": TASKS["random_inpainting"] / "FROZEN_CONFIG.json",
    "super_resolution": TASKS["super_resolution"] / "FROZEN_CONFIG.json",
    "compressed_sensing": TASKS["compressed_sensing"] / "FROZEN_CONFIG.json",
    "gaussian_deblur": TASKS["gaussian_deblur"] / "FROZEN_CONFIG.json",
    "motion_deblur": TASKS["motion_deblur"] / "FROZEN_CONFIG.json",
    "nonlinear_deblur": TASKS["nonlinear_deblur"] / "FROZEN_CONFIG.json",
    "jpeg": TASKS["jpeg"] / "FROZEN_CONFIG.json",
    "hdr": TASKS["hdr"] / "FROZEN_CONFIG.json",
    "colorization": TASKS["colorization"] / "FROZEN_CONFIG.json",
}

REMOVED_PYTHON_TOKENS = (
    "previous_raw_delta",
    "previous_smoothed_delta",
    "direction_fusion_mode",
    "adjacent_raw",
    "smoothed_delta",
    "fused_delta",
)

REQUIRED_SOLVER_TOKENS = (
    "previous_corrected_endpoint",
    "delta_u_prev",
    "delta_u_curr",
    "extrapolation_q",
    "epsilon_beta",
    "beta_raw",
    "beta_used",
)


def assert_close(actual: float, expected: float, *, name: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"{name}: expected {expected}, got {actual}")


def verify_formula() -> None:
    t_previous = 0.8
    t_current = 0.6
    t_next = 0.4
    endpoint_previous = 1.0
    endpoint_current = 3.0

    gamma = t_next / t_current
    delta_u_previous = 1.0 / t_current - 1.0 / t_previous
    delta_u_current = 1.0 / t_next - 1.0 / t_current
    scale = (
        (1.0 - gamma)
        * delta_u_current
        / (2.0 * delta_u_previous)
    )
    q = scale * (endpoint_current - endpoint_previous)

    assert_close(gamma, 2.0 / 3.0, name="gamma")
    assert_close(delta_u_previous, 5.0 / 12.0, name="delta_u_previous")
    assert_close(delta_u_current, 5.0 / 6.0, name="delta_u_current")
    assert_close(scale, 1.0 / 3.0, name="extrapolation_scale")
    assert_close(q, 2.0 / 3.0, name="q")

    residual = (2.0, -1.0)
    response = (1.0, 1.0)
    epsilon_beta = 1e-8
    numerator = sum(a * b for a, b in zip(residual, response))
    denominator = sum(value * value for value in response) + epsilon_beta
    beta_raw = numerator / denominator
    beta = min(1.0, max(0.0, beta_raw))
    assert_close(beta_raw, 1.0 / (2.0 + epsilon_beta), name="beta_raw")
    assert 0.0 <= beta <= 1.0


def iter_python_files() -> list[Path]:
    files: list[Path] = []
    for task_root in TASKS.values():
        files.extend(task_root.rglob("*.py"))
    return sorted(set(files))


def verify_python_sources() -> None:
    files = iter_python_files()
    if not files:
        raise AssertionError("No Python files found")

    solver_count = 0
    for path in files:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))
        for token in REMOVED_PYTHON_TOKENS:
            if token in source:
                raise AssertionError(f"Removed token {token!r} remains in {path}")

        if path.name == "solver.py":
            solver_count += 1
            for token in REQUIRED_SOLVER_TOKENS:
                if token not in source:
                    raise AssertionError(f"Missing {token!r} in {path}")
            if 'clamp(0.0, 1.0)' not in source:
                raise AssertionError(f"Missing beta clipping in {path}")
            if "state.previous_corrected_endpoint is not None" not in source:
                raise AssertionError(f"Missing first-interval guard in {path}")
            if "> 0.0" not in source or "t_next" not in source:
                raise AssertionError(f"Missing terminal-interval guard in {path}")

    if solver_count != 10:
        raise AssertionError(f"Expected 10 core solvers, found {solver_count}")


def extrapolation_mode(record: dict, task: str) -> str | None:
    if task == "box_inpainting":
        return record["algorithm"]["extrapolation_mode"]
    if task == "random_inpainting":
        return record["dpf"]["extrapolation_mode"]
    if task == "hdr":
        return record["primary"]["extrapolation_mode"]
    if task == "colorization":
        return record["single_primary"]["extrapolation_mode"]
    return record.get("extrapolation_mode")


def verify_frozen_configs() -> None:
    for task, path in FROZEN_CONFIGS.items():
        record = json.loads(path.read_text(encoding="utf-8"))
        mode = extrapolation_mode(record, task)
        if mode != "adaptive":
            raise AssertionError(f"{task}: expected adaptive, got {mode!r}")

        if task == "hdr":
            epsilon_beta = record["common_solver"].get("epsilon_beta")
            if "HDR-P" in path.read_text(encoding="utf-8"):
                raise AssertionError("HDR-P remains in the frozen HDR config")
        elif task == "colorization":
            epsilon_beta = record["single_primary"].get("epsilon_beta")
        elif task == "box_inpainting":
            epsilon_beta = record["algorithm"].get("epsilon_beta")
        elif task == "random_inpainting":
            epsilon_beta = record["dpf"].get("epsilon_beta")
        else:
            epsilon_beta = record.get("epsilon_beta")

        if epsilon_beta != 1e-8:
            raise AssertionError(
                f"{task}: expected epsilon_beta=1e-8, got {epsilon_beta!r}"
            )


def verify_active_shell_scripts() -> None:
    removed = ("direction_fusion_mode", "DIRECTION_FUSION_MODE", "adjacent_raw")
    for task_root in TASKS.values():
        for path in task_root.rglob("*.sh"):
            source = path.read_text(encoding="utf-8")
            for token in removed:
                if token in source:
                    raise AssertionError(f"Removed shell token {token!r} in {path}")

    hdr_p = TASKS["hdr"] / "run_hdr_p_full.sh"
    if hdr_p.exists():
        raise AssertionError(f"HDR-P launcher still exists: {hdr_p}")


def main() -> None:
    verify_formula()
    verify_python_sources()
    verify_frozen_configs()
    verify_active_shell_scripts()
    print(
        "PASS: ten SD3.5 tasks use adaptive posterior-endpoint "
        "extrapolation; HDR-D is the only active HDR configuration."
    )


if __name__ == "__main__":
    main()
