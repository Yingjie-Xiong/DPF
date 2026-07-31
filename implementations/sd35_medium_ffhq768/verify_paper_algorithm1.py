from __future__ import annotations

import ast
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROMPT = "a high-quality face image"
SIGMA_Y = 0.005
SIGMA_Y_SQ = SIGMA_Y**2

TASKS = {
    "box_inpainting": {
        "root": ROOT / "linear" / "box_inpainting" / "code",
        "runner": "run_sd35_box_inpainting.py",
        "config": "FROZEN_CONFIG.json",
        "solver": ("tweedie_fd_xs", "gmres", 3),
        "anchor_tokens": ("anchor_mode", "harmonic"),
    },
    "random_inpainting": {
        "root": ROOT / "linear" / "random_inpainting" / "code",
        "runner": "run_sd35_random_inpainting.py",
        "config": "FROZEN_CONFIG.json",
        "solver": ("tweedie_fd_xs", "gmres", 3),
        "anchor_tokens": ("anchor_mode", "harmonic"),
    },
    "super_resolution": {
        "root": ROOT / "linear" / "super_resolution" / "code",
        "runner": "run_sd35_sr.py",
        "config": "FROZEN_CONFIG.json",
        "solver": ("iso", "pcg", 3),
        "anchor_tokens": ("bicubic", "_pixel_anchor", "upsampled +"),
    },
    "compressed_sensing": {
        "root": ROOT / "linear" / "compressed_sensing" / "code",
        "runner": "run_sd35_cs.py",
        "config": "FROZEN_CONFIG.json",
        "solver": ("iso", "pcg", 3),
        "anchor_tokens": ("operator.At(measurement)",),
    },
    "gaussian_deblur": {
        "root": ROOT / "linear" / "gaussian_deblur" / "code",
        "runner": "run_sd35_gaussian_deblur.py",
        "config": "FROZEN_CONFIG.json",
        "solver": ("iso", "pcg", 3),
        "anchor_tokens": ("_pixel_anchor", "anchor_regularization"),
    },
    "motion_deblur": {
        "root": ROOT / "linear" / "motion_deblur" / "code",
        "runner": "run_sd35_motion_deblur.py",
        "config": "FROZEN_CONFIG.json",
        "solver": ("iso", "pcg", 3),
        "anchor_tokens": ("_pixel_anchor", "anchor_regularization"),
    },
    "nonlinear_deblur": {
        "root": ROOT / "nonlinear" / "nonlinear_deblur" / "code",
        "runner": "run_sd35_nonlinear_deblur.py",
        "config": "FROZEN_CONFIG.json",
        "solver": ("iso", "gmres", 5),
        "anchor_tokens": ("pixel_anchor = measurement.detach().clone()",),
    },
    "jpeg": {
        "root": ROOT / "nonlinear" / "jpeg" / "code",
        "runner": "run_sd35_jpeg.py",
        "config": "FROZEN_CONFIG.json",
        "solver": ("iso", "gmres", 3),
        "anchor_tokens": (
            "pixel_anchor = saved_measurement.detach().clone()",
            "ste_roundtrip",
        ),
    },
    "hdr": {
        "root": ROOT / "nonlinear" / "hdr" / "code",
        "runner": "run_sd35_hdr.py",
        "config": "FROZEN_CONFIG.json",
        "solver": ("iso", "pcg", 3),
        "anchor_tokens": ("return (self.measurement / 2.0).float()",),
    },
    "colorization": {
        "root": ROOT / "nonlinear" / "colorization" / "code",
        "runner": "run_sd35_colorization.py",
        "config": "FROZEN_CONFIG.json",
        "solver": ("iso", "pcg", 3),
        "anchor_tokens": ("prior_chroma_lifted", "bounded_pseudoinverse_project"),
    },
}

FORBIDDEN_ACTIVE_TOKENS = (
    "previous_raw_delta",
    "previous_smoothed_delta",
    "task_specific_terminal_readout",
    "terminal_readout_mode",
    "terminal_projection",
    "damped_dc_readout",
    "terminal_edge_harmonization",
)


def close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def config_view(task: str, record: dict) -> dict:
    if task == "box_inpainting":
        node = record["algorithm"]
        return {
            "steps": node["outer_flow_levels"],
            "tau": node["tau_anchor"],
            "noise": node["observation_noise"],
            "covariance": node["observation_covariance_diagonal"],
            "posterior_outer": node["posterior_outer_iterations"],
            "covariance_mode": node["covariance_mode"],
            "solver": node["linear_solver"],
            "iterations": node["linear_iterations"],
            "extrapolation": node["extrapolation_mode"],
            "output": node["formal_output"],
            "prompt": record["server"]["prompt"],
            "guidance": record["model"]["guidance_scale"],
        }
    if task == "random_inpainting":
        node = record["dpf"]
        return {
            "steps": node["outer_flow_levels"],
            "tau": node["tau_anchor"],
            "noise": record["observation_noise"],
            "covariance": node["observation_covariance_diagonal"],
            "posterior_outer": node["posterior_outer_iterations"],
            "covariance_mode": node["covariance_mode"],
            "solver": node["linear_solver"],
            "iterations": node["linear_iterations"],
            "extrapolation": node["extrapolation_mode"],
            "output": record["formal_output"],
            "prompt": record["model"]["prompt"],
            "guidance": record["model"]["guidance_scale"],
        }
    if task == "hdr":
        node = record["common_solver"]
        return {
            "steps": node["outer_flow_levels"],
            "tau": node["tau_anchor"],
            "noise": record["task"]["observation_noise"],
            "covariance": node["observation_covariance_diagonal"],
            "posterior_outer": node["posterior_outer_iterations"],
            "covariance_mode": "iso",
            "solver": node["posterior_solver"],
            "iterations": node["posterior_iterations"],
            "extrapolation": record["primary"]["extrapolation_mode"],
            "output": node["formal_output"],
            "prompt": record["model"]["prompt"],
            "guidance": record["model"]["guidance_scale"],
        }
    if task == "colorization":
        node = record["single_primary"]
        return {
            "steps": node["outer_flow_levels"],
            "tau": node["tau_anchor"],
            "noise": record["task"]["observation_noise"],
            "covariance": node["observation_covariance_diagonal"],
            "posterior_outer": node["posterior_outer_iterations"],
            "covariance_mode": "iso",
            "solver": node["posterior_solver"],
            "iterations": node["posterior_iterations"],
            "extrapolation": node["extrapolation_mode"],
            "output": node["formal_output"],
            "prompt": record["model"]["prompt"],
            "guidance": record["model"]["guidance_scale"],
        }

    steps = record["outer_flow_levels"]
    tau = record["tau_anchor"]
    noise = record["observation_noise"]
    covariance = record["observation_covariance_diagonal"]
    posterior_outer = record.get(
        "posterior_outer_iterations",
        record.get("gn_outer_iterations", record.get("gn_outer_default")),
    )
    covariance_mode = record["covariance_mode"]
    solver = record.get("posterior_solver", record.get("linear_solver"))
    iterations = record.get(
        "posterior_iterations",
        record.get("posterior_solver_iterations", record.get("linear_iterations")),
    )
    return {
        "steps": steps,
        "tau": tau,
        "noise": noise,
        "covariance": covariance,
        "posterior_outer": posterior_outer,
        "covariance_mode": covariance_mode,
        "solver": solver,
        "iterations": iterations,
        "extrapolation": record["extrapolation_mode"],
        "output": record["formal_output"],
        "prompt": record["prompt"],
        "guidance": record["guidance_scale"],
    }


def verify_config(task: str, spec: dict) -> None:
    path = spec["root"] / spec["config"]
    record = json.loads(path.read_text(encoding="utf-8"))
    node = config_view(task, record)
    assert node["steps"] == 10, (task, node["steps"])
    close(float(node["tau"]), 0.5, f"{task}.tau_anchor")
    close(float(node["noise"]), SIGMA_Y, f"{task}.sigma_y")
    close(float(node["covariance"]), SIGMA_Y_SQ, f"{task}.Sigma_y")
    assert node["posterior_outer"] == 1, (task, node["posterior_outer"])
    expected_covariance, expected_solver, expected_iterations = spec["solver"]
    assert node["covariance_mode"] == expected_covariance, task
    assert node["solver"] == expected_solver, task
    assert node["iterations"] == expected_iterations, task
    assert node["extrapolation"] == "adaptive", task
    assert node["output"] == "direct_decode_D_Z_t0", task
    assert node["prompt"] == PROMPT, task
    close(float(node["guidance"]), 1.0, f"{task}.guidance")


def verify_runner(task: str, spec: dict) -> None:
    root = spec["root"]
    runner = root / spec["runner"]
    source = runner.read_text(encoding="utf-8")
    ast.parse(source, filename=str(runner))
    required = (
        "add_fixed_measurement_noise",
        "--measurement_noise_std",
        "default=0.005",
        "--epsilon_post",
        "default=2.5e-5",
        'args.steps != 10',
        "args.posterior_outer_iterations != 1",
    )
    for token in required:
        if token not in source:
            raise AssertionError(f"{task}: runner missing {token!r}")
    for token in FORBIDDEN_ACTIVE_TOKENS:
        if token in source:
            raise AssertionError(f"{task}: runner contains forbidden {token!r}")

    prompt_path = root / "paper_prompt.txt"
    if prompt_path.read_text(encoding="utf-8").strip() != PROMPT:
        raise AssertionError(f"{task}: prompt mismatch")

    protocol = root / "sd35_dpf" / "paper_protocol.py"
    protocol_source = protocol.read_text(encoding="utf-8")
    for token in ("20260711", "torch.randn", "torch.complex"):
        if token not in protocol_source:
            raise AssertionError(f"{task}: noise protocol missing {token!r}")


def verify_algorithm1_core(task: str, spec: dict) -> None:
    root = spec["root"]
    core = root / "sd35_dpf" / "solver.py"
    source = core.read_text(encoding="utf-8")
    ast.parse(source, filename=str(core))
    required = (
        "(state.bridge_state - t * anchor_latent) / (1.0 - t)",
        "self.model.clean_prediction(zbar, s, model_timestep)",
        "residual = measurement - prediction",
        "delta, linear_info",
        "state_direction = (1.0 - rho_sigma) * delta",
        "(next_measurement_1 - next_measurement_0) / eta_fd_step",
        "eta_raw_batch = eta_numerator / eta_denominator",
        "corrected_endpoint = mu_prior +",
        "* delta",
        "rho_t = t_next / t",
        "bridge_first = corrected_endpoint + rho_t",
        "current_u = 1.0 / t",
        "delta_u_prev_tensor = current_u - state.previous_u",
        "delta_u_curr_tensor = next_u - current_u",
        "extrapolation_q = scale_tensor",
        "corrected_endpoint - state.previous_corrected_endpoint",
        "perturbation_direction = extrapolation_q / (1.0 - t_next)",
        "beta_batch = beta_raw_batch.clamp(0.0, 1.0)",
        "float(t_next.detach().cpu()) > 0.0",
        "previous_corrected_endpoint=corrected_endpoint.detach()",
        '"formal_output": "direct_decode_D_Z_t0"',
    )
    for token in required:
        if token not in source:
            raise AssertionError(f"{task}: core missing {token!r}")
    for token in ("previous_raw_delta", "previous_smoothed_delta"):
        if token in source:
            raise AssertionError(f"{task}: obsolete direction state remains")


def verify_task_adapter(task: str, spec: dict) -> None:
    root = spec["root"]
    sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (root / "sd35_dpf").glob("*.py")
    )
    for token in spec["anchor_tokens"]:
        if token not in sources:
            raise AssertionError(f"{task}: task adapter missing {token!r}")


def main() -> None:
    for task, spec in TASKS.items():
        verify_config(task, spec)
        verify_runner(task, spec)
        verify_algorithm1_core(task, spec)
        verify_task_adapter(task, spec)
    print(
        "PASS: all ten SD3.5 tasks match the paper protocol and Algorithm 1 "
        "core; formal outputs are direct D(Z_t0) decodes."
    )


if __name__ == "__main__":
    main()
