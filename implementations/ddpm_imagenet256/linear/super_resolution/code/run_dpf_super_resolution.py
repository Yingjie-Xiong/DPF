#!/usr/bin/env python3
"""Paper Algorithm 1 runner for ImageNet-256 4x super-resolution.

The task-specific code supplies the fixed low-resolution operator, paper anchor,
and Tweedie covariance-aware posterior solve. The shared core owns strict bridge
initialization, adaptive gain, corrected-endpoint extrapolation, and direct
``Z_t0`` output.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

COMMON_DIR = None
for ancestor in Path(__file__).resolve().parents:
    common_dir = ancestor / "common"
    if (common_dir / "paper_algorithm1.py").exists():
        COMMON_DIR = common_dir
        sys.path.insert(0, str(common_dir))
        operator_dir = ancestor.parent.parent / "operators" / "ddpm_imagenet256"
        sys.path.insert(0, str(operator_dir))
        break
if COMMON_DIR is None:
    raise RuntimeError("Cannot locate the packaged DDPM common runtime.")

from dps_fixed_operators import get_fixed_operator, load_clean, load_clean_degraded
from eval import Evaluator, get_eval_fn
from model import get_model
from matrix_free import (
    pcg_measurement as _pcg_measurement,
    vjp_operator as _vjp_operator,
)
from paper_algorithm1 import (
    run_pixel_dpf_algorithm1,
    tweedie_covariance_apply,
)
from paper_protocol import add_fixed_measurement_noise


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_records(root, start, end):
    manifest = Path(root) / "metadata" / "tensor_manifest_00000_01000.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    records = sorted(payload["records"], key=lambda record: int(record["idx"]))
    return [record for record in records if start <= int(record["idx"]) < end]


def norm_to_uint8(x):
    x = (x.detach().float().cpu() * 0.5 + 0.5).clamp(0, 1)
    x = x.permute(1, 2, 0).numpy() * 255.0
    return x.round().astype(np.uint8)


def save_png(tensor, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(norm_to_uint8(tensor)).save(str(path))


def batch_rms(x):
    return x.flatten(1).pow(2).mean(dim=1).sqrt().view(-1, 1, 1, 1)


def measurement_rms(x):
    return x.flatten(1).pow(2).mean(dim=1).sqrt().view(-1, 1, 1, 1)


def call_operator(operator, x):
    return operator(x)


def make_adjoint(operator, image_shape, device, dtype):
    zeros = torch.zeros(image_shape, device=device, dtype=dtype)

    def adjoint(vec):
        return _vjp_operator(operator, zeros, vec)

    return adjoint


def solve_aat(operator, adjoint, rhs, eps, max_iters, tol, psd_floor=0.0):
    def matvec(w):
        return call_operator(operator, adjoint(w)) + float(eps) * w

    weights, used_iters, rel = _pcg_measurement(
        matvec,
        rhs,
        regularizer=float(eps),
        max_iters=int(max_iters),
        tol=float(tol),
        psd_floor=float(psd_floor),
    )
    return weights, used_iters, rel


def data_consistent_lift(operator, adjoint, measurement, image_shape, eps, max_iters, tol, upsample_mode):
    height, width = image_shape[-2:]
    if upsample_mode == "bicubic":
        x_up = F.interpolate(measurement, size=(height, width), mode="bicubic", align_corners=False)
    elif upsample_mode == "bilinear":
        x_up = F.interpolate(measurement, size=(height, width), mode="bilinear", align_corners=False)
    else:
        raise ValueError(f"unknown upsample_mode: {upsample_mode}")
    residual = measurement - call_operator(operator, x_up)
    weights, used_iters, rel = solve_aat(operator, adjoint, residual, eps, max_iters, tol)
    lift = x_up + adjoint(weights)
    return lift, {
        "x_up_residual_rms": float(measurement_rms(residual).max().item()),
        "lift_residual_rms": float(measurement_rms(measurement - call_operator(operator, lift)).max().item()),
        "lift_pcg_iters": int(used_iters),
        "lift_pcg_rel": [float(v) for v in rel.detach().cpu().view(-1)],
    }


def spgd_sigma_grid(steps, sigma_max, sigma_min, sigma_floor, device):
    p = 7.0
    r = torch.linspace(0.0, 1.0, int(steps), device=device)
    sigmas = (float(sigma_max) ** (1.0 / p) + r * (float(sigma_min) ** (1.0 / p) - float(sigma_max) ** (1.0 / p))) ** p
    sigmas = torch.cat([sigmas, sigmas.new_tensor([float(sigma_floor)])]).to(torch.float32)
    return sigmas.clamp_min(float(sigma_floor)).clamp_max(float(sigma_max))


def vp_native_sigma_grid(model, steps, sigma_max, sigma_floor, device):
    precond = getattr(model, "model", None)
    if precond is None or not hasattr(precond, "sigma") or not hasattr(precond, "sigma_inv"):
        raise ValueError("vp_native schedule requires model.model.sigma/sigma_inv")
    native_start = precond.sigma_inv(torch.as_tensor(float(sigma_max), device=device)).float()
    native_end = precond.sigma_inv(torch.as_tensor(float(sigma_floor), device=device)).float()
    if hasattr(precond, "M"):
        max_index = int(precond.M) - 1
        start_index = int(round(float(native_start.item()) * max_index))
        end_index = int(round(float(native_end.item()) * max_index))
        indices = torch.linspace(start_index, end_index, int(steps) + 1, device=device).round().clamp(0, max_index)
        native = indices / max_index
    else:
        native = torch.linspace(float(native_start.item()), float(native_end.item()), int(steps) + 1, device=device)
    return precond.sigma(native).to(device=device, dtype=torch.float32).clamp_min(float(sigma_floor)).clamp_max(float(sigma_max))


def build_sigma_grid(model, args, device):
    if args.custom_sigmas:
        values = [float(item.strip()) for item in args.custom_sigmas.split(",") if item.strip()]
        if len(values) != args.steps + 1:
            raise ValueError(f"--custom-sigmas length must equal steps+1={args.steps + 1}")
        sigmas = torch.as_tensor(values, device=device, dtype=torch.float32)
        return sigmas.clamp_min(float(args.sigma_floor)).clamp_max(float(args.sigma_max))
    if args.sigma_schedule == "spgd50":
        return spgd_sigma_grid(args.steps, args.sigma_max, args.sigma_min, args.sigma_floor, device)
    if args.sigma_schedule == "vp_native":
        return vp_native_sigma_grid(model, args.steps, args.sigma_max, args.sigma_floor, device)
    if args.sigma_schedule == "log":
        log_grid = torch.linspace(math.log(args.sigma_max), math.log(args.sigma_floor), args.steps + 1, device=device)
        return log_grid.exp().to(torch.float32)
    raise ValueError(f"unknown sigma_schedule: {args.sigma_schedule}")


def posterior_direction_sr(
    clean_predictor,
    operator,
    adjoint,
    measurement,
    z_bar,
    mu_prior,
    sigma,
    args,
):
    sigma_value = float(sigma)
    residual = measurement - call_operator(operator, mu_prior)

    def cov_apply(direction):
        return tweedie_covariance_apply(
            state=z_bar,
            sigma=sigma_value,
            direction=direction,
            clean_predictor=clean_predictor,
        )

    def matvec(w):
        return call_operator(operator, cov_apply(adjoint(w))) + float(args.eps_post) * w

    weights, used_iters, rel = _pcg_measurement(
        matvec,
        residual,
        regularizer=float(args.eps_post),
        max_iters=int(args.posterior_pcg_iters),
        tol=float(args.posterior_pcg_tol),
        psd_floor=float(args.posterior_psd_floor),
    )
    delta = cov_apply(adjoint(weights))
    return delta.detach(), {
        "posterior_covariance": "tweedie_autodiff_jvp",
        "observation_covariance": float(args.eps_post),
        "posterior_pcg_iters": int(used_iters),
        "posterior_pcg_rel": [float(v) for v in rel.detach().cpu().view(-1)],
    }


def sample_sr(model, operator, measurement, clean_shape, args, seed):
    device = measurement.device
    dtype = measurement.dtype
    adjoint = make_adjoint(operator, clean_shape, device, dtype)
    anchor, anchor_trace = data_consistent_lift(
        operator,
        adjoint,
        measurement,
        clean_shape,
        args.eps_anchor,
        args.anchor_pcg_iters,
        args.anchor_pcg_tol,
        args.upsample_mode,
    )

    sigmas = build_sigma_grid(model, args, device)
    sigmas[-1] = 0.0
    if seed is not None:
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
    noise = torch.randn_like(anchor)

    def clean_predictor(state, sigma_value):
        if sigma_value == 0.0:
            return state
        sigma_vec = torch.full(
            (state.shape[0],),
            float(sigma_value),
            device=state.device,
        )
        return model.tweedie(state, sigma_vec)

    def direction_fn(state, mu_prior, sigma_value):
        return posterior_direction_sr(
            clean_predictor,
            operator,
            adjoint,
            measurement,
            state,
            mu_prior,
            sigma_value,
            args,
        )

    sample, trace = run_pixel_dpf_algorithm1(
        anchor=anchor,
        measurement=measurement,
        sigmas=sigmas,
        tau_anchor=args.tau_anchor,
        clean_predictor=clean_predictor,
        measurement_fn=lambda image: call_operator(operator, image),
        posterior_direction=direction_fn,
        noise=noise,
        eta_min=args.eta_min,
        eta_max=args.eta_max,
        epsilon_eta=args.eps_eta,
        epsilon_beta=args.eps_beta,
    )
    trace["anchor"] = anchor_trace
    return sample.detach(), anchor.detach(), trace


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="your path")
    parser.add_argument(
        "--model-config",
        default=str(COMMON_DIR / "configs" / "model" / "imagenet256ddpm.yaml"),
    )
    parser.add_argument("--save-dir", default="results/dpf_super_resolution")
    parser.add_argument("--name", default=None)
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--end-id", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=12, help="number of outer noise levels")
    parser.add_argument("--tau-anchor", type=float, default=0.5)
    parser.add_argument("--sigma-schedule", choices=("spgd50", "vp_native", "log"), default="vp_native")
    parser.add_argument("--sigma-max", type=float, default=2.5)
    parser.add_argument("--sigma-min", type=float, default=0.1)
    parser.add_argument("--sigma-floor", type=float, default=5e-4)
    parser.add_argument("--custom-sigmas", default=None)
    parser.add_argument("--upsample-mode", choices=("bicubic", "bilinear"), default="bicubic")
    parser.add_argument("--eps-anchor", type=float, default=1e-4)
    parser.add_argument("--eps-post", type=float, default=2.5e-5)
    parser.add_argument("--anchor-pcg-iters", type=int, default=50)
    parser.add_argument("--anchor-pcg-tol", type=float, default=1e-5)
    parser.add_argument("--posterior-pcg-iters", type=int, default=3)
    parser.add_argument("--posterior-pcg-tol", type=float, default=1e-3)
    parser.add_argument("--posterior-psd-floor", type=float, default=0.0)
    parser.add_argument("--eps-eta", type=float, default=1e-12)
    parser.add_argument("--eps-beta", type=float, default=1e-12)
    parser.add_argument("--obs-sigma", type=float, default=0.005)
    parser.add_argument("--eta-min", type=float, default=0.0)
    parser.add_argument("--eta-max", type=float, default=3.0)
    parser.add_argument("--save-samples", action="store_true")
    parser.add_argument("--save-tensors", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_device(f"cuda:{args.gpu}")
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")
    set_seed(args.seed)

    model_config = load_yaml(args.model_config)
    model = get_model(**model_config, device=str(device))
    model.eval()

    evaluator = Evaluator([get_eval_fn(name) for name in ["psnr", "ssim", "lpips"]])
    records = load_records(args.data_root, args.start_id, args.end_id)
    image_ids = [record["image_id"] for record in records]
    if not image_ids:
        raise ValueError(f"No records found in [{args.start_id}, {args.end_id}).")

    if args.steps != 12:
        raise ValueError("The paper protocol uses 12 outer noise levels.")
    run_name = args.name or f"dpf_paper12_super_resolution_{args.start_id}_{args.end_id}"
    root = Path(args.save_dir) / run_name
    sample_dir = root / "samples"
    degraded_lr_dir = root / "degraded_lr64"
    degraded_dir = root / "degraded"
    anchor_dir = root / "anchor_lift"
    tensor_dir = root / "sample_tensors"
    root.mkdir(parents=True, exist_ok=True)

    clean_all = []
    degraded_all = []
    samples_all = []
    traces = {}

    for idx, image_id in enumerate(image_ids):
        image_seed = args.seed + int(image_id)
        set_seed(image_seed)
        clean = load_clean(args.data_root, image_id, device=device).detach()
        clean_measurement = load_clean_degraded(
            args.data_root,
            "super_resolution",
            image_id,
            device=device,
        ).detach()
        measurement, noise_rms = add_fixed_measurement_noise(
            clean_measurement,
            image_index=int(image_id),
            noise_std=args.obs_sigma,
        )
        operator = get_fixed_operator(args.data_root, "super_resolution", image_id=image_id, device=device)

        sample, anchor, trace = sample_sr(
            model,
            operator,
            measurement,
            clean.shape,
            args,
            image_seed,
        )
        trace["measurement_noise_rms"] = noise_rms
        sample_clamped = sample.detach().clamp(-1, 1)
        if not torch.isfinite(sample_clamped).all():
            raise FloatingPointError(f"Non-finite sample for image_id={image_id}.")

        degraded_up = F.interpolate(measurement, size=clean.shape[-2:], mode="bicubic", align_corners=False).clamp(-1, 1)
        clean_all.append(clean.cpu())
        degraded_all.append(degraded_up.cpu())
        samples_all.append(sample_clamped.cpu())
        traces[image_id] = trace

        if args.save_samples:
            save_png(sample_clamped[0], sample_dir / f"{image_id}.png")
            save_png(measurement[0], degraded_lr_dir / f"{image_id}.png")
            save_png(degraded_up[0], degraded_dir / f"{image_id}.png")
            save_png(anchor.detach().clamp(-1, 1)[0], anchor_dir / f"{image_id}.png")
        if args.save_tensors:
            tensor_dir.mkdir(parents=True, exist_ok=True)
            torch.save(sample_clamped[0].cpu(), tensor_dir / f"{image_id}.pt")

        (root / "progress.json").write_text(
            json.dumps({"processed": idx + 1, "total": len(image_ids), "last_image_id": image_id}, indent=2),
            encoding="utf-8",
        )
        if not args.quiet:
            print(
                f"processed {idx + 1}/{len(image_ids)} {image_id} "
                f"final_measurement_rms={trace.get('final_measurement_rms')}",
                flush=True,
            )

    clean_cat = torch.cat(clean_all, dim=0)
    degraded_cat = torch.cat(degraded_all, dim=0)
    samples_cat = torch.cat(samples_all, dim=0)
    results = evaluator.report(clean_cat, degraded_cat, samples_cat)
    markdown_text = evaluator.display(results)

    (root / "eval.md").write_text(markdown_text, encoding="utf-8")
    (root / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (root / "trace.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps(
            {
                "method": "DPF-paper-Algorithm1",
                "task": "super_resolution",
                "data_root": str(Path(args.data_root).resolve()),
                "image_ids": image_ids,
                "measurement_source": "fixed clean degradation plus Gaussian noise",
                "observation_noise_std": args.obs_sigma,
                "observation_covariance": args.obs_sigma**2,
                "eps_anchor": args.eps_anchor,
                "eps_post": args.eps_post,
                "sigma_schedule": args.sigma_schedule,
                "steps": args.steps,
                "sigma_max": args.sigma_max,
                "sigma_min": args.sigma_min,
                "sigma_floor": args.sigma_floor,
                "tau_anchor": args.tau_anchor,
                "posterior_pcg_iters": args.posterior_pcg_iters,
                "eta_bounds": [args.eta_min, args.eta_max],
                "epsilon_eta": args.eps_eta,
                "epsilon_beta": args.eps_beta,
                "higher_order": "adaptive corrected-endpoint extrapolation",
                "final_output": "direct Z_t0; no task-specific terminal readout",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(markdown_text)
    print(f"finish {run_name}!")


if __name__ == "__main__":
    main()
