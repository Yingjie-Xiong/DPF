#!/usr/bin/env python3
"""Paper Algorithm 1 runner for ImageNet-256 compressed sensing.

This is a CS-specific linear-task runner.  The fixed compressed-sensing operator
is the DPS v2 normalized Walsh-Hadamard operator with a fixed permutation and
1/4 retained coefficients.  Its rows are orthonormal, so A A^T = I and the
paper anchor uses the exact adjoint A^T directly.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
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


def measurement_inner_flat(a, b):
    return (a.flatten(1) * b.flatten(1)).sum(dim=1, keepdim=True)


def measurement_norm_flat(a):
    return a.flatten(1).norm(dim=1, keepdim=True)


def pcg_measurement_flat(matvec, rhs, *, regularizer, max_iters, tol, psd_floor):
    x = torch.zeros_like(rhs)
    residual = rhs.clone()
    rhs_norm = measurement_norm_flat(rhs).clamp_min(1e-12)
    inv_precond = 1.0 / max(float(regularizer), 1e-12)
    z = residual * inv_precond
    direction = z.clone()
    rz_old = measurement_inner_flat(residual, z).clamp_min(0.0)
    rel = measurement_norm_flat(residual) / rhs_norm
    used_iters = 0
    def expand_batch(value):
        return value.view(rhs.shape[0], *([1] * (rhs.ndim - 1)))

    for iteration in range(int(max_iters)):
        mat_direction = matvec(direction)
        denom = measurement_inner_flat(direction, mat_direction)
        if psd_floor > 0:
            direction_norm_sq = measurement_inner_flat(direction, direction).clamp_min(1e-12)
            curvature = denom / direction_norm_sq
            floor_shift = (float(psd_floor) - curvature).clamp_min(0.0)
            mat_direction = mat_direction + expand_batch(floor_shift) * direction
            denom = denom + floor_shift * direction_norm_sq
        active = denom > 1e-12
        if not bool(active.any().item()):
            break
        alpha = torch.where(active, rz_old / denom.clamp_min(1e-12), torch.zeros_like(denom))
        x = x + expand_batch(alpha) * direction
        residual = residual - expand_batch(alpha) * mat_direction
        rel = measurement_norm_flat(residual) / rhs_norm
        used_iters = iteration + 1
        if float(rel.max().item()) <= float(tol):
            break
        z = residual * inv_precond
        rz_new = measurement_inner_flat(residual, z).clamp_min(0.0)
        beta = rz_new / rz_old.clamp_min(1e-30)
        direction = z + expand_batch(beta) * direction
        rz_old = rz_new
    return x, used_iters, rel.view(-1)


def call_operator(operator, x):
    return operator(x)


def fwht_normalized(vec, channels=3, img_dim=256):
    a = vec.reshape(vec.shape[0], channels, img_dim * img_dim).clone()
    h = 1
    while h < img_dim * img_dim:
        a = a.reshape(vec.shape[0], channels, -1, h * 2)
        left = a[:, :, :, :h].clone()
        right = a[:, :, :, h : 2 * h].clone()
        a[:, :, :, :h] = left + right
        a[:, :, :, h : 2 * h] = left - right
        h *= 2
    return a.reshape(vec.shape[0], channels, img_dim * img_dim) / img_dim


def make_cs_adjoint(operator, image_shape, device, dtype):
    channels = int(getattr(operator, "channels", image_shape[1]))
    img_dim = int(getattr(operator, "img_dim", image_shape[-1]))
    divisor = int(getattr(operator, "divisor", 4))
    num_pixels = img_dim * img_dim
    keep = channels * num_pixels // divisor
    keep_positions = keep // channels
    perm = operator.perm.to(device=device).long()
    if keep_positions * channels != keep:
        raise ValueError(f"CS keep={keep} is not divisible by channels={channels}")

    def adjoint(measurement):
        measurement = measurement.to(device=device, dtype=dtype)
        batch = measurement.shape[0]
        vals = measurement.reshape(batch, keep_positions, channels).permute(0, 2, 1).contiguous()
        coeff = torch.zeros(batch, channels, num_pixels, device=device, dtype=dtype)
        coeff[:, :, perm[:keep_positions]] = vals
        image = fwht_normalized(coeff, channels=channels, img_dim=img_dim).reshape(batch, channels, img_dim, img_dim)
        return image

    return adjoint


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


def posterior_direction_cs(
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

    weights, used_iters, rel = pcg_measurement_flat(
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


def sample_cs(model, operator, measurement, clean_shape, args, seed):
    device = measurement.device
    dtype = measurement.dtype
    adjoint = make_cs_adjoint(operator, clean_shape, device, dtype)
    anchor = adjoint(measurement).detach()
    anchor_trace = {
        "anchor_type": "minimum_norm_adjoint_lift",
        "anchor_residual_rms": [float(v) for v in measurement_rms(measurement - call_operator(operator, anchor)).detach().cpu().view(-1)],
        "anchor_rms": [float(v) for v in batch_rms(anchor).detach().cpu().view(-1)],
    }

    if seed is not None:
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

    sigmas = build_sigma_grid(model, args, device)
    sigmas[-1] = 0.0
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
        return posterior_direction_cs(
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
    parser.add_argument("--save-dir", default="results/dpf_compressed_sensing")
    parser.add_argument("--name", default=None)
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--end-id", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=12, help="number of outer noise levels")
    parser.add_argument("--tau-anchor", type=float, default=0.5)
    parser.add_argument("--sigma-schedule", choices=("spgd50", "vp_native", "log"), default="vp_native")
    parser.add_argument("--sigma-max", type=float, default=20.0)
    parser.add_argument("--sigma-min", type=float, default=0.1)
    parser.add_argument("--sigma-floor", type=float, default=5e-4)
    parser.add_argument("--custom-sigmas", default=None)
    parser.add_argument("--eps-post", type=float, default=2.5e-5)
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

    run_name = args.name or f"dpf_paper12_compressed_sensing_{args.start_id}_{args.end_id}"
    root = Path(args.save_dir) / run_name
    sample_dir = root / "samples"
    anchor_dir = root / "anchor_lift"
    tensor_dir = root / "sample_tensors"
    root.mkdir(parents=True, exist_ok=True)

    clean_all = []
    samples_all = []
    traces = {}

    for idx, image_id in enumerate(image_ids):
        image_seed = args.seed + int(image_id)
        set_seed(image_seed)
        clean = load_clean(args.data_root, image_id, device=device).detach()
        clean_measurement = load_clean_degraded(
            args.data_root,
            "compressed_sensing",
            image_id,
            device=device,
        ).detach()
        measurement, noise_rms = add_fixed_measurement_noise(
            clean_measurement,
            image_index=int(image_id),
            noise_std=args.obs_sigma,
        )
        operator = get_fixed_operator(args.data_root, "compressed_sensing", image_id=image_id, device=device)
        sample, anchor, trace = sample_cs(
            model,
            operator,
            measurement,
            clean.shape,
            args,
            image_seed,
        )
        sample = sample.detach()
        trace["measurement_noise_rms"] = noise_rms
        clean_all.append(clean.detach().cpu())
        samples_all.append(sample.detach().cpu())
        traces[image_id] = trace
        if args.save_samples:
            save_png(sample[0], sample_dir / f"{image_id}.png")
            save_png(anchor.clamp(-1, 1)[0], anchor_dir / f"{image_id}.png")
        if args.save_tensors:
            tensor_dir.mkdir(parents=True, exist_ok=True)
            torch.save(sample.detach().cpu(), tensor_dir / f"{image_id}_sample.pt")
        progress = {"processed": idx + 1, "total": len(image_ids), "last_image_id": image_id}
        (root / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")

    clean_tensor = torch.cat(clean_all, dim=0)
    sample_tensor = torch.cat(samples_all, dim=0)
    metrics = evaluator.report(clean_tensor, clean_tensor, sample_tensor)
    markdown = evaluator.display(metrics)
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (root / "eval.md").write_text(markdown, encoding="utf-8")
    (root / "trace.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
    config = {
        "method": "DPF-paper-Algorithm-1",
        "task": "compressed_sensing",
        "data_root": args.data_root,
        "image_ids": image_ids,
        "measurement_source": "fixed clean degradation plus Gaussian noise",
        "measurement_noise_std": args.obs_sigma,
        "operator": "normalized_walsh_hadamard_fixed_perm_keep_1_over_4",
        "anchor": "A^T y",
        "tau_anchor": args.tau_anchor,
        "eps_post": args.eps_post,
        "sigma_schedule": args.sigma_schedule,
        "steps": args.steps,
        "sigma_max": args.sigma_max,
        "sigma_min": args.sigma_min,
        "sigma_floor": args.sigma_floor,
        "eta_min": args.eta_min,
        "eta_max": args.eta_max,
        "eps_eta": args.eps_eta,
        "eps_beta": args.eps_beta,
        "posterior_pcg_iters": args.posterior_pcg_iters,
        "posterior_pcg_tol": args.posterior_pcg_tol,
        "posterior_psd_floor": args.posterior_psd_floor,
        "model_config": args.model_config,
        "custom_sigmas": args.custom_sigmas,
        "higher_order": "adaptive corrected-endpoint extrapolation",
        "final_output": "direct Z_t0; no task-specific terminal readout",
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if not args.quiet:
        print(f"finish {run_name}")
        print(markdown)
    else:
        print(f"finish {run_name}", flush=True)


if __name__ == "__main__":
    main()
