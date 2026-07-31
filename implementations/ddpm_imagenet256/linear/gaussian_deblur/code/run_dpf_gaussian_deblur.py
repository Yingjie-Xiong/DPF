#!/usr/bin/env python3
"""Paper Algorithm 1 runner for ImageNet-256 Gaussian deblurring.

This runner matches the fixed DPS v2 Gaussian blur operator exactly.  The fixed
operator uses reflect-padding grouped convolution, so the adjoint is computed by
VJP rather than by a circular FFT approximation. The fixed paper measurement
includes Gaussian noise with standard deviation 0.005.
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
from paper_algorithm1 import run_pixel_dpf_algorithm1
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


def image_inner_flat(a, b):
    return (a.flatten(1) * b.flatten(1)).sum(dim=1, keepdim=True)


def call_operator(operator, x):
    return operator(x)


def make_linear_adjoint(operator, image_shape, device, dtype):
    # Exact VJP adjoint for the fixed reflect-padding convolution H.
    spatial_shape = tuple(image_shape[1:])

    def adjoint(v):
        v = v.to(device=device, dtype=dtype)
        with torch.enable_grad():
            x = torch.zeros((v.shape[0],) + spatial_shape, device=device, dtype=dtype, requires_grad=True)
            y = call_operator(operator, x)
            grad = torch.autograd.grad((y * v).sum(), x, create_graph=False, retain_graph=False)[0]
        return grad.detach()

    return adjoint


def pcg_image(matvec, rhs, *, regularizer, max_iters, tol):
    x = torch.zeros_like(rhs)
    r = rhs - matvec(x)
    p = r.clone()
    rr = image_inner_flat(r, r).clamp_min(1e-30)
    init = rr.sqrt().clamp_min(1e-12)
    used = 0
    for i in range(int(max_iters)):
        Ap = matvec(p)
        denom = image_inner_flat(p, Ap).clamp_min(float(regularizer) * image_inner_flat(p, p).clamp_min(1e-30))
        alpha = rr / denom.clamp_min(1e-30)
        view = alpha.view(rhs.shape[0], *([1] * (rhs.ndim - 1)))
        x = x + view * p
        r = r - view * Ap
        rr_new = image_inner_flat(r, r).clamp_min(1e-30)
        used = i + 1
        rel = rr_new.sqrt() / init
        if float(rel.max().item()) <= float(tol):
            rr = rr_new
            break
        beta = rr_new / rr
        beta_view = beta.view(rhs.shape[0], *([1] * (rhs.ndim - 1)))
        p = r + beta_view * p
        rr = rr_new
    rel = rr.sqrt() / init
    return x, used, rel.detach()


def relative_system_residual(matvec, solution, rhs):
    residual = matvec(solution) - rhs
    return (batch_rms(residual) / batch_rms(rhs).clamp_min(1e-12)).detach()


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
        if torch.unique(indices).numel() != indices.numel():
            raise ValueError(
                "vp_native sigma grid has duplicate native indices; "
                f"steps={steps}, start_index={start_index}, end_index={end_index}"
            )
        native = indices / max_index
    else:
        native = torch.linspace(float(native_start.item()), float(native_end.item()), int(steps) + 1, device=device)
    sigmas = precond.sigma(native).to(device=device, dtype=torch.float32).clamp_min(float(sigma_floor)).clamp_max(float(sigma_max))
    if not torch.all(sigmas[:-1] > sigmas[1:]):
        raise ValueError(f"vp_native sigma grid must be strictly decreasing, got {[float(v) for v in sigmas.detach().cpu()]}")
    return sigmas


def build_sigma_grid(model, args, device):
    if args.custom_sigmas:
        values = [float(item.strip()) for item in args.custom_sigmas.split(",") if item.strip()]
        if len(values) != args.steps + 1:
            raise ValueError(f"--custom-sigmas length must equal steps+1={args.steps + 1}")
        return torch.as_tensor(values, device=device, dtype=torch.float32).clamp_min(float(args.sigma_floor)).clamp_max(float(args.sigma_max))
    if args.sigma_schedule == "vp_native":
        return vp_native_sigma_grid(model, args.steps, args.sigma_max, args.sigma_floor, device)
    if args.sigma_schedule == "spgd50":
        sigmas = spgd_sigma_grid(args.steps, args.sigma_max, args.sigma_min, args.sigma_floor, device)
        if not torch.all(sigmas[:-1] > sigmas[1:]):
            raise ValueError(f"spgd50 sigma grid must be strictly decreasing, got {[float(v) for v in sigmas.detach().cpu()]}")
        return sigmas
    if args.sigma_schedule == "log":
        sigmas = torch.linspace(math.log(args.sigma_max), math.log(args.sigma_floor), args.steps + 1, device=device).exp().to(torch.float32)
        if not torch.all(sigmas[:-1] > sigmas[1:]):
            raise ValueError(f"log sigma grid must be strictly decreasing, got {[float(v) for v in sigmas.detach().cpu()]}")
        return sigmas
    raise ValueError(f"unknown sigma_schedule: {args.sigma_schedule}")


def posterior_direction_blur(
    operator,
    adjoint,
    measurement,
    mu_prior,
    sigma,
    args,
):
    sigma_value = float(sigma)
    residual = measurement - call_operator(operator, mu_prior)
    prior_var = max(float(args.prior_var_scale) * sigma_value * sigma_value, float(args.prior_var_floor))

    def matvec(w):
        return prior_var * call_operator(operator, adjoint(w)) + float(args.eps_post) * w

    weights, used_iters, rel = pcg_image(
        matvec,
        residual,
        regularizer=float(args.eps_post),
        max_iters=int(args.posterior_pcg_iters),
        tol=float(args.posterior_pcg_tol),
    )
    system_rel = relative_system_residual(matvec, weights, residual)
    delta = prior_var * adjoint(weights)
    trace = {
        "prior_var": prior_var,
        "posterior_covariance": "isotropic_sigma_squared",
        "observation_covariance": float(args.eps_post),
        "posterior_pcg_iters": int(used_iters),
        "posterior_pcg_rel": [float(v) for v in rel.detach().cpu().view(-1)],
        "posterior_true_system_rel": [float(v) for v in system_rel.detach().cpu().view(-1)],
    }
    return delta.detach(), trace


def regularized_anchor(operator, adjoint, measurement, args):
    def matvec(w):
        return call_operator(operator, adjoint(w)) + float(args.anchor_reg) * w

    weights, used_iters, rel = pcg_image(
        matvec,
        measurement,
        regularizer=float(args.anchor_reg),
        max_iters=int(args.anchor_pcg_iters),
        tol=float(args.anchor_pcg_tol),
    )
    system_rel = relative_system_residual(matvec, weights, measurement)
    anchor = adjoint(weights)
    trace = {
        "anchor_type": "regularized_adjoint_inverse_blur_vjp",
        "anchor_reg": float(args.anchor_reg),
        "anchor_pcg_iters": int(used_iters),
        "anchor_pcg_rel": [float(v) for v in rel.detach().cpu().view(-1)],
        "anchor_true_system_rel": [float(v) for v in system_rel.detach().cpu().view(-1)],
        "anchor_residual_rms": [float(v) for v in batch_rms(measurement - call_operator(operator, anchor)).detach().cpu().view(-1)],
        "anchor_rms": [float(v) for v in batch_rms(anchor).detach().cpu().view(-1)],
    }
    return anchor.detach(), trace


def sample_gaussian_deblur(model, operator, measurement, clean_shape, args, seed):
    device = measurement.device
    dtype = measurement.dtype
    adjoint = make_linear_adjoint(operator, clean_shape, device, dtype)
    anchor, anchor_trace = regularized_anchor(operator, adjoint, measurement, args)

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
        return posterior_direction_blur(
            operator,
            adjoint,
            measurement,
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
    parser.add_argument("--save-dir", default="results/dpf_gaussian_deblur")
    parser.add_argument("--name", default=None)
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--end-id", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=12, help="number of outer noise levels")
    parser.add_argument("--tau-anchor", type=float, default=0.5)
    parser.add_argument("--sigma-schedule", choices=("vp_native", "spgd50", "log"), default="vp_native")
    parser.add_argument("--sigma-max", type=float, default=100.0)
    parser.add_argument("--sigma-min", type=float, default=0.1)
    parser.add_argument("--sigma-floor", type=float, default=5e-4)
    parser.add_argument("--custom-sigmas", default=None)
    parser.add_argument("--anchor-reg", type=float, default=1e-3)
    parser.add_argument("--anchor-pcg-iters", type=int, default=50)
    parser.add_argument("--anchor-pcg-tol", type=float, default=1e-5)
    parser.add_argument("--eps-post", type=float, default=2.5e-5)
    parser.add_argument("--prior-var-scale", type=float, default=1.0)
    parser.add_argument("--prior-var-floor", type=float, default=1e-8)
    parser.add_argument("--posterior-pcg-iters", type=int, default=10)
    parser.add_argument("--posterior-pcg-tol", type=float, default=1e-4)
    parser.add_argument("--eps-eta", type=float, default=1e-12)
    parser.add_argument("--eps-beta", type=float, default=1e-12)
    parser.add_argument("--obs-sigma", type=float, default=0.005)
    parser.add_argument("--eta-min", type=float, default=0.0)
    parser.add_argument("--eta-max", type=float, default=10.0)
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

    run_name = args.name or f"dpf_paper12_gaussian_deblur_{args.start_id}_{args.end_id}"
    root = Path(args.save_dir) / run_name
    sample_dir = root / "samples"
    anchor_dir = root / "anchor_lift"
    degraded_dir = root / "degraded_clean"
    tensor_dir = root / "sample_tensors"
    root.mkdir(parents=True, exist_ok=True)

    clean_all = []
    sample_all = []
    traces = {}

    operator = get_fixed_operator(args.data_root, "gaussian_deblur", device=device)
    for image_id in image_ids:
        image_seed = args.seed + int(image_id)
        set_seed(image_seed)
        clean = load_clean(args.data_root, image_id, device=device).detach()
        clean_measurement = load_clean_degraded(
            args.data_root,
            "gaussian_deblur",
            image_id,
            device=device,
        ).detach()
        measurement, noise_rms = add_fixed_measurement_noise(
            clean_measurement,
            image_index=int(image_id),
            noise_std=args.obs_sigma,
        )
        sample, anchor, trace = sample_gaussian_deblur(model, operator, measurement, clean.shape, args, image_seed)
        trace["measurement_noise_rms"] = noise_rms
        sample_clamped = sample.clamp(-1, 1)
        with torch.no_grad():
            trace["final"] = {
                "unclamped_meas_rms": [float(v) for v in batch_rms(measurement - call_operator(operator, sample)).detach().cpu().view(-1)],
                "clamped_meas_rms": [float(v) for v in batch_rms(measurement - call_operator(operator, sample_clamped)).detach().cpu().view(-1)],
                "out_of_range_fraction": [float(v) for v in ((sample < -1.0) | (sample > 1.0)).float().flatten(1).mean(dim=1).detach().cpu().view(-1)],
                "max_overshoot": [float(v) for v in torch.maximum((sample - 1.0).clamp_min(0.0), (-1.0 - sample).clamp_min(0.0)).flatten(1).max(dim=1).values.detach().cpu().view(-1)],
            }
        clean_all.append(clean.detach().cpu())
        sample_all.append(sample.detach().cpu())
        traces[image_id] = trace
        if args.save_samples:
            save_png(sample_clamped[0], sample_dir / f"{image_id}.png")
            save_png(anchor[0].clamp(-1, 1), anchor_dir / f"{image_id}.png")
            save_png(measurement[0].clamp(-1, 1), degraded_dir / f"{image_id}.png")
        if args.save_tensors:
            tensor_dir.mkdir(parents=True, exist_ok=True)
            torch.save(sample.detach().cpu(), tensor_dir / f"{image_id}.pt")
        progress = {"processed": len(sample_all), "total": len(image_ids), "last_image_id": image_id}
        (root / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"[{run_name}] processed {progress['processed']}/{progress['total']} image_id={image_id}", flush=True)

    clean_batch = torch.cat(clean_all, dim=0)
    sample_batch = torch.cat(sample_all, dim=0)
    metrics = evaluator.report(clean_batch, clean_batch, sample_batch)
    markdown = evaluator.display(metrics)
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (root / "eval.md").write_text(markdown, encoding="utf-8")

    (root / "trace.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
    config = vars(args).copy()
    config.update({
        "method": "DPF-paper-Algorithm-1",
        "task": "gaussian_deblur",
        "observation": "fixed clean degradation plus Gaussian noise",
        "operator": "fixed BlurFixed reflect-padding grouped conv2d",
        "posterior_model": "scalar_covariance_prior_var_sigma2_identity",
        "anchor": "A^T(AA^T+lambda_a I)^-1 y",
        "higher_order": "adaptive corrected-endpoint extrapolation",
        "final_output": "direct Z_t0; no task-specific terminal readout",
    })
    (root / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
