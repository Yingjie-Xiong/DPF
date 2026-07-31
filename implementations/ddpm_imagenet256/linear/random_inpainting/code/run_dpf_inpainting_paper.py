#!/usr/bin/env python3
"""Paper Algorithm 1 for fixed box/random inpainting on ImageNet-256."""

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

from dps_fixed_operators import get_fixed_operator, load_clean, load_degraded

from eval import Evaluator, get_eval_fn
from model import get_model
from paper_algorithm1 import (
    run_pixel_dpf_algorithm1,
    tweedie_covariance_apply,
)
from paper_protocol import add_fixed_measurement_noise


INPAINTING_TASKS = ("box_inpainting", "random_inpainting")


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
    return [
        record
        for record in records
        if start <= int(record["idx"]) < end
    ]


def norm_to_uint8(x):
    x = (x.detach().float().cpu() * 0.5 + 0.5).clamp(0, 1)
    x = x.permute(1, 2, 0).numpy() * 255.0
    return x.round().astype(np.uint8)


def save_png(tensor, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(norm_to_uint8(tensor)).save(str(path))


def batch_inner(a, b):
    return (a.flatten(1) * b.flatten(1)).sum(dim=1, keepdim=True)


def batch_norm(a):
    return batch_inner(a, a).sqrt()


def batch_rms(a):
    return a.flatten(1).pow(2).mean(dim=1).sqrt().view(-1, 1, 1, 1)


def pcg_measurement(matvec, rhs, regularizer, max_iters, tol):
    solution = torch.zeros_like(rhs)
    residual = rhs.clone()
    rhs_norm = batch_norm(rhs).clamp_min(1e-12)
    preconditioned = residual / max(float(regularizer), 1e-12)
    direction = preconditioned.clone()
    rz_old = batch_inner(residual, preconditioned).clamp_min(0.0)
    relative = batch_norm(residual) / rhs_norm
    used_iters = 0

    for iteration in range(int(max_iters)):
        response = matvec(direction)
        denom = batch_inner(direction, response)
        active = denom > 1e-12
        if not bool(active.any().item()):
            break
        alpha = torch.where(
            active,
            rz_old / denom.clamp_min(1e-12),
            torch.zeros_like(denom),
        )
        alpha_view = alpha.view(
            rhs.shape[0],
            *([1] * (rhs.ndim - 1)),
        )
        solution = solution + alpha_view * direction
        residual = residual - alpha_view * response
        relative = batch_norm(residual) / rhs_norm
        used_iters = iteration + 1
        if float(relative.max().item()) <= float(tol):
            break
        preconditioned = residual / max(float(regularizer), 1e-12)
        rz_new = batch_inner(residual, preconditioned).clamp_min(0.0)
        beta = rz_new / rz_old.clamp_min(1e-30)
        beta_view = beta.view(
            rhs.shape[0],
            *([1] * (rhs.ndim - 1)),
        )
        direction = preconditioned + beta_view * direction
        rz_old = rz_new
    return solution, used_iters, relative.view(-1)


def vp_native_sigma_grid(model, steps, sigma_max, sigma_floor, device):
    precond = getattr(model, "model", None)
    if (
        precond is None
        or not hasattr(precond, "sigma")
        or not hasattr(precond, "sigma_inv")
    ):
        raise ValueError("vp_native requires model.model.sigma/sigma_inv")
    native_start = precond.sigma_inv(
        torch.as_tensor(float(sigma_max), device=device)
    ).float()
    native_end = precond.sigma_inv(
        torch.as_tensor(float(sigma_floor), device=device)
    ).float()
    if hasattr(precond, "M"):
        max_index = int(precond.M) - 1
        start_index = int(round(float(native_start.item()) * max_index))
        end_index = int(round(float(native_end.item()) * max_index))
        indices = torch.linspace(
            start_index,
            end_index,
            int(steps) + 1,
            device=device,
        ).round().clamp(0, max_index)
        if torch.unique(indices).numel() != indices.numel():
            raise ValueError("native DDPM schedule contains duplicate indices")
        native = indices / max_index
    else:
        native = torch.linspace(
            float(native_start.item()),
            float(native_end.item()),
            int(steps) + 1,
            device=device,
        )
    sigmas = precond.sigma(native).to(
        device=device,
        dtype=torch.float32,
    )
    return sigmas.clamp_min(float(sigma_floor)).clamp_max(float(sigma_max))


def build_sigma_grid(model, args, device):
    if args.custom_sigmas:
        values = [
            float(value.strip())
            for value in args.custom_sigmas.split(",")
            if value.strip()
        ]
        if len(values) != args.steps + 1:
            raise ValueError("--custom-sigmas must contain steps+1 levels")
        return torch.as_tensor(values, device=device, dtype=torch.float32)
    if args.sigma_schedule == "vp_native":
        return vp_native_sigma_grid(
            model,
            args.steps,
            args.sigma_max,
            args.sigma_floor,
            device,
        )
    if args.sigma_schedule == "log":
        return torch.linspace(
            math.log(args.sigma_max),
            math.log(args.sigma_floor),
            args.steps + 1,
            device=device,
        ).exp().to(torch.float32)
    raise ValueError(f"unknown sigma schedule: {args.sigma_schedule}")


def sample_inpainting(model, measurement, mask, args, seed):
    anchor = mask * measurement
    device = anchor.device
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
        residual = mask * (measurement - mu_prior)

        def covariance(direction):
            return tweedie_covariance_apply(
                state=state,
                sigma=sigma_value,
                direction=direction,
                clean_predictor=clean_predictor,
            )

        def matvec(weights):
            return (
                mask * covariance(mask * weights)
                + float(args.eps_post) * weights
            )

        weights, used_iters, relative = pcg_measurement(
            matvec,
            residual,
            args.eps_post,
            args.posterior_pcg_iters,
            args.posterior_pcg_tol,
        )
        delta = covariance(mask * weights)
        return delta.detach(), {
            "posterior_covariance": "tweedie_autodiff_jvp",
            "observation_covariance": float(args.eps_post),
            "posterior_pcg_iters": int(used_iters),
            "posterior_pcg_rel": [
                float(value)
                for value in relative.detach().cpu().view(-1)
            ],
        }

    sample, trace = run_pixel_dpf_algorithm1(
        anchor=anchor,
        measurement=measurement,
        sigmas=sigmas,
        tau_anchor=args.tau_anchor,
        clean_predictor=clean_predictor,
        measurement_fn=lambda image: mask * image,
        posterior_direction=direction_fn,
        noise=noise,
        eta_min=args.eta_min,
        eta_max=args.eta_max,
        epsilon_eta=args.eps_eta,
        epsilon_beta=args.eps_beta,
    )
    trace["anchor"] = {
        "anchor_type": "M times y",
        "observed_fraction": float(mask.float().mean().detach().cpu()),
    }
    return sample.detach(), anchor.detach(), trace


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=INPAINTING_TASKS)
    parser.add_argument(
        "--data-root",
        default="your path",
    )
    parser.add_argument(
        "--model-config",
        default=str(COMMON_DIR / "configs" / "model" / "imagenet256ddpm.yaml"),
    )
    parser.add_argument("--save-dir", default="results/dpf_inpainting_paper")
    parser.add_argument("--name", default=None)
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--end-id", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=12, help="number of outer noise levels")
    parser.add_argument("--tau-anchor", type=float, default=0.5)
    parser.add_argument(
        "--sigma-schedule",
        choices=("vp_native", "log"),
        default="vp_native",
    )
    parser.add_argument("--sigma-max", type=float, default=100.0)
    parser.add_argument("--sigma-floor", type=float, default=5e-4)
    parser.add_argument("--custom-sigmas", default=None)
    parser.add_argument("--eps-post", type=float, default=2.5e-5)
    parser.add_argument("--posterior-pcg-iters", type=int, default=8)
    parser.add_argument("--posterior-pcg-tol", type=float, default=1e-3)
    parser.add_argument("--eps-eta", type=float, default=1e-12)
    parser.add_argument("--eps-beta", type=float, default=1e-12)
    parser.add_argument("--eta-min", type=float, default=0.0)
    parser.add_argument("--eta-max", type=float, default=10.0)
    parser.add_argument("--obs-sigma", type=float, default=0.005)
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
    evaluator = Evaluator(
        [get_eval_fn(name) for name in ["psnr", "ssim", "lpips"]]
    )
    records = load_records(args.data_root, args.start_id, args.end_id)
    image_ids = [record["image_id"] for record in records]
    if not image_ids:
        raise ValueError(f"No records found in [{args.start_id}, {args.end_id}).")
    if args.steps != 12:
        raise ValueError("The paper protocol uses 12 outer noise levels.")

    run_name = args.name or (
        f"dpf_paper12_{args.task}_{args.start_id}_{args.end_id}"
    )
    root = Path(args.save_dir) / run_name
    sample_dir = root / "samples"
    anchor_dir = root / "anchor"
    tensor_dir = root / "sample_tensors"
    root.mkdir(parents=True, exist_ok=True)

    clean_all = []
    degraded_all = []
    sample_all = []
    traces = {}
    for image_id in image_ids:
        image_seed = args.seed + int(image_id)
        set_seed(image_seed)
        clean = load_clean(
            args.data_root,
            image_id,
            device=device,
        ).detach()
        clean_measurement = load_degraded(
            args.data_root,
            args.task,
            image_id,
            device=device,
        ).detach()
        operator = get_fixed_operator(
            args.data_root,
            args.task,
            image_id=image_id,
            device=device,
        )
        mask = operator.mask.detach().to(
            device=device,
            dtype=clean_measurement.dtype,
        )
        noisy_full, _ = add_fixed_measurement_noise(
            clean_measurement,
            image_index=int(image_id),
            noise_std=args.obs_sigma,
        )
        measurement = clean_measurement + mask * (
            noisy_full - clean_measurement
        )
        observed_mask = mask.expand_as(measurement)
        noise_rms = float(
            (
                (measurement - clean_measurement).square().sum()
                / observed_mask.sum().clamp_min(1.0)
            ).sqrt().item()
        )
        sample, anchor, trace = sample_inpainting(
            model,
            measurement,
            mask,
            args,
            image_seed,
        )
        trace["measurement_noise_rms"] = noise_rms
        traces[image_id] = trace
        clean_all.append(clean.detach().cpu())
        degraded_all.append(measurement.detach().cpu())
        sample_all.append(sample.detach().cpu())

        if args.save_samples:
            save_png(sample[0], sample_dir / f"{image_id}.png")
            save_png(anchor[0], anchor_dir / f"{image_id}.png")
        if args.save_tensors:
            tensor_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                sample.detach().cpu(),
                tensor_dir / f"{image_id}.pt",
            )
        progress = {
            "processed": len(sample_all),
            "total": len(image_ids),
            "last_image_id": image_id,
        }
        (root / "progress.json").write_text(
            json.dumps(progress, indent=2),
            encoding="utf-8",
        )

    clean_batch = torch.cat(clean_all, dim=0)
    degraded_batch = torch.cat(degraded_all, dim=0)
    sample_batch = torch.cat(sample_all, dim=0)
    metrics = evaluator.report(
        clean_batch,
        degraded_batch,
        sample_batch,
    )
    markdown = evaluator.display(metrics)
    (root / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (root / "eval.md").write_text(markdown, encoding="utf-8")
    (root / "trace.json").write_text(
        json.dumps(traces, indent=2),
        encoding="utf-8",
    )
    config = vars(args).copy()
    config.update(
        {
            "method": "DPF-paper-Algorithm-1",
            "operator": "fixed per-image inpainting mask",
            "observation": "fixed observed pixels plus Gaussian noise",
            "anchor": "M times y",
            "posterior": "Tweedie covariance-aware masking with PCG",
            "higher_order": "adaptive corrected-endpoint extrapolation",
            "final_output": "direct Z_t0; no inpainting terminal readout",
        }
    )
    (root / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if not args.quiet:
        print(f"finish {run_name}")
        print(markdown)
    else:
        print(f"finish {run_name}", flush=True)


if __name__ == "__main__":
    main()
