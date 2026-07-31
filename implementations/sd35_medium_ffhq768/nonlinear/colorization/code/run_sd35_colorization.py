#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

PUBLIC_OPERATOR_ROOT = Path("your path")
if str(PUBLIC_OPERATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(PUBLIC_OPERATOR_ROOT))

from fixed_sd35_operators import load_operator_and_measurement  # noqa: E402
from sd35_dpf.colorization_solver import (  # noqa: E402
    ColorizationConstraint,
    ColorizationDPFConfig,
    ColorizationDPFSolver,
)
from sd35_dpf.model import SD35CleanPredictor  # noqa: E402
from sd35_dpf.paper_protocol import add_fixed_measurement_noise  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper-protocol latent DPF for SD3.5 colorization"
    )
    parser.add_argument("--model_path", default="your path")
    parser.add_argument(
        "--prompt_file",
        default=str(Path(__file__).resolve().with_name("paper_prompt.txt")),
    )
    parser.add_argument(
        "--negative_prompt_file",
        default="",
    )
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--data_root", default="your path")
    parser.add_argument("--degraded_root", default="your path")
    parser.add_argument("--dataset", default="FFHQ768")
    parser.add_argument(
        "--output_dir",
        default="your path",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1, help="exclusive")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--base_seed", type=int, default=20260715)
    parser.add_argument("--steps", type=int, default=10, help="number of outer flow levels")
    parser.add_argument("--schedule_mode", default="flowdps_finite")
    parser.add_argument("--tau_anchor", type=float, default=0.5)
    parser.add_argument("--linear_iterations", type=int, default=3)
    parser.add_argument("--linear_tolerance", type=float, default=0.0)
    parser.add_argument("--measurement_noise_std", type=float, default=0.005)
    parser.add_argument("--epsilon_post", type=float, default=2.5e-5)
    parser.add_argument("--epsilon_eta", type=float, default=1.0e-8)
    parser.add_argument("--epsilon_beta", type=float, default=1.0e-8)
    parser.add_argument("--eta_min", type=float, default=0.0)
    parser.add_argument("--eta_max", type=float, default=2.0)
    parser.add_argument("--transport_backtracking_steps", type=int, default=4)
    parser.add_argument(
        "--transport_residual_gating",
        action="store_true",
        help="non-paper ablation: backtrack eta against the true next residual",
    )
    parser.add_argument(
        "--extrapolation_mode",
        choices=["none", "adaptive"],
        default="adaptive",
    )
    parser.add_argument("--measurement_fd_rms", type=float, default=1.0e-3)
    parser.add_argument(
        "--posterior_outer_iterations",
        type=int,
        choices=[1, 2],
        default=1,
    )
    parser.add_argument("--iterated_gn_s_min", type=float, default=0.3)
    parser.add_argument("--iterated_gn_s_max", type=float, default=0.7)
    parser.add_argument("--iterated_gn_backtracking_steps", type=int, default=4)
    parser.add_argument("--anchor_refine_steps", type=int, default=0)
    parser.add_argument("--anchor_refine_lr", type=float, default=0.1)
    parser.add_argument("--anchor_refine_weight", type=float, default=1.0e-3)
    parser.add_argument(
        "--color_anchor_mode",
        choices=["grayscale", "prior_chroma_lifted"],
        default="prior_chroma_lifted",
    )
    parser.add_argument("--save_anchor", action="store_true")
    parser.add_argument("--save_measurement", action="store_true")
    parser.add_argument(
        "--save_raw_pt",
        action="store_true",
        help="save the unclipped direct VAE output tensor (off for the formal full run)",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="resume safely by loading complete per-image diagnostics",
    )
    return parser.parse_args()


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        if image.size != (768, 768):
            raise ValueError(f"expected 768x768 image, got {image.size}: {path}")
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def save_png(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    value = image.detach().float().cpu()
    if value.shape[1] == 1:
        value = value.repeat(1, 3, 1, 1)
    array = (
        ((value[0].permute(1, 2, 0) + 1.0) * 127.5)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .numpy()
    )
    Image.fromarray(array).save(path)


def save_pt(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(image.detach().float().cpu(), path)


def quality_metrics(reference: torch.Tensor, estimate: torch.Tensor) -> dict[str, float | None]:
    reference01 = ((reference.detach().float().cpu() + 1.0) / 2.0).clamp(0, 1)
    estimate01 = ((estimate.detach().float().cpu() + 1.0) / 2.0).clamp(0, 1)
    if estimate01.shape[1] == 1:
        estimate01 = estimate01.repeat(1, 3, 1, 1)
    mse = float((reference01 - estimate01).square().mean())
    psnr = float("inf") if mse == 0.0 else -10.0 * math.log10(mse)
    try:
        from skimage.metrics import structural_similarity

        ssim = float(
            structural_similarity(
                reference01[0].permute(1, 2, 0).numpy(),
                estimate01[0].permute(1, 2, 0).numpy(),
                channel_axis=2,
                data_range=1.0,
            )
        )
    except Exception:
        ssim = None
    return {"psnr": psnr, "ssim": ssim}


def color_metrics(reference: torch.Tensor, estimate: torch.Tensor) -> dict[str, float | None]:
    reference01 = ((reference.detach().float().cpu()[0] + 1.0) / 2.0).clamp(0, 1)
    estimate01 = ((estimate.detach().float().cpu()[0] + 1.0) / 2.0).clamp(0, 1)
    channel_centered = estimate01 - estimate01.mean(dim=0, keepdim=True)
    result: dict[str, float | None] = {
        "mean_rgb_chroma_rms": float(channel_centered.square().mean().sqrt()),
    }
    try:
        from skimage.color import rgb2hsv, rgb2lab

        reference_lab = rgb2lab(reference01.permute(1, 2, 0).numpy())
        estimate_lab = rgb2lab(estimate01.permute(1, 2, 0).numpy())
        difference = estimate_lab - reference_lab
        reference_chroma = np.linalg.norm(reference_lab[..., 1:3], axis=-1)
        estimate_chroma = np.linalg.norm(estimate_lab[..., 1:3], axis=-1)
        reference_saturation = rgb2hsv(reference01.permute(1, 2, 0).numpy())[
            ..., 1
        ]
        estimate_saturation = rgb2hsv(estimate01.permute(1, 2, 0).numpy())[
            ..., 1
        ]
        result["mean_delta_e76"] = float(np.linalg.norm(difference, axis=-1).mean())
        result["mean_ab_error"] = float(
            np.linalg.norm(difference[..., 1:3], axis=-1).mean()
        )
        result["mean_lab_chroma"] = float(estimate_chroma.mean())
        result["reference_mean_lab_chroma"] = float(reference_chroma.mean())
        result["lab_chroma_ratio"] = float(
            estimate_chroma.mean() / max(float(reference_chroma.mean()), 1.0e-12)
        )
        result["mean_hsv_saturation"] = float(estimate_saturation.mean())
        result["reference_mean_hsv_saturation"] = float(
            reference_saturation.mean()
        )
    except Exception:
        result["mean_delta_e76"] = None
        result["mean_ab_error"] = None
        result["mean_lab_chroma"] = None
        result["reference_mean_lab_chroma"] = None
        result["lab_chroma_ratio"] = None
        result["mean_hsv_saturation"] = None
        result["reference_mean_hsv_saturation"] = None
    return result


def json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def main() -> None:
    args = parse_args()
    if not 0 <= args.start < args.end <= 1000:
        raise ValueError("require 0 <= start < end <= 1000")
    if args.schedule_mode != "flowdps_finite" or args.steps != 10:
        raise ValueError("the paper protocol requires 10 outer flow levels on flowdps_finite")
    if args.posterior_outer_iterations != 1:
        raise ValueError("Algorithm 1 uses one posterior correction per flow level")
    device = torch.device(args.device)
    prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"empty prompt file: {args.prompt_file}")
    negative_prompt = (
        Path(args.negative_prompt_file).read_text(encoding="utf-8").strip()
        if args.negative_prompt_file
        else ""
    )
    if args.guidance_scale < 1.0:
        raise ValueError("guidance_scale must be at least 1")
    model_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ColorizationDPFConfig(
        steps=args.steps,
        schedule_mode=args.schedule_mode,
        tau_anchor=args.tau_anchor,
        covariance_mode="iso",
        linear_solver="pcg",
        linear_iterations=args.linear_iterations,
        linear_tolerance=args.linear_tolerance,
        epsilon_post=args.epsilon_post,
        epsilon_eta=args.epsilon_eta,
        epsilon_beta=args.epsilon_beta,
        eta_min=args.eta_min,
        eta_max=args.eta_max,
        eta_schedule_mode="constant",
        transport_residual_gating=args.transport_residual_gating,
        transport_backtracking_steps=args.transport_backtracking_steps,
        extrapolation_mode=args.extrapolation_mode,
        measurement_fd_rms=args.measurement_fd_rms,
        anchor_refine_steps=args.anchor_refine_steps,
        anchor_refine_lr=args.anchor_refine_lr,
        anchor_refine_weight=args.anchor_refine_weight,
        particles=1,
        posterior_outer_iterations=args.posterior_outer_iterations,
        iterated_gn_s_min=args.iterated_gn_s_min,
        iterated_gn_s_max=args.iterated_gn_s_max,
        iterated_gn_backtracking_steps=args.iterated_gn_backtracking_steps,
        color_anchor_mode=args.color_anchor_mode,
    )
    run_config = vars(args) | {
        "task": "colorization",
        "operator_name": "colorization_rgb_to_gray",
        "operator_formula": "clip(sum_c weight_c*x_c,-0.9,0.9)",
        "operator_weights": [0.3333, 0.3334, 0.3333],
        "resolution": 768,
        "observation_noise": args.measurement_noise_std,
        "observation_covariance_diagonal": args.epsilon_post,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "guidance_scale": args.guidance_scale,
        "extra_source_noise": "none",
        "bridge_noise": "enabled",
        "formal_output": "direct_decode_D_Z_t0",
    }
    (output_dir / "config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    model = SD35CleanPredictor(
        args.model_path,
        prompt,
        negative_prompt=negative_prompt,
        guidance_scale=args.guidance_scale,
        device=device,
        model_dtype=model_dtype,
    )
    solver = ColorizationDPFSolver(model, config)
    records: list[dict[str, Any]] = []

    for image_index in range(args.start, args.end):
        public_operator, measurement, record = load_operator_and_measurement(
            "colorization",
            dataset=args.dataset,
            index=image_index,
            degraded_root=args.degraded_root,
            device=device,
        )
        measurement = measurement.float().clamp(-0.9, 0.9)
        stem = record.source_stem
        diagnostic_path = output_dir / "diagnostics" / f"{stem}.json"
        complete_outputs = [
            diagnostic_path,
            output_dir / "raw_decoded" / f"{stem}.png",
            output_dir / "reconstructed" / f"{stem}.png",
            output_dir / "reconstructed_unclipped_pt" / f"{stem}.pt",
        ]
        if args.save_raw_pt:
            complete_outputs.append(output_dir / "raw_decoded_pt" / f"{stem}.pt")
        if args.skip_existing and all(path.is_file() for path in complete_outputs):
            existing = json.loads(diagnostic_path.read_text(encoding="utf-8"))
            records.append(existing)
            print(
                json.dumps(
                    {
                        "index": image_index,
                        "name": record.source_name,
                        "status": "skipped_existing",
                    }
                ),
                flush=True,
            )
            continue
        reference = load_image(Path(args.data_root) / record.source_name, device)
        saved_measurement_mismatch = float(
            (
                public_operator.A(reference).float().clamp(-0.9, 0.9)
                - measurement
            )
            .square()
            .mean()
            .sqrt()
            .cpu()
        )
        if saved_measurement_mismatch > 1.0e-6:
            raise RuntimeError(
                f"public colorization measurement replay mismatch: {saved_measurement_mismatch}"
            )
        measurement, measurement_noise_rms = add_fixed_measurement_noise(
            measurement,
            image_index=image_index,
            noise_std=args.measurement_noise_std,
        )
        operator = ColorizationConstraint(public_operator, measurement)
        sample_seed = args.base_seed + image_index
        sample_started_at = time.perf_counter()
        result = solver.reconstruct(
            measurement,
            operator,
            sample_seed=sample_seed,
            image_shape=reference.shape,
        )
        runtime_seconds = time.perf_counter() - sample_started_at
        save_png(result.raw_clipped, output_dir / "raw_decoded" / f"{stem}.png")
        if args.save_raw_pt:
            save_pt(result.raw_unclipped, output_dir / "raw_decoded_pt" / f"{stem}.pt")
        save_png(result.raw_clipped, output_dir / "reconstructed" / f"{stem}.png")
        save_pt(
            result.raw_unclipped,
            output_dir / "reconstructed_unclipped_pt" / f"{stem}.pt",
        )
        if args.save_anchor:
            save_png(
                result.grayscale_anchor,
                output_dir / "grayscale_anchor" / f"{stem}.png",
            )
            save_png(
                result.temporary_prior_proposal.clamp(-1.0, 1.0),
                output_dir / "temporary_prior_proposal" / f"{stem}.png",
            )
            save_png(
                result.color_lifted_unbounded.clamp(-1.0, 1.0),
                output_dir / "color_lifted_unbounded" / f"{stem}.png",
            )
            save_png(
                result.color_lifted_anchor,
                output_dir / "color_lifted_anchor" / f"{stem}.png",
            )
            save_png(result.pixel_anchor, output_dir / "pixel_anchor" / f"{stem}.png")
            save_png(
                result.anchor_decoded,
                output_dir / "vae_anchor_decoded" / f"{stem}.png",
            )
        if args.save_measurement:
            save_png(measurement, output_dir / "measurement" / f"{stem}.png")

        candidate_images = {
            "measurement": measurement,
            "pixel_anchor": result.pixel_anchor,
            "temporary_prior_proposal": result.temporary_prior_proposal.clamp(
                -1.0, 1.0
            ),
            "color_lifted_unbounded": result.color_lifted_unbounded.clamp(
                -1.0, 1.0
            ),
            "color_lifted_anchor": result.color_lifted_anchor,
            "raw": result.raw_clipped,
        }
        candidate_metrics = {
            name: quality_metrics(reference, image)
            | color_metrics(reference, image if image.shape[1] == 3 else image.repeat(1, 3, 1, 1))
            for name, image in candidate_images.items()
        }
        per_image = {
            "image_index": image_index,
            "source_name": record.source_name,
            "sample_seed": sample_seed,
            "runtime_seconds": runtime_seconds,
            "saved_measurement_mismatch_rms": saved_measurement_mismatch,
            "measurement_noise_rms": measurement_noise_rms,
            "metrics": candidate_metrics,
            "diagnostics": result.diagnostics,
            "trace": result.trace,
        }
        (output_dir / "diagnostics").mkdir(parents=True, exist_ok=True)
        diagnostic_path.write_text(
            json.dumps(json_safe(per_image), indent=2),
            encoding="utf-8",
        )
        records.append(per_image)
        print(
            json.dumps(
                {
                    "index": image_index,
                    "name": record.source_name,
                    "runtime_seconds": runtime_seconds,
                    "raw": candidate_metrics["raw"],
                    "raw_measurement_rms": result.diagnostics[
                        "raw_unclipped_measurement_rms"
                    ],
                    "nonzero_alpha_steps": result.diagnostics["nonzero_alpha_steps"],
                }
            ),
            flush=True,
        )

    metric_names = [
        "measurement",
        "temporary_prior_proposal",
        "color_lifted_unbounded",
        "color_lifted_anchor",
        "raw",
    ]
    summary: dict[str, Any] = {
        "status": "complete",
        "count": len(records),
        "start": args.start,
        "end": args.end,
        "extrapolation_mode": args.extrapolation_mode,
        "posterior_outer_iterations": args.posterior_outer_iterations,
        "color_anchor_mode": args.color_anchor_mode,
        "formal_output": "direct_decode_D_Z_t0",
        "save_raw_pt": args.save_raw_pt,
        "mean_runtime_seconds": float(np.mean([row["runtime_seconds"] for row in records])),
        "records": records,
    }
    for candidate_name in metric_names:
        for metric_name in (
            "psnr",
            "ssim",
            "mean_delta_e76",
            "mean_ab_error",
            "mean_lab_chroma",
            "lab_chroma_ratio",
            "mean_hsv_saturation",
        ):
            values = [row["metrics"][candidate_name][metric_name] for row in records]
            valid = [float(value) for value in values if value is not None]
            summary[f"mean_{candidate_name}_{metric_name}"] = (
                float(np.mean(valid)) if valid else None
            )
    (output_dir / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
