#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

PUBLIC_OPERATOR_ROOT = Path("your path")
if str(PUBLIC_OPERATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(PUBLIC_OPERATOR_ROOT))

from fixed_sd35_operators import load_operator_and_measurement  # noqa: E402
from sd35_dpf import (  # noqa: E402
    InpaintingDPFConfig,
    InpaintingDPFSolver,
    SD35CleanPredictor,
)
from sd35_dpf.paper_protocol import add_fixed_measurement_noise  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper-protocol latent DPF for FFHQ768 random inpainting"
    )
    parser.add_argument("--model_path", default="your path")
    parser.add_argument(
        "--prompt_file",
        default=str(Path(__file__).resolve().with_name("paper_prompt.txt")),
    )
    parser.add_argument("--data_root", default="your path")
    parser.add_argument("--degraded_root", default="your path")
    parser.add_argument("--dataset", default="FFHQ768")
    parser.add_argument(
        "--output_dir",
        default="your path",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--end",
        type=int,
        default=1,
        help="exclusive; defaults to one image so a bare command cannot launch a full run",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--base_seed", type=int, default=20260706)
    parser.add_argument("--steps", type=int, default=10, help="number of outer flow levels")
    parser.add_argument(
        "--schedule_mode",
        choices=["custom_finite", "scheduler_finite", "flowdps_finite"],
        default="flowdps_finite",
    )
    parser.add_argument("--tau_anchor", type=float, default=0.5)
    parser.add_argument(
        "--covariance_mode",
        choices=["iso", "tweedie_jvp", "tweedie_fd", "tweedie_fd_xs"],
        default="tweedie_fd_xs",
    )
    parser.add_argument(
        "--linear_solver",
        choices=["auto", "pcg", "bicgstab", "gmres"],
        default="gmres",
    )
    parser.add_argument("--linear_iterations", type=int, default=3)
    parser.add_argument("--linear_tolerance", type=float, default=0.0)
    parser.add_argument("--measurement_noise_std", type=float, default=0.005)
    parser.add_argument("--epsilon_post", type=float, default=2.5e-5)
    parser.add_argument("--epsilon_eta", type=float, default=1.0e-8)
    parser.add_argument("--epsilon_beta", type=float, default=1.0e-8)
    parser.add_argument("--eta_min", type=float, default=0.0)
    parser.add_argument("--eta_max", type=float, default=2.0)
    parser.add_argument(
        "--eta_schedule_mode",
        choices=["constant", "late_cap"],
        default="constant",
    )
    parser.add_argument("--eta_switch_s", type=float, default=0.3)
    parser.add_argument("--eta_low_max", type=float, default=0.5)
    parser.add_argument(
        "--extrapolation_mode",
        choices=["none", "adaptive"],
        default="adaptive",
    )
    parser.add_argument("--covariance_fd_rms", type=float, default=1.0e-3)
    parser.add_argument("--covariance_fd_xs_rms", type=float, default=1.0e-2)
    parser.add_argument("--measurement_fd_rms", type=float, default=1.0e-3)
    parser.add_argument("--anchor_refine_steps", type=int, default=0)
    parser.add_argument("--anchor_refine_lr", type=float, default=0.1)
    parser.add_argument("--anchor_refine_weight", type=float, default=1.0e-3)
    parser.add_argument(
        "--anchor_mode",
        choices=["backprojection", "harmonic"],
        default="backprojection",
    )
    parser.add_argument("--harmonic_iterations", type=int, default=512)
    parser.add_argument("--save_anchor", action="store_true")
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="resume when reconstructed, raw, and diagnostic outputs all exist",
    )
    parser.add_argument("--particles", type=int, default=1)
    parser.add_argument("--particle_select_s", type=float, default=0.5)
    parser.add_argument("--particle_seed_stride", type=int, default=1000003)
    parser.add_argument(
        "--particle_score_mode",
        choices=["global_rms", "observed_rms", "boundary_rms", "hybrid_rms"],
        default="observed_rms",
    )
    parser.add_argument("--particle_boundary_width", type=int, default=1)
    parser.add_argument("--posterior_outer_iterations", type=int, default=1)
    parser.add_argument("--iterated_gn_s_min", type=float, default=0.3)
    parser.add_argument("--iterated_gn_s_max", type=float, default=0.7)
    parser.add_argument("--iterated_gn_backtracking_steps", type=int, default=4)
    return parser.parse_args()


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    if image.size != (768, 768):
        raise ValueError(f"expected a frozen 768x768 image, got {image.size}: {path}")
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def save_image(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (
        ((tensor.detach().float().cpu()[0].permute(1, 2, 0) + 1.0) * 127.5)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .numpy()
    )
    Image.fromarray(array).save(path)


def quality_metrics(reference: torch.Tensor, estimate: torch.Tensor) -> dict[str, float | None]:
    ref01 = ((reference.detach().float().cpu() + 1.0) / 2.0).clamp(0, 1)
    est01 = ((estimate.detach().float().cpu() + 1.0) / 2.0).clamp(0, 1)
    mse = float((ref01 - est01).square().mean())
    psnr = float("inf") if mse == 0.0 else -10.0 * math.log10(mse)
    try:
        from skimage.metrics import structural_similarity

        ref_np = ref01[0].permute(1, 2, 0).numpy()
        est_np = est01[0].permute(1, 2, 0).numpy()
        ssim = float(
            structural_similarity(ref_np, est_np, channel_axis=2, data_range=1.0)
        )
    except Exception:
        ssim = None
    return {"psnr": psnr, "ssim": ssim}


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
    model_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"empty prompt file: {args.prompt_file}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = InpaintingDPFConfig(
        steps=args.steps,
        schedule_mode=args.schedule_mode,
        tau_anchor=args.tau_anchor,
        covariance_mode=args.covariance_mode,
        linear_solver=args.linear_solver,
        linear_iterations=args.linear_iterations,
        linear_tolerance=args.linear_tolerance,
        epsilon_post=args.epsilon_post,
        epsilon_eta=args.epsilon_eta,
        epsilon_beta=args.epsilon_beta,
        eta_min=args.eta_min,
        eta_max=args.eta_max,
        eta_schedule_mode=args.eta_schedule_mode,
        eta_switch_s=args.eta_switch_s,
        eta_low_max=args.eta_low_max,
        extrapolation_mode=args.extrapolation_mode,
        covariance_fd_rms=args.covariance_fd_rms,
        covariance_fd_xs_rms=args.covariance_fd_xs_rms,
        measurement_fd_rms=args.measurement_fd_rms,
        anchor_refine_steps=args.anchor_refine_steps,
        anchor_refine_lr=args.anchor_refine_lr,
        anchor_refine_weight=args.anchor_refine_weight,
        anchor_mode=args.anchor_mode,
        harmonic_iterations=args.harmonic_iterations,
        particles=args.particles,
        particle_select_s=args.particle_select_s,
        particle_seed_stride=args.particle_seed_stride,
        particle_score_mode=args.particle_score_mode,
        particle_boundary_width=args.particle_boundary_width,
        posterior_outer_iterations=args.posterior_outer_iterations,
        iterated_gn_s_min=args.iterated_gn_s_min,
        iterated_gn_s_max=args.iterated_gn_s_max,
        iterated_gn_backtracking_steps=args.iterated_gn_backtracking_steps,
    )
    run_config = vars(args) | {
        "task": "random_inpainting",
        "prompt": prompt,
        "guidance_scale": 1.0,
        "observation_noise": args.measurement_noise_std,
        "observation_covariance_diagonal": args.epsilon_post,
        "flow_schedule": args.schedule_mode,
    }
    (output_dir / "config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True), encoding="utf-8"
    )

    model = SD35CleanPredictor(
        args.model_path,
        prompt,
        device=device,
        model_dtype=model_dtype,
    )
    solver = InpaintingDPFSolver(model, config)
    records: list[dict[str, Any]] = []

    for image_index in range(args.start, args.end):
        operator, measurement, record = load_operator_and_measurement(
            "random_inpainting",
            dataset=args.dataset,
            index=image_index,
            degraded_root=args.degraded_root,
            device=device,
        )
        stem = record.source_stem
        diagnostic_path = output_dir / "diagnostics" / f"{stem}.json"
        complete_outputs = (
            diagnostic_path,
            output_dir / "raw_decoded" / f"{stem}.png",
        )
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
        reference_path = Path(args.data_root) / record.source_name
        reference = load_image(reference_path, device)
        measurement, measurement_noise_rms = add_fixed_measurement_noise(
            measurement,
            image_index=image_index,
            noise_std=args.measurement_noise_std,
        )
        sample_seed = args.base_seed + image_index
        result = solver.reconstruct(
            measurement,
            operator,
            sample_seed=sample_seed,
        )

        save_image(result.raw, output_dir / "reconstructed" / f"{stem}.png")
        save_image(result.raw, output_dir / "raw_decoded" / f"{stem}.png")
        if args.save_anchor:
            save_image(result.anchor, output_dir / "anchor_lift" / f"{stem}.png")
        per_image = {
            "image_index": image_index,
            "source_name": record.source_name,
            "sample_seed": sample_seed,
            "metrics": quality_metrics(reference, result.raw),
            "diagnostics": result.diagnostics,
            "trace": result.trace,
        }
        (output_dir / "diagnostics").mkdir(parents=True, exist_ok=True)
        diagnostic_path.write_text(
            json.dumps(json_safe(per_image), indent=2), encoding="utf-8"
        )
        records.append(per_image)
        print(
            json.dumps(
                {
                    "index": image_index,
                    "name": record.source_name,
                    "measurement_noise_rms": measurement_noise_rms,
                    **per_image["metrics"],
                    "measurement_rms": result.diagnostics["raw_measurement_rms"],
                }
            ),
            flush=True,
        )

    summary = {
        "count": len(records),
        "start": args.start,
        "end": args.end,
        "mean_psnr": float(np.mean([row["metrics"]["psnr"] for row in records])),
        "mean_ssim": (
            float(
                np.mean(
                    [
                        row["metrics"]["ssim"]
                        for row in records
                        if row["metrics"]["ssim"] is not None
                    ]
                )
            )
            if any(row["metrics"]["ssim"] is not None for row in records)
            else None
        ),
        "records": records,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
