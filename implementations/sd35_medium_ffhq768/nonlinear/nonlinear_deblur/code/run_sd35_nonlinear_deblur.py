#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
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
from sd35_dpf.model import SD35CleanPredictor  # noqa: E402
from sd35_dpf.paper_protocol import add_fixed_measurement_noise  # noqa: E402
from sd35_dpf.nonlinear_solver import (  # noqa: E402
    NonlinearDeblurDPFConfig,
    NonlinearDeblurDPFSolver,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper-protocol latent DPF for full-image BKSE deblurring"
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
    parser.add_argument("--end", type=int, default=1, help="exclusive")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--base_seed", type=int, default=20260706)
    parser.add_argument("--steps", type=int, default=10, help="number of outer flow levels")
    parser.add_argument("--schedule_mode", default="flowdps_finite")
    parser.add_argument("--tau_anchor", type=float, default=0.5)
    parser.add_argument(
        "--max_additive_sigma",
        type=float,
        default=0.0,
        help="optional non-paper ablation; <=0 keeps the complete finite schedule",
    )
    parser.add_argument(
        "--covariance_mode",
        choices=["iso", "tweedie_fd_xs"],
        default="iso",
    )
    parser.add_argument("--linear_solver", choices=["pcg", "gmres"], default="gmres")
    parser.add_argument("--linear_iterations", type=int, default=5)
    parser.add_argument("--linear_tolerance", type=float, default=0.0)
    parser.add_argument("--measurement_noise_std", type=float, default=0.005)
    parser.add_argument("--epsilon_post", type=float, default=2.5e-5)
    parser.add_argument("--epsilon_eta", type=float, default=1.0e-8)
    parser.add_argument("--epsilon_beta", type=float, default=1.0e-8)
    parser.add_argument("--eta_min", type=float, default=0.0)
    parser.add_argument("--eta_max", type=float, default=2.0)
    parser.add_argument(
        "--transport_gain_mode",
        choices=["adaptive_ls", "fixed"],
        default="adaptive_ls",
    )
    parser.add_argument("--fixed_eta", type=float, default=1.0)
    parser.add_argument(
        "--extrapolation_mode",
        choices=["none", "adaptive"],
        default="adaptive",
    )
    parser.add_argument(
        "--operator_linearization_mode",
        choices=["clamped", "unclamped"],
        default="clamped",
    )
    parser.add_argument(
        "--measurement_jvp_mode",
        choices=["exact_forward_ad", "central_fd"],
        default="central_fd",
    )
    parser.add_argument("--measurement_fd_rms", type=float, default=1.0e-2)
    parser.add_argument("--covariance_fd_xs_rms", type=float, default=1.0e-2)
    parser.add_argument(
        "--posterior_outer_iterations",
        type=int,
        choices=[1, 2],
        default=1,
    )
    parser.add_argument("--iterated_gn_s_min", type=float, default=0.0)
    parser.add_argument("--iterated_gn_s_max", type=float, default=0.7)
    parser.add_argument("--iterated_gn_backtracking_steps", type=int, default=4)
    parser.add_argument("--anchor_refine_steps", type=int, default=0)
    parser.add_argument("--anchor_refine_lr", type=float, default=0.1)
    parser.add_argument("--anchor_refine_weight", type=float, default=1.0e-3)
    parser.add_argument("--save_anchor", action="store_true")
    parser.add_argument("--save_raw_pt", action="store_true")
    parser.add_argument("--save_reconstructed_pt", action="store_true")
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="skip samples whose required formal outputs are already complete",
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
    array = (
        ((image.detach().float().cpu()[0].permute(1, 2, 0) + 1.0) * 127.5)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .numpy()
    )
    Image.fromarray(array).save(path)


def save_pt(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(image.detach().float().cpu(), path)


def quality_metrics(
    reference: torch.Tensor,
    estimate: torch.Tensor,
) -> dict[str, float | None]:
    reference01 = ((reference.detach().float().cpu() + 1.0) / 2.0).clamp(0, 1)
    estimate01 = ((estimate.detach().float().cpu() + 1.0) / 2.0).clamp(0, 1)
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_kernel_metadata(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or "kernel_latent" not in payload:
        raise TypeError(f"invalid frozen BKSE state: {path}")
    return {
        "state_path": str(path),
        "state_sha256": sha256(path),
        "shape": list(payload["kernel_latent"].shape),
        "scale": float(payload["scale"]),
        "source": str(payload["source"]),
        "seed": int(payload["seed"]),
        "image_index": int(payload["image_index"]),
        "protocol": str(payload["protocol"]),
    }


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
    allowed_solvers = (
        {"pcg", "gmres"}
        if args.covariance_mode == "iso"
        else {"gmres"}
    )
    if args.linear_solver not in allowed_solvers:
        raise ValueError(
            f"{args.covariance_mode} allows {sorted(allowed_solvers)}, "
            f"got {args.linear_solver}"
        )
    if args.schedule_mode != "flowdps_finite" or args.steps != 10:
        raise ValueError("the paper protocol uses 10 outer flow levels on flowdps_finite")
    if args.posterior_outer_iterations != 1:
        raise ValueError("Algorithm 1 uses one posterior correction per flow level")
    if args.max_additive_sigma > 0.0:
        raise ValueError("the paper protocol uses the uncapped finite schedule")

    device = torch.device(args.device)
    prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"empty prompt file: {args.prompt_file}")
    model_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_sigma = None
    config = NonlinearDeblurDPFConfig(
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
        transport_gain_mode=args.transport_gain_mode,
        fixed_eta=args.fixed_eta,
        eta_schedule_mode="constant",
        extrapolation_mode=args.extrapolation_mode,
        covariance_fd_xs_rms=args.covariance_fd_xs_rms,
        measurement_fd_rms=args.measurement_fd_rms,
        anchor_refine_steps=args.anchor_refine_steps,
        anchor_refine_lr=args.anchor_refine_lr,
        anchor_refine_weight=args.anchor_refine_weight,
        particles=1,
        posterior_outer_iterations=args.posterior_outer_iterations,
        iterated_gn_s_min=args.iterated_gn_s_min,
        iterated_gn_s_max=args.iterated_gn_s_max,
        iterated_gn_backtracking_steps=args.iterated_gn_backtracking_steps,
        operator_linearization_mode=args.operator_linearization_mode,
        measurement_jvp_mode=args.measurement_jvp_mode,
        max_additive_sigma=max_sigma,
    )
    benchmark_config = Path(args.degraded_root) / "nonlinear_deblur" / "config_768.json"
    run_config = vars(args) | {
        "task": "nonlinear_deblur",
        "operator_name": "bkse_full_768_fresh_gaussian_6x6_v1",
        "resolution": 768,
        "observation_noise": args.measurement_noise_std,
        "observation_covariance_diagonal": args.epsilon_post,
        "guidance_scale": 1.0,
        "extra_source_noise": "none",
        "bridge_noise": "enabled",
        "resolved_max_additive_sigma": max_sigma,
        "benchmark_config_sha256": sha256(benchmark_config),
        "kernel_state_protocol": "per-image frozen public state; never resampled",
        "formal_output": "direct_decode_D_Z_t0",
        "formal_metric_output": "reconstructed (direct decoded, clipped PNG)",
    }
    (output_dir / "config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    model = SD35CleanPredictor(
        args.model_path,
        prompt,
        device=device,
        model_dtype=model_dtype,
    )
    solver = NonlinearDeblurDPFSolver(model, config)
    records: list[dict[str, Any]] = []
    skipped = 0

    for image_index in range(args.start, args.end):
        operator, measurement, record = load_operator_and_measurement(
            "nonlinear_deblur",
            dataset=args.dataset,
            index=image_index,
            degraded_root=args.degraded_root,
            device=device,
        )
        stem = record.source_stem
        required_outputs = [
            output_dir / "raw_decoded" / f"{stem}.png",
            output_dir / "reconstructed" / f"{stem}.png",
            output_dir / "diagnostics" / f"{stem}.json",
        ]
        if args.save_raw_pt:
            required_outputs.append(output_dir / "raw_decoded_pt" / f"{stem}.pt")
        if args.save_reconstructed_pt:
            required_outputs.append(output_dir / "reconstructed_pt" / f"{stem}.pt")
        if args.skip_existing and all(path.is_file() for path in required_outputs):
            skipped += 1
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
        with torch.no_grad():
            saved_measurement_mismatch = float(
                (operator.forward(reference, skip_clamp=False) - measurement)
                .square()
                .mean()
                .sqrt()
                .cpu()
            )
        kernel_path = (
            Path(args.degraded_root)
            / "operator_state_source"
            / "nonlinear_deblur"
            / "operator_state"
            / "random_kernel"
            / f"{record.local_index:05d}.pt"
        )
        kernel_metadata = load_kernel_metadata(kernel_path)
        if kernel_metadata["image_index"] != record.local_index:
            raise RuntimeError("kernel state/image index mismatch")

        measurement, measurement_noise_rms = add_fixed_measurement_noise(
            measurement,
            image_index=image_index,
            noise_std=args.measurement_noise_std,
        )
        sample_seed = args.base_seed + image_index
        sample_started_at = time.perf_counter()
        result = solver.reconstruct(
            measurement,
            operator,
            sample_seed=sample_seed,
        )
        runtime_seconds = time.perf_counter() - sample_started_at
        save_png(result.raw_clipped, output_dir / "raw_decoded" / f"{stem}.png")
        if args.save_raw_pt:
            save_pt(result.raw_unclipped, output_dir / "raw_decoded_pt" / f"{stem}.pt")
        save_png(
            result.raw_clipped,
            output_dir / "reconstructed" / f"{stem}.png",
        )
        if args.save_reconstructed_pt:
            save_pt(
                result.raw_unclipped,
                output_dir / "reconstructed_pt" / f"{stem}.pt",
            )
        if args.save_anchor:
            save_png(result.pixel_anchor, output_dir / "anchor_lift" / f"{stem}.png")

        per_image = {
            "image_index": image_index,
            "source_name": record.source_name,
            "sample_seed": sample_seed,
            "runtime_seconds": runtime_seconds,
            "saved_measurement_mismatch_rms": saved_measurement_mismatch,
            "measurement_noise_rms": measurement_noise_rms,
            "kernel_state": kernel_metadata,
            "metrics": quality_metrics(reference, result.raw_clipped),
            "raw_metrics": quality_metrics(reference, result.raw_clipped),
            "diagnostics": result.diagnostics,
            "trace": result.trace,
        }
        (output_dir / "diagnostics").mkdir(parents=True, exist_ok=True)
        (output_dir / "diagnostics" / f"{stem}.json").write_text(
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
                    "saved_measurement_mismatch_rms": saved_measurement_mismatch,
                    "kernel_seed": kernel_metadata["seed"],
                    "metrics": per_image["metrics"],
                    "raw_unclipped_measurement_rms": result.diagnostics[
                        "raw_unclipped_measurement_rms"
                    ],
                    "raw_clipped_measurement_rms": result.diagnostics[
                        "raw_clipped_measurement_rms"
                    ],
                }
            ),
            flush=True,
        )

    summary_records = records
    if args.skip_existing:
        indexed_records: dict[int, dict[str, Any]] = {}
        for diagnostic_path in (output_dir / "diagnostics").glob("*.json"):
            saved_record = json.loads(diagnostic_path.read_text(encoding="utf-8"))
            saved_index = int(saved_record["image_index"])
            if args.start <= saved_index < args.end:
                indexed_records[saved_index] = saved_record
        summary_records = [indexed_records[index] for index in sorted(indexed_records)]

    def mean_or_none(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    summary = {
        "count": len(summary_records),
        "processed_this_run": len(records),
        "skipped_existing": skipped,
        "start": args.start,
        "end": args.end,
        "mean_psnr": mean_or_none(
            [row["metrics"]["psnr"] for row in summary_records]
        ),
        "mean_ssim": mean_or_none(
            [
                row["metrics"]["ssim"]
                for row in summary_records
                if row["metrics"]["ssim"] is not None
            ]
        ),
        "mean_runtime_seconds": mean_or_none(
            [row["runtime_seconds"] for row in summary_records]
        ),
        "records": summary_records,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
