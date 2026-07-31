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
from sd35_dpf.hdr_solver import (  # noqa: E402
    HDRClipConstraint,
    HDRDPFConfig,
    HDRDPFSolver,
)
from sd35_dpf.model import SD35CleanPredictor  # noqa: E402
from sd35_dpf.paper_protocol import add_fixed_measurement_noise  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper-protocol latent DPF for HDR reconstruction"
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
    parser.add_argument("--save_anchor", action="store_true")
    parser.add_argument("--save_measurement", action="store_true")
    parser.add_argument("--save_raw_pt", action="store_true")
    parser.add_argument("--resume", action="store_true")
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
    model_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = HDRDPFConfig(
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
    )
    run_config = vars(args) | {
        "task": "hdr_restoration",
        "operator_name": "hdr_clip_scale_0p5",
        "operator_formula": "clip(2*x,-1,1)",
        "resolution": 768,
        "observation_noise": args.measurement_noise_std,
        "observation_covariance_diagonal": args.epsilon_post,
        "guidance_scale": 1.0,
        "extra_source_noise": "none",
        "bridge_noise": "enabled",
        "formal_output": "direct_decode_D_Z_t0",
        "formal_metric_output": "reconstructed (direct decoded, clipped PNG)",
        "formal_save_raw_pt": bool(args.save_raw_pt),
        "formal_save_reconstructed_pt": True,
    }
    (output_dir / "config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    clean_paths = sorted(Path(args.data_root).glob("*.png"))
    if len(clean_paths) != 1000:
        raise RuntimeError(f"expected 1000 clean images, found {len(clean_paths)}")

    def required_outputs(image_index: int) -> list[Path]:
        stem = clean_paths[image_index].stem
        paths = [
            output_dir / "raw_decoded" / f"{stem}.png",
            output_dir / "reconstructed" / f"{stem}.png",
            output_dir / "reconstructed_pt" / f"{stem}.pt",
            output_dir / "diagnostics" / f"{stem}.json",
        ]
        if args.save_raw_pt:
            paths.append(output_dir / "raw_decoded_pt" / f"{stem}.pt")
        return paths

    pending = [
        index
        for index in range(args.start, args.end)
        if not (args.resume and all(path.is_file() for path in required_outputs(index)))
    ]
    model = None
    solver = None
    if pending:
        model = SD35CleanPredictor(
            args.model_path,
            prompt,
            device=device,
            model_dtype=model_dtype,
        )
        solver = HDRDPFSolver(model, config)
    records: list[dict[str, Any]] = []
    processed_this_run = 0
    skipped_existing = 0

    for image_index in range(args.start, args.end):
        expected_stem = clean_paths[image_index].stem
        diagnostic_path = output_dir / "diagnostics" / f"{expected_stem}.json"
        if args.resume and all(path.is_file() for path in required_outputs(image_index)):
            existing = json.loads(diagnostic_path.read_text(encoding="utf-8"))
            if Path(existing["source_name"]).stem != expected_stem:
                raise RuntimeError(
                    f"resume stem mismatch at index {image_index}: "
                    f"{existing['source_name']} != {expected_stem}"
                )
            records.append(existing)
            skipped_existing += 1
            print(
                json.dumps({"index": image_index, "status": "already complete"}),
                flush=True,
            )
            continue

        if solver is None:
            raise RuntimeError("HDR solver was not initialized for a pending image")
        public_operator, measurement, record = load_operator_and_measurement(
            "hdr_restoration",
            dataset=args.dataset,
            index=image_index,
            degraded_root=args.degraded_root,
            device=device,
        )
        reference = load_image(Path(args.data_root) / record.source_name, device)
        saved_measurement_mismatch = float(
            (public_operator.A(reference) - measurement).square().mean().sqrt().cpu()
        )
        if saved_measurement_mismatch > 1.0e-6:
            raise RuntimeError(
                f"public HDR measurement replay mismatch: {saved_measurement_mismatch}"
            )
        measurement, measurement_noise_rms = add_fixed_measurement_noise(
            measurement,
            image_index=image_index,
            noise_std=args.measurement_noise_std,
        )
        operator = HDRClipConstraint(public_operator, measurement)
        sample_seed = args.base_seed + image_index
        sample_started_at = time.perf_counter()
        result = solver.reconstruct(
            measurement,
            operator,
            sample_seed=sample_seed,
            image_shape=reference.shape,
        )
        runtime_seconds = time.perf_counter() - sample_started_at
        stem = record.source_stem
        if stem != expected_stem:
            raise RuntimeError(
                f"operator/image mismatch at index {image_index}: {stem} != {expected_stem}"
            )

        save_png(result.raw_clipped, output_dir / "raw_decoded" / f"{stem}.png")
        if args.save_raw_pt:
            save_pt(result.raw_unclipped, output_dir / "raw_decoded_pt" / f"{stem}.pt")
        save_png(result.raw_clipped, output_dir / "reconstructed" / f"{stem}.png")
        save_pt(result.raw_unclipped, output_dir / "reconstructed_pt" / f"{stem}.pt")
        if args.save_anchor:
            save_png(result.pixel_anchor, output_dir / "pixel_anchor" / f"{stem}.png")
            save_png(
                result.anchor_decoded,
                output_dir / "vae_anchor_decoded" / f"{stem}.png",
            )
        if args.save_measurement:
            save_png(measurement, output_dir / "measurement" / f"{stem}.png")

        per_image = {
            "image_index": image_index,
            "source_name": record.source_name,
            "sample_seed": sample_seed,
            "runtime_seconds": runtime_seconds,
            "saved_measurement_mismatch_rms": saved_measurement_mismatch,
            "measurement_noise_rms": measurement_noise_rms,
            "measurement_metrics": quality_metrics(reference, measurement),
            "pixel_anchor_metrics": quality_metrics(reference, result.pixel_anchor),
            "raw_metrics": quality_metrics(reference, result.raw_clipped),
            "formal_metrics": quality_metrics(reference, result.raw_clipped),
            "diagnostics": result.diagnostics,
            "trace": result.trace,
        }
        (output_dir / "diagnostics").mkdir(parents=True, exist_ok=True)
        (output_dir / "diagnostics" / f"{stem}.json").write_text(
            json.dumps(json_safe(per_image), indent=2),
            encoding="utf-8",
        )
        records.append(per_image)
        processed_this_run += 1
        print(
            json.dumps(
                {
                    "index": image_index,
                    "name": record.source_name,
                    "runtime_seconds": runtime_seconds,
                    "measurement": per_image["measurement_metrics"],
                    "raw": per_image["raw_metrics"],
                    "formal": per_image["formal_metrics"],
                    "raw_measurement_rms": result.diagnostics[
                        "raw_unclipped_measurement_rms"
                    ],
                    "nonzero_alpha_steps": result.diagnostics[
                        "nonzero_alpha_steps"
                    ],
                }
            ),
            flush=True,
        )

    summary = {
        "status": "complete",
        "count": len(records),
        "start": args.start,
        "end": args.end,
        "processed_this_run": processed_this_run,
        "skipped_existing": skipped_existing,
        "extrapolation_mode": args.extrapolation_mode,
        "mean_measurement_psnr": float(
            np.mean([row["measurement_metrics"]["psnr"] for row in records])
        ),
        "mean_raw_psnr": float(
            np.mean([row["raw_metrics"]["psnr"] for row in records])
        ),
        "mean_formal_psnr": float(
            np.mean([row["formal_metrics"]["psnr"] for row in records])
        ),
        "mean_measurement_ssim": float(
            np.mean([row["measurement_metrics"]["ssim"] for row in records])
        ),
        "mean_raw_ssim": float(
            np.mean([row["raw_metrics"]["ssim"] for row in records])
        ),
        "mean_formal_ssim": float(
            np.mean([row["formal_metrics"]["ssim"] for row in records])
        ),
        "mean_runtime_seconds": float(
            np.mean([row["runtime_seconds"] for row in records])
        ),
        "records": records,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
