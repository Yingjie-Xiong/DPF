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
from sd35_dpf.model import SD35CleanPredictor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score colorization particles with the frozen SD3.5 prior"
    )
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="LABEL=/absolute/path/to/PNG/directory",
    )
    parser.add_argument("--model_path", default="your path")
    parser.add_argument(
        "--prompt_file",
        default="your path",
    )
    parser.add_argument(
        "--negative_prompt_file",
        default="your path",
    )
    parser.add_argument("--data_root", default="your path")
    parser.add_argument("--degraded_root", default="your path")
    parser.add_argument("--dataset", default="FFHQ768")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start", type=int, default=5)
    parser.add_argument("--end", type=int, default=10)
    parser.add_argument("--schedule_index", type=int, default=8)
    parser.add_argument("--noise_draws", type=int, default=2)
    parser.add_argument("--scoring_guidance_scale", type=float, default=2.0)
    parser.add_argument("--base_seed", type=int, default=20260715)
    parser.add_argument("--noise_seed_stride", type=int, default=1000003)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def parse_candidates(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"candidate must be LABEL=PATH, got {value!r}")
        label, raw_path = value.split("=", 1)
        if not label or label in result:
            raise ValueError(f"invalid or duplicate candidate label: {label!r}")
        path = Path(raw_path)
        if not path.is_dir():
            raise FileNotFoundError(path)
        result[label] = path
    return result


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def rms(value: torch.Tensor) -> float:
    return float(value.detach().float().square().mean().sqrt().cpu())


def psnr(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    reference01 = ((reference.detach().float() + 1.0) / 2.0).clamp(0, 1)
    estimate01 = ((estimate.detach().float() + 1.0) / 2.0).clamp(0, 1)
    mse = float((reference01 - estimate01).square().mean().cpu())
    return float("inf") if mse == 0.0 else -10.0 * math.log10(mse)


def clean_prediction_branch(
    model: SD35CleanPredictor,
    zbar: torch.Tensor,
    s: torch.Tensor,
    timestep: torch.Tensor,
    *,
    negative: bool,
) -> torch.Tensor:
    s_value = float(s.detach().cpu())
    s_model = torch.tensor(s_value, device=model.device, dtype=model.model_dtype)
    x_s = (1.0 - s_model) * zbar.to(model.device, dtype=model.model_dtype)
    timestep_batch = torch.full(
        (x_s.shape[0],),
        float(timestep.detach().cpu()),
        device=model.device,
        dtype=torch.float32,
    )
    if negative:
        prompt_embeds = model.negative_prompt_embeds
        pooled_prompt_embeds = model.negative_pooled_prompt_embeds
        if prompt_embeds is None or pooled_prompt_embeds is None:
            raise RuntimeError("negative branch requested without negative embeddings")
    else:
        prompt_embeds = model.prompt_embeds
        pooled_prompt_embeds = model.pooled_prompt_embeds
    velocity = model.transformer(
        hidden_states=x_s,
        timestep=timestep_batch,
        encoder_hidden_states=prompt_embeds.expand(x_s.shape[0], -1, -1),
        pooled_projections=pooled_prompt_embeds.expand(x_s.shape[0], -1),
        joint_attention_kwargs=None,
        return_dict=False,
    )[0]
    return (x_s - s_model * velocity).float()


def main() -> None:
    args = parse_args()
    candidates = parse_candidates(args.candidate)
    if not 0 <= args.start < args.end <= 1000:
        raise ValueError("require 0 <= start < end <= 1000")
    if args.noise_draws <= 0:
        raise ValueError("noise_draws must be positive")

    device = torch.device(args.device)
    prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    negative_prompt = Path(args.negative_prompt_file).read_text(
        encoding="utf-8"
    ).strip()
    model = SD35CleanPredictor(
        args.model_path,
        prompt,
        negative_prompt=negative_prompt,
        guidance_scale=args.scoring_guidance_scale,
        device=device,
        model_dtype=torch.bfloat16,
    )
    flow_s, timesteps = model.flow_schedule(10, mode="flowdps_finite")
    if not 0 <= args.schedule_index < flow_s.numel() - 1:
        raise ValueError("schedule_index must select a positive flow level")
    s = flow_s[args.schedule_index]
    timestep = timesteps[args.schedule_index]
    sigma = s / (1.0 - s)

    records: dict[str, list[dict[str, Any]]] = {
        label: [] for label in candidates
    }
    for image_index in range(args.start, args.end):
        operator, measurement, degradation = load_operator_and_measurement(
            "colorization",
            dataset=args.dataset,
            index=image_index,
            degraded_root=args.degraded_root,
            device=device,
        )
        reference = load_image(Path(args.data_root) / degradation.source_name, device)
        encoded: dict[str, torch.Tensor] = {}
        images: dict[str, torch.Tensor] = {}
        for label, directory in candidates.items():
            image = load_image(directory / degradation.source_name, device)
            images[label] = image
            encoded[label] = model.encode_image(image)

        shared_noise: list[torch.Tensor] = []
        latent_shape = next(iter(encoded.values())).shape
        for draw in range(args.noise_draws):
            generator = torch.Generator(device=device)
            generator.manual_seed(
                args.base_seed
                + image_index
                + draw * args.noise_seed_stride
            )
            shared_noise.append(
                torch.randn(
                    latent_shape,
                    generator=generator,
                    device=device,
                    dtype=torch.float32,
                )
            )

        for label in candidates:
            image = images[label]
            latent = encoded[label]
            with torch.no_grad():
                cycle = model.decode_latent(latent).float()
            latent_stability: list[float] = []
            image_stability: list[float] = []
            clean_measurement: list[float] = []
            clean_cycle: list[float] = []
            conditional_latent_stability: list[float] = []
            negative_latent_stability: list[float] = []
            conditional_image_stability: list[float] = []
            negative_image_stability: list[float] = []
            for noise in shared_noise:
                zbar = latent + sigma * noise
                with torch.no_grad():
                    conditional_clean_latent = clean_prediction_branch(
                        model, zbar, s, timestep, negative=False
                    )
                    negative_clean_latent = clean_prediction_branch(
                        model, zbar, s, timestep, negative=True
                    )
                    clean_latent = conditional_clean_latent
                    clean_image = model.decode_latent(clean_latent).float()
                    negative_clean_image = model.decode_latent(
                        negative_clean_latent
                    ).float()
                    clean_reencoded = model.encode_image(clean_image)
                latent_stability.append(
                    rms(clean_latent - latent) / max(rms(latent), 1.0e-12)
                )
                image_stability.append(
                    rms(clean_image - image) / max(rms(image), 1.0e-12)
                )
                clean_measurement.append(rms(operator.A(clean_image) - measurement))
                clean_cycle.append(
                    rms(clean_reencoded - clean_latent)
                    / max(rms(clean_latent), 1.0e-12)
                )
                conditional_latent_stability.append(
                    rms(conditional_clean_latent - latent)
                    / max(rms(latent), 1.0e-12)
                )
                negative_latent_stability.append(
                    rms(negative_clean_latent - latent)
                    / max(rms(latent), 1.0e-12)
                )
                conditional_image_stability.append(
                    rms(clean_image - image) / max(rms(image), 1.0e-12)
                )
                negative_image_stability.append(
                    rms(negative_clean_image - image) / max(rms(image), 1.0e-12)
                )

            records[label].append(
                {
                    "image_index": image_index,
                    "name": degradation.source_name,
                    "psnr_diagnostic_only": psnr(reference, image),
                    "vae_cycle_rms": rms(cycle - image),
                    "vae_cycle_measurement_rms": rms(operator.A(cycle) - measurement),
                    "prior_latent_stability": float(np.mean(latent_stability)),
                    "prior_image_stability": float(np.mean(image_stability)),
                    "prior_clean_measurement_rms": float(np.mean(clean_measurement)),
                    "prior_clean_cycle_relative_rms": float(np.mean(clean_cycle)),
                    "prompt_latent_margin": float(
                        np.mean(conditional_latent_stability)
                        - np.mean(negative_latent_stability)
                    ),
                    "prompt_image_margin": float(
                        np.mean(conditional_image_stability)
                        - np.mean(negative_image_stability)
                    ),
                }
            )
        print(
            json.dumps(
                {
                    "image_index": image_index,
                    "name": degradation.source_name,
                    "scores": {
                        label: records[label][-1] for label in candidates
                    },
                }
            ),
            flush=True,
        )

    score_names = [
        "vae_cycle_rms",
        "vae_cycle_measurement_rms",
        "prior_latent_stability",
        "prior_image_stability",
        "prior_clean_measurement_rms",
        "prior_clean_cycle_relative_rms",
        "prompt_latent_margin",
        "prompt_image_margin",
    ]
    selections: dict[str, dict[str, Any]] = {}
    labels = list(candidates)
    for score_name in score_names:
        selected_labels: list[str] = []
        selected_psnr: list[float] = []
        for offset in range(args.end - args.start):
            winner = min(
                labels,
                key=lambda label: records[label][offset][score_name],
            )
            selected_labels.append(winner)
            selected_psnr.append(
                float(records[winner][offset]["psnr_diagnostic_only"])
            )
        selections[score_name] = {
            "selected_labels": selected_labels,
            "mean_psnr_diagnostic_only": float(np.mean(selected_psnr)),
        }

    output = {
        "config": {
            **vars(args),
            "candidate": args.candidate,
            "flow_s": float(s.detach().cpu()),
            "additive_sigma": float(sigma.detach().cpu()),
            "model_timestep": float(timestep.detach().cpu()),
            "shared_noise_across_candidates": True,
            "ground_truth_used_for_scoring": False,
        },
        "records": records,
        "selections": selections,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(selections, indent=2))


if __name__ == "__main__":
    main()
