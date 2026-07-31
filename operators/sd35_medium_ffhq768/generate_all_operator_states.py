#!/usr/bin/env python3
"""Generate all ten SD3.5 operator states and noiseless FFHQ-768 measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parent
DDPM_OPERATOR_ROOT = ROOT.parent / "ddpm_imagenet256"
BKSE_ROOT = ROOT / "third_party" / "bkse"
for local_root in (ROOT, DDPM_OPERATOR_ROOT, BKSE_ROOT):
    if str(local_root) not in sys.path:
        sys.path.insert(0, str(local_root))

import generate_degraded_sd35_768 as base
from _vendor.guided_diffusion.jpeg_torch import jpeg_decode, jpeg_encode
from _vendor.resizer import Resizer
from motionblur.motionblur import Kernel
from util.img_utils import get_gaussian_kernel


TASKS = (
    "box_inpainting",
    "random_inpainting",
    "super_resolution",
    "compressed_sensing",
    "gaussian_deblur",
    "motion_deblur",
    "nonlinear_deblur",
    "jpeg_restoration",
    "hdr_restoration",
    "colorization",
)
EXPECTED_SHAPES = {
    "box_inpainting": (1, 3, 768, 768),
    "random_inpainting": (1, 3, 768, 768),
    "super_resolution": (1, 3, 64, 64),
    "compressed_sensing": (1, 3, 147456),
    "gaussian_deblur": (1, 3, 768, 768),
    "motion_deblur": (1, 3, 768, 768),
    "nonlinear_deblur": (1, 3, 768, 768),
    "jpeg_restoration": (1, 3, 768, 768),
    "hdr_restoration": (1, 3, 768, 768),
    "colorization": (1, 1, 768, 768),
}
MASK_SEED_BASE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffhq768-root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT.parents[1] / "datasets" / "ffhq768" / "ffhq768_manifest.json",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bkse-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--nonlinear-kernel-base-seed", type=int, default=20260711)
    parser.add_argument("--nonlinear-kernel-scale", type=float, default=1.2)
    parser.add_argument("--fourier-mask-seed", type=int, default=20260711)
    parser.add_argument("--save-visuals", action="store_true")
    parser.add_argument("--write-sha256", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_tensor(path: Path, value: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(value.detach().cpu(), path)


def save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def resolve_manifest_images(
    root: Path,
    manifest_path: Path,
    *,
    image_count: int,
) -> list[Path]:
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("items", [])
    if len(items) < image_count:
        raise RuntimeError(
            f"FFHQ manifest contains {len(items)} items, expected at least {image_count}"
        )
    by_name: dict[str, Path] = {}
    for path in base.list_images(root):
        if path.name in by_name:
            raise RuntimeError(f"duplicate FFHQ filename under {root}: {path.name}")
        by_name[path.name] = path

    image_paths: list[Path] = []
    for item in items[:image_count]:
        filename = item["filename"]
        path = by_name.get(filename)
        if path is None:
            raise FileNotFoundError(root / filename)
        expected_sha = item.get("prepared_sha256")
        if expected_sha and sha256_file(path) != expected_sha:
            raise RuntimeError(f"prepared FFHQ SHA-256 mismatch: {path}")
        image_paths.append(path)
    return image_paths


def make_masks(index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Replay the original 256x256 random-then-box mask RNG sequence."""
    np.random.seed(MASK_SEED_BASE + index)
    total = 256**2
    probability = np.random.uniform(0.3, 0.7)
    samples = np.random.choice(total, int(total * probability), replace=False)
    random_mask = torch.ones(1, 3, 256, 256, dtype=torch.float32)
    flat = random_mask[:, 0].reshape(1, total)
    flat[:, samples] = 0
    random_mask = flat.reshape(1, 1, 256, 256).repeat(1, 3, 1, 1)

    height = int(np.random.randint(32, 128))
    width = int(np.random.randint(32, 128))
    top = int(np.random.randint(16, 256 - 16 - height))
    left = int(np.random.randint(16, 256 - 16 - width))
    box_mask = torch.ones(1, 3, 256, 256, dtype=torch.float32)
    box_mask[..., top : top + height, left : left + width] = 0
    return random_mask, box_mask


def make_sr_operator():
    resizer = Resizer((1, 3, 768, 768), 1 / 12).eval()

    def forward(x: torch.Tensor) -> torch.Tensor:
        return resizer(x)

    return forward


def make_jpeg_operator():
    def forward(x: torch.Tensor) -> torch.Tensor:
        return jpeg_decode(jpeg_encode(x, 10), 10).clamp(-1, 1)

    return forward


def load_bkse(checkpoint: Path, device: torch.device):
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    for package in ("models", "utils", "data", "options"):
        module = sys.modules.get(package)
        module_path = str(getattr(module, "__file__", "") or "")
        if module is not None and str(BKSE_ROOT) not in module_path:
            for name in list(sys.modules):
                if name == package or name.startswith(package + "."):
                    del sys.modules[name]
    from models.kernel_encoding.kernel_wizard import KernelWizard

    option_path = BKSE_ROOT / "options" / "generate_blur" / "default.yml"
    with option_path.open("r", encoding="utf-8") as handle:
        option = yaml.safe_load(handle)["KernelWizard"]
    option["pretrained"] = str(checkpoint)
    model = KernelWizard(option)
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def bootstrap_state(
    state_root: Path,
    *,
    image_count: int,
    fourier_seed: int,
    overwrite: bool,
) -> None:
    sentinel = state_root / "jpeg_restoration" / "operator_state" / "config.json"
    if sentinel.exists() and not overwrite:
        return
    state_root.mkdir(parents=True, exist_ok=True)

    for index in range(image_count):
        random_mask, box_mask = make_masks(index)
        save_tensor(
            state_root / "random_inpainting" / "operator_state" / "mask" / f"{index:05d}.pt",
            random_mask,
        )
        save_tensor(
            state_root / "box_inpainting" / "operator_state" / "mask" / f"{index:05d}.pt",
            box_mask,
        )
    for task in ("box_inpainting", "random_inpainting"):
        save_json(
            state_root / task / "operator_state" / "config.json",
            {
                "operator": "256x256 fixed mask resized to 768x768 with nearest neighbor",
                "seed_base": MASK_SEED_BASE,
                "generation_order": "random mask, then box mask",
            },
        )

    np.random.seed(MASK_SEED_BASE)
    motion = torch.from_numpy(Kernel(size=(61, 61), intensity=0.5).kernelMatrix).float()
    motion_path = state_root / "motion_deblur" / "operator_state" / "kernel.pt"
    save_tensor(motion_path, motion)
    save_json(
        motion_path.parent / "config.json",
        {"operator": "motion_blur", "kernel_size": 61, "intensity": 0.5, "padding": "reflect", "seed": MASK_SEED_BASE},
    )

    gaussian = torch.from_numpy(get_gaussian_kernel(kernel_size=61, std=3.0)).float()
    gaussian_path = state_root / "gaussian_deblur" / "operator_state" / "kernel.pt"
    save_tensor(gaussian_path, gaussian)
    save_json(
        gaussian_path.parent / "config.json",
        {"operator": "gaussian_blur", "kernel_size": 61, "std": 3.0, "padding": "reflect"},
    )

    color = torch.tensor([0.3333, 0.3334, 0.3333], dtype=torch.float32).reshape(1, 3, 1, 1)
    color_path = state_root / "colorization" / "operator_state" / "weight.pt"
    save_tensor(color_path, color)
    save_json(color_path.parent / "config.json", {"operator": "rgb_to_gray", "weights": [0.3333, 0.3334, 0.3333]})

    base.make_fourier_mask_state(
        state_root / "compressed_sensing" / "operator_state" / "fourier_mask.pt",
        seed=fourier_seed,
        overwrite=overwrite,
    )
    save_json(
        state_root / "super_resolution" / "operator_state" / "config.json",
        {"operator": "Resizer((1,3,768,768), 1/12)", "output_size": 64},
    )
    save_json(
        state_root / "nonlinear_deblur" / "operator_state" / "config.json",
        {"operator": "full-image BKSE", "kernel_latent_shape": [1, 512, 6, 6]},
    )
    save_json(
        state_root / "jpeg_restoration" / "operator_state" / "config.json",
        {"operator": "JPEG round trip", "quality_factor": 10},
    )
    save_json(
        state_root / "hdr_restoration" / "operator_state" / "config.json",
        {"operator": "HDR saturation", "formula": "clip(x / 0.5, -1, 1)"},
    )

    write_state_manifest(
        state_root,
        image_count=image_count,
        fourier_seed=fourier_seed,
    )


def write_state_manifest(
    state_root: Path,
    *,
    image_count: int,
    fourier_seed: int,
) -> None:
    manifest_path = state_root / "STATE_MANIFEST.json"
    state_files = sorted(
        path
        for path in state_root.rglob("*")
        if path.is_file() and path != manifest_path
    )
    manifest = {
        "protocol": "DPF SD3.5-Medium FFHQ-768 ten-task fixed noiseless operators",
        "image_count": image_count,
        "mask_seed_base": MASK_SEED_BASE,
        "fourier_mask_seed": fourier_seed,
        "files": {
            path.relative_to(state_root).as_posix(): sha256_file(path)
            for path in state_files
        },
    }
    save_json(manifest_path, manifest)


def verify_output(output_root: Path, state_root: Path, image_count: int) -> None:
    for task in TASKS:
        measurements = sorted((output_root / task / "FFHQ768" / "degraded_pt").glob("*.pt"))
        if len(measurements) != image_count:
            raise RuntimeError(f"{task}: expected {image_count} measurements, found {len(measurements)}")
        rows = [
            line
            for line in (output_root / task / "FFHQ768" / "manifest.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        if len(rows) != image_count:
            raise RuntimeError(f"{task}: expected {image_count} manifest rows, found {len(rows)}")
        for path in (measurements[0], measurements[-1]):
            value = torch.load(path, map_location="cpu")
            if tuple(value.shape) != EXPECTED_SHAPES[task]:
                raise RuntimeError(f"{task}: bad shape {tuple(value.shape)} in {path}")
            finite = torch.isfinite(value.real) & torch.isfinite(value.imag) if value.is_complex() else torch.isfinite(value)
            if not bool(finite.all()):
                raise RuntimeError(f"{task}: NaN/Inf in {path}")
    for task in ("box_inpainting", "random_inpainting"):
        count = len(list((state_root / task / "operator_state" / "mask").glob("*.pt")))
        if count != image_count:
            raise RuntimeError(f"{task}: expected {image_count} masks, found {count}")
    nonlinear_count = len(
        list((state_root / "nonlinear_deblur" / "operator_state" / "random_kernel").glob("*.pt"))
    )
    if nonlinear_count != image_count:
        raise RuntimeError(
            f"nonlinear_deblur: expected {image_count} kernel latents, found {nonlinear_count}"
        )


def main() -> None:
    args = parse_args()
    if not args.ffhq768_root.is_dir():
        raise FileNotFoundError(args.ffhq768_root)
    if not args.bkse_checkpoint.is_file():
        raise FileNotFoundError(args.bkse_checkpoint)
    image_paths = resolve_manifest_images(
        args.ffhq768_root,
        args.manifest,
        image_count=args.max_images,
    )
    if args.output_root.exists() and any(args.output_root.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"output root is not empty: {args.output_root}; pass --overwrite to regenerate"
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    state_root = args.output_root / "operator_state_source"

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    bootstrap_state(
        state_root,
        image_count=len(image_paths),
        fourier_seed=args.fourier_mask_seed,
        overwrite=args.overwrite,
    )

    # Reuse the formal measurement implementation with packaged dependencies.
    base.BKSE_ROOT = BKSE_ROOT
    base.make_sr_operator = make_sr_operator
    base.make_jpeg_operator = make_jpeg_operator
    cached_bkse = None

    def patched_load_bkse_model(requested_device: torch.device):
        nonlocal cached_bkse
        if cached_bkse is None:
            cached_bkse = load_bkse(args.bkse_checkpoint, requested_device)
        return cached_bkse

    base.load_bkse_model = patched_load_bkse_model
    if not args.save_visuals:
        base.save_visual = lambda path, tensor: None
        base.save_phase_visual = lambda path, tensor: None

    for task in TASKS:
        base.write_json(
            args.output_root / task / "config_768.json",
            base.task_config(
                task,
                nonlinear_kernel_base_seed=args.nonlinear_kernel_base_seed,
                nonlinear_kernel_scale=args.nonlinear_kernel_scale,
                fourier_mask_seed=args.fourier_mask_seed,
            ),
        )
        base.generate_dataset(
            task=task,
            dataset="FFHQ768",
            image_paths=image_paths,
            state_root=state_root,
            out_root=args.output_root,
            device=device,
            max_images=None,
            skip_existing=False,
            nonlinear_kernel_base_seed=args.nonlinear_kernel_base_seed,
            nonlinear_kernel_scale=args.nonlinear_kernel_scale,
            regenerate_nonlinear_kernels=args.overwrite,
            fourier_mask_seed=args.fourier_mask_seed,
            regenerate_fourier_mask=args.overwrite,
        )

    # The nonlinear task creates its per-image BKSE latents during measurement
    # generation, so seal the state manifest only after all tasks finish.
    write_state_manifest(
        state_root,
        image_count=len(image_paths),
        fourier_seed=args.fourier_mask_seed,
    )

    metadata = {
        "name": "dpf_sd35_ffhq768_fixed_noiseless_operators",
        "tasks": list(TASKS),
        "image_count": len(image_paths),
        "source_manifest": str(args.manifest),
        "source_manifest_sha256": sha256_file(args.manifest),
        "state_root": str(state_root),
        "bkse_checkpoint_sha256": sha256_file(args.bkse_checkpoint),
        "nonlinear_kernel_base_seed": args.nonlinear_kernel_base_seed,
        "nonlinear_kernel_scale": args.nonlinear_kernel_scale,
        "fourier_mask_seed": args.fourier_mask_seed,
    }
    save_json(args.output_root / "generation_metadata.json", metadata)
    if args.write_sha256:
        files = sorted(path for path in args.output_root.rglob("*.pt"))
        lines = [
            f"{sha256_file(path)}  {path.relative_to(args.output_root).as_posix()}"
            for path in files
        ]
        (args.output_root / "SHA256SUMS.txt").write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )
    verify_output(args.output_root, state_root, len(image_paths))
    print(f"PASS: generated and verified {len(image_paths)} images x {len(TASKS)} tasks")


if __name__ == "__main__":
    main()
