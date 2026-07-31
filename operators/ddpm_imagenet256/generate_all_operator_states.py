#!/usr/bin/env python3
"""Generate all ten DDPM operator states and clean measurements.

The generated ``degraded`` tensors contain the noiseless forward value A(x).
The paper runner adds the fixed sigma=0.005 observation noise separately, so
measurement noise is never baked into this immutable operator-state tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parent
BKSE_ROOT = ROOT / "bkse"
for local_root in (ROOT, BKSE_ROOT):
    if str(local_root) not in sys.path:
        sys.path.insert(0, str(local_root))

from guided_diffusion.jpeg_torch import jpeg_decode, jpeg_encode
from motionblur.motionblur import Kernel
from util.img_utils import get_gaussian_kernel, mask_generator
from util.resizer import Resizer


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
SEED = 42
IMAGE_SIZE = 256
CS_DIVISOR = 4
EXPECTED_SHAPES = {
    "box_inpainting": (1, 3, 256, 256),
    "random_inpainting": (1, 3, 256, 256),
    "super_resolution": (1, 3, 64, 64),
    "compressed_sensing": (1, 49152),
    "gaussian_deblur": (1, 3, 256, 256),
    "motion_deblur": (1, 3, 256, 256),
    "nonlinear_deblur": (1, 3, 256, 256),
    "jpeg_restoration": (1, 3, 256, 256),
    "hdr_restoration": (1, 3, 256, 256),
    "colorization": (1, 1, 256, 256),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenet-root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT.parents[1] / "datasets" / "imagenet256" / "imagenet1000_manifest.json",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bkse-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1000)
    parser.add_argument("--verify-source-sha256", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_stats(value: torch.Tensor) -> dict:
    cpu = value.detach().cpu().contiguous()
    raw = cpu.numpy().tobytes()
    if cpu.is_complex():
        magnitude = cpu.abs()
        return {
            "shape": list(cpu.shape),
            "dtype": str(cpu.dtype),
            "abs_min": float(magnitude.min()),
            "abs_max": float(magnitude.max()),
            "abs_mean": float(magnitude.mean()),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "min": float(cpu.min()),
        "max": float(cpu.max()),
        "mean": float(cpu.mean()),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def save_tensor(path: Path, value: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(value.detach().cpu(), path)


def save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def hardlink_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def resolve_source(record: dict, imagenet_root: Path) -> Path:
    relative = record.get("relative_path")
    if not relative:
        raise KeyError("manifest record lacks relative_path")
    return imagenet_root / relative


def load_clean(path: Path, transform: transforms.Compose, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        return transform(image.convert("RGB")).unsqueeze(0).to(device)


def make_masks(reference: torch.Tensor, index: int) -> tuple[torch.Tensor, torch.Tensor]:
    set_seed(SEED + index)
    random_generator = mask_generator(
        mask_type="random",
        mask_prob_range=(0.3, 0.7),
        image_size=IMAGE_SIZE,
    )
    box_generator = mask_generator(
        mask_type="box",
        mask_len_range=(32, 128),
        image_size=IMAGE_SIZE,
    )
    random_mask = random_generator(reference)[:, 0, :, :].unsqueeze(0)
    box_mask = box_generator(reference)[:, 0, :, :].unsqueeze(0)
    return random_mask, box_mask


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


def make_cs_permutation(device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        raise RuntimeError(
            "Formal DDPM compressed sensing requires CUDA randperm with seed 42; "
            "use --device cuda:<index>."
        )
    cuda_index = device.index
    if cuda_index is None:
        cuda_index = torch.cuda.current_device()
    with torch.random.fork_rng(devices=[cuda_index]):
        torch.manual_seed(SEED)
        return torch.randperm(IMAGE_SIZE**2, device=device)


def fwht_measurement(x: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    batch, channels = x.shape[:2]
    value = x.reshape(batch, channels, IMAGE_SIZE**2)
    width = 1
    while width < IMAGE_SIZE**2:
        value = value.reshape(batch, channels, -1, width * 2)
        previous = value.clone()
        value[..., :width] = previous[..., :width] + previous[..., width:]
        value[..., width:] = previous[..., :width] - previous[..., width:]
        width *= 2
    value = value.reshape(batch, channels, IMAGE_SIZE**2) / IMAGE_SIZE
    value = value[:, :, permutation].permute(0, 2, 1).reshape(batch, -1)
    return value[:, : channels * IMAGE_SIZE**2 // CS_DIVISOR]


def blur_forward(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    kernel = kernel.reshape(1, 1, *kernel.shape[-2:]).to(x.device, dtype=x.dtype)
    padding = kernel.shape[-1] // 2
    weights = kernel.repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(
        F.pad(x, (padding, padding, padding, padding), mode="reflect"),
        weights,
        groups=x.shape[1],
    )


def prepare_global_state(output_root: Path, device: torch.device) -> dict:
    state_manifest: dict[str, object] = {
        "protocol": "DPF DDPM ImageNet-256 ten-task fixed clean operators",
        "seed": SEED,
        "observation_noise": "not stored; runner adds fixed sigma=0.005",
        "tasks": {},
    }

    sr = Resizer((1, 3, IMAGE_SIZE, IMAGE_SIZE), 1 / 4).to(device).eval()
    sr_state = output_root / "super_resolution" / "operator_state" / "resizer_state.pt"
    sr_state.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sr.state_dict(), sr_state)
    save_json(
        sr_state.parent / "config.json",
        {"input_shape": [1, 3, 256, 256], "scale_factor": 4, "kernel": "cubic", "antialiasing": True},
    )

    set_seed(SEED)
    motion = torch.from_numpy(Kernel(size=(61, 61), intensity=0.5).kernelMatrix).float()
    motion_path = output_root / "motion_deblur" / "operator_state" / "kernel.pt"
    save_tensor(motion_path, motion)
    save_json(
        motion_path.parent / "config.json",
        {"operator": "motion_blur", "kernel_size": 61, "intensity": 0.5, "padding": "reflect", "groups": 3, "seed": SEED},
    )

    gaussian = torch.from_numpy(get_gaussian_kernel(kernel_size=61, std=3.0)).float()
    gaussian_path = output_root / "gaussian_deblur" / "operator_state" / "kernel.pt"
    save_tensor(gaussian_path, gaussian)
    save_json(
        gaussian_path.parent / "config.json",
        {"operator": "gaussian_blur", "kernel_size": 61, "std": 3.0, "padding": "reflect", "groups": 3},
    )

    permutation = make_cs_permutation(device)
    permutation_path = output_root / "compressed_sensing" / "operator_state" / "perm.pt"
    save_tensor(permutation_path, permutation)
    save_json(
        permutation_path.parent / "config.json",
        {
            "operator": "normalized_walsh_hadamard",
            "image_size": 256,
            "sample_ratio": 0.25,
            "seed": SEED,
            "permutation_backend": "CUDA torch.randperm",
        },
    )

    color_weight = torch.tensor([0.3333, 0.3334, 0.3333], dtype=torch.float32).reshape(1, 3, 1, 1)
    color_path = output_root / "colorization" / "operator_state" / "weight.pt"
    save_tensor(color_path, color_weight)
    save_json(color_path.parent / "config.json", {"operator": "rgb_to_gray", "weights": [0.3333, 0.3334, 0.3333]})

    for task in ("box_inpainting", "random_inpainting"):
        save_json(
            output_root / task / "operator_state" / "config.json",
            {"operator": "inpainting", "formula": "x * mask", "seed_base": SEED},
        )
    save_json(
        output_root / "nonlinear_deblur" / "operator_state" / "config.json",
        {
            "operator": "BKSE full-image blur",
            "kernel_latent_shape": [1, 512, 2, 2],
            "kernel_latent_scale": 1.2,
            "seed_base": SEED,
        },
    )
    save_json(
        output_root / "jpeg_restoration" / "operator_state" / "config.json",
        {"operator": "JPEG round trip", "quality_factor": 10},
    )
    save_json(
        output_root / "hdr_restoration" / "operator_state" / "config.json",
        {"operator": "HDR saturation", "formula": "clip(x / 0.5, -1, 1)"},
    )

    for task, path in {
        "super_resolution": sr_state,
        "motion_deblur": motion_path,
        "gaussian_deblur": gaussian_path,
        "compressed_sensing": permutation_path,
        "colorization": color_path,
    }.items():
        state_manifest["tasks"][task] = {
            "state": str(path.relative_to(output_root).as_posix()),
            "file_sha256": sha256_file(path),
        }
    return {
        "sr": sr,
        "motion": motion,
        "gaussian": gaussian,
        "permutation": permutation,
        "color_weight": color_weight.to(device),
        "manifest": state_manifest,
    }


def save_measurement(
    output_root: Path,
    task: str,
    image_id: str,
    measurement: torch.Tensor,
) -> dict:
    clean_path = output_root / task / "clean_degraded" / f"{image_id}.pt"
    degraded_path = output_root / task / "degraded" / f"{image_id}.pt"
    save_tensor(clean_path, measurement)
    hardlink_or_copy(clean_path, degraded_path)
    return {
        "clean_degraded": tensor_stats(measurement),
        "degraded": tensor_stats(measurement),
        "deterministic_clean_forward": True,
    }


def verify_output(output_root: Path, image_ids: list[str]) -> None:
    expected = len(image_ids)
    for task in TASKS:
        paths = sorted((output_root / task / "degraded").glob("*.pt"))
        if len(paths) != expected:
            raise RuntimeError(f"{task}: expected {expected} measurements, found {len(paths)}")
        for path in (paths[0], paths[-1]):
            value = torch.load(path, map_location="cpu")
            if tuple(value.shape) != EXPECTED_SHAPES[task]:
                raise RuntimeError(f"{task}: bad shape {tuple(value.shape)} in {path}")
            finite = torch.isfinite(value.real) & torch.isfinite(value.imag) if value.is_complex() else torch.isfinite(value)
            if not bool(finite.all()):
                raise RuntimeError(f"{task}: NaN/Inf in {path}")
    for task in ("box_inpainting", "random_inpainting"):
        count = len(list((output_root / task / "operator_state" / "mask").glob("*.pt")))
        if count != expected:
            raise RuntimeError(f"{task}: expected {expected} masks, found {count}")
    kernel_count = len(
        list((output_root / "nonlinear_deblur" / "operator_state" / "random_kernel").glob("*.pt"))
    )
    if kernel_count != expected:
        raise RuntimeError(f"nonlinear_deblur: expected {expected} latents, found {kernel_count}")


def main() -> None:
    args = parse_args()
    if not 0 <= args.start < args.end <= 1000:
        raise ValueError("require 0 <= start < end <= 1000")
    if args.output_root.exists() and any(args.output_root.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"output root is not empty: {args.output_root}; pass --overwrite to regenerate"
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)
    if not args.bkse_checkpoint.is_file():
        raise FileNotFoundError(args.bkse_checkpoint)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = payload["records"][args.start : args.end]
    if len(records) != args.end - args.start:
        raise RuntimeError("manifest does not contain the requested range")

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    global_state = prepare_global_state(args.output_root, device)
    bkse = load_bkse(args.bkse_checkpoint, device)

    generated_records = []
    for offset, record in enumerate(records, 1):
        index = int(record["idx"])
        image_id = str(record["image_id"])
        source = resolve_source(record, args.imagenet_root)
        if not source.is_file():
            raise FileNotFoundError(source)
        if args.verify_source_sha256 and sha256_file(source) != record["sha256"]:
            raise RuntimeError(f"source SHA-256 mismatch: {source}")
        clean = load_clean(source, transform, device)
        save_tensor(args.output_root / "clean" / f"{image_id}.pt", clean)

        random_mask, box_mask = make_masks(clean, index)
        save_tensor(
            args.output_root / "random_inpainting" / "operator_state" / "mask" / f"{image_id}.pt",
            random_mask,
        )
        save_tensor(
            args.output_root / "box_inpainting" / "operator_state" / "mask" / f"{image_id}.pt",
            box_mask,
        )

        set_seed(SEED + index)
        nonlinear_kernel = 1.2 * torch.randn(1, 512, 2, 2, device=device)
        nonlinear_path = (
            args.output_root
            / "nonlinear_deblur"
            / "operator_state"
            / "random_kernel"
            / f"{image_id}.pt"
        )
        save_tensor(nonlinear_path, nonlinear_kernel)

        with torch.no_grad():
            x01 = (clean + 1.0) / 2.0
            nonlinear = (2.0 * bkse.adaptKernel(x01, kernel=nonlinear_kernel) - 1.0).clamp(-1, 1)
            measurements = {
                "box_inpainting": clean * box_mask,
                "random_inpainting": clean * random_mask,
                "super_resolution": global_state["sr"](clean),
                "compressed_sensing": fwht_measurement(clean, global_state["permutation"]),
                "gaussian_deblur": blur_forward(clean, global_state["gaussian"]),
                "motion_deblur": blur_forward(clean, global_state["motion"]),
                "nonlinear_deblur": nonlinear,
                "jpeg_restoration": jpeg_decode(jpeg_encode(clean, 10), 10),
                "hdr_restoration": torch.clamp(clean / 0.5, -1, 1),
                "colorization": (clean * global_state["color_weight"]).sum(dim=1, keepdim=True),
            }

        task_records = {
            task: save_measurement(args.output_root, task, image_id, measurement)
            for task, measurement in measurements.items()
        }
        task_records["box_inpainting"]["mask"] = tensor_stats(box_mask)
        task_records["random_inpainting"]["mask"] = tensor_stats(random_mask)
        task_records["nonlinear_deblur"]["kernel_latent"] = tensor_stats(nonlinear_kernel)
        generated_records.append(
            {
                "idx": index,
                "image_id": image_id,
                "relative_path": record["relative_path"],
                "source_sha256": record.get("sha256"),
                "clean": tensor_stats(clean),
                "tasks": task_records,
            }
        )
        print(f"generated {offset}/{len(records)} image={image_id}", flush=True)

    metadata = args.output_root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    global_state["manifest"]["tasks"]["box_inpainting"] = {"per_image_state": "operator_state/mask"}
    global_state["manifest"]["tasks"]["random_inpainting"] = {"per_image_state": "operator_state/mask"}
    global_state["manifest"]["tasks"]["nonlinear_deblur"] = {
        "per_image_state": "operator_state/random_kernel",
        "checkpoint_sha256": sha256_file(args.bkse_checkpoint),
    }
    save_json(metadata / "operator_manifest.json", global_state["manifest"])
    generation = {
        "name": "dpf_ddpm_imagenet256_clean_fixed_operators",
        "tasks": list(TASKS),
        "start": args.start,
        "end": args.end,
        "num_records": len(generated_records),
        "source_manifest": str(args.manifest),
        "source_manifest_sha256": sha256_file(args.manifest),
        "bkse_checkpoint_sha256": sha256_file(args.bkse_checkpoint),
        "observation_noise": "added by paper runner, not stored here",
        "records": generated_records,
    }
    save_json(metadata / "generation_meta.json", {k: v for k, v in generation.items() if k != "records"})
    save_json(
        metadata / f"tensor_manifest_{args.start:05d}_{args.end:05d}.json",
        generation,
    )
    verify_output(args.output_root, [str(record["image_id"]) for record in records])
    print(f"PASS: generated and verified {len(records)} images x {len(TASKS)} tasks")


if __name__ == "__main__":
    main()
