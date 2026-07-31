#!/usr/bin/env python3
"""Generate noiseless fixed degradations for SD3.5 768x768 image sets.

This script generates a new immutable degraded-data tree from a fixed operator
state archive:

    your path/<task>/<dataset>/degraded_pt/*.pt
    your path/<task>/<dataset>/visual_png/*.png  (when meaningful)

All measurements are deterministic and noise-free.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image


TASKS = [
    "super_resolution",
    "random_inpainting",
    "box_inpainting",
    "motion_deblur",
    "gaussian_deblur",
    "nonlinear_deblur",
    "phase_retrieval",
    "jpeg_restoration",
    "hdr_restoration",
    "compressed_sensing",
    "colorization",
]

DATASETS = ["FFHQ768", "DIV2K768"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
BKSE_ROOT = Path("your path")
NONLINEAR_PROTOCOL = "bkse_full_768_fresh_gaussian_6x6_v1"
NONLINEAR_KERNEL_SHAPE = (1, 512, 6, 6)
SR_SCALE = 1 / 12
SR_OUTPUT_SIZE = 64
CS_IMAGE_SIZE = 768
CS_SAMPLE_RATIO = 0.25
CS_SAMPLE_COUNT = 147456
CS_CENTER_SIZE = 33
CS_MASK_SEED = 20260711
CS_PROTOCOL = "variable_density_partial_fourier_25pct_v1"
PHASE_IMAGE_SIZE = 768
PHASE_DPS_OVERSAMPLE = 2.0
PHASE_PAD = int((PHASE_DPS_OVERSAMPLE / 8.0) * PHASE_IMAGE_SIZE)
PHASE_OUTPUT_SIZE = PHASE_IMAGE_SIZE + 2 * PHASE_PAD
PHASE_PROTOCOL = "daps_intensity01_scaled_padding_768_to_1152_v2"


def add_dmplug_to_path() -> None:
    dmplug = Path("your path")
    if str(dmplug) not in sys.path:
        sys.path.insert(0, str(dmplug))


def mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            data = f.read(chunk)
            if not data:
                break
            h.update(data)
    return h.hexdigest()


def ensure_operator_state(tar_path: Path, state_root: Path) -> None:
    if (state_root / "jpeg_restoration" / "operator_state" / "config.json").exists():
        return
    mkdir(state_root)
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(state_root)


def list_images(dataset_dir: Path) -> list[Path]:
    paths = [p for p in dataset_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    return sorted(paths, key=lambda p: p.name)


def load_rgb_tensor(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return ten * 2.0 - 1.0


def save_tensor(path: Path, tensor: torch.Tensor) -> None:
    mkdir(path.parent)
    value = tensor.detach().cpu()
    value = value.to(torch.complex64) if value.is_complex() else value.float()
    torch.save(value, path)


def load_tensor_payload(path: Path, device: str | torch.device = "cpu") -> torch.Tensor:
    try:
        obj = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location=device)
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        for key in ("kernel_latent", "measurement", "y", "degraded", "data", "tensor"):
            value = obj.get(key)
            if isinstance(value, torch.Tensor):
                return value
    raise TypeError(f"cannot find tensor payload in {path}")


def save_nonlinear_kernel_state(
    path: Path,
    *,
    image_index: int,
    base_seed: int,
    scale: float,
    overwrite: bool,
) -> tuple[torch.Tensor, int]:
    seed = int(base_seed) + int(image_index)
    if path.exists() and not overwrite:
        kernel = load_tensor_payload(path, device="cpu").float()
        if tuple(kernel.shape) != NONLINEAR_KERNEL_SHAPE:
            raise ValueError(
                f"existing nonlinear kernel has shape {tuple(kernel.shape)}, "
                f"expected {NONLINEAR_KERNEL_SHAPE}: {path}"
            )
        return kernel, seed

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    kernel = float(scale) * torch.randn(
        NONLINEAR_KERNEL_SHAPE,
        generator=generator,
        dtype=torch.float32,
    )
    payload = {
        "kernel_latent": kernel,
        "shape": list(NONLINEAR_KERNEL_SHAPE),
        "scale": float(scale),
        "source": "BKSE Gaussian latent prior",
        "seed": seed,
        "image_index": int(image_index),
        "protocol": NONLINEAR_PROTOCOL,
    }
    mkdir(path.parent)
    torch.save(payload, path)
    return kernel, seed


def load_bkse_model(device: torch.device):
    # BKSE uses absolute imports such as `models.*`; prefer its own tree.
    dmplug_root = BKSE_ROOT.parent
    for path in (dmplug_root, BKSE_ROOT):
        path_s = str(path)
        if path_s in sys.path:
            sys.path.remove(path_s)
    sys.path.insert(0, str(dmplug_root))
    sys.path.insert(0, str(BKSE_ROOT))
    for package in ("models", "utils", "data", "options"):
        module = sys.modules.get(package)
        module_file = (getattr(module, "__file__", "") or "") if module else ""
        if module is not None and str(BKSE_ROOT) not in module_file:
            for name in list(sys.modules):
                if name == package or name.startswith(package + "."):
                    del sys.modules[name]

    from bkse.models.kernel_encoding.kernel_wizard import KernelWizard

    opt_path = BKSE_ROOT / "options" / "generate_blur" / "default.yml"
    model_path = BKSE_ROOT / "experiments" / "pretrained" / "GOPRO_wVAE.pth"
    with opt_path.open("r", encoding="utf-8") as f:
        opt = yaml.safe_load(f)["KernelWizard"]
    opt["pretrained"] = str(model_path)
    model = KernelWizard(opt)
    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def tensor_to_uint8_rgb(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu().float()
    if x.ndim == 4:
        x = x[0]
    if x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    x = ((x.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
    return x.permute(1, 2, 0).numpy()


def save_visual(path: Path, tensor: torch.Tensor) -> None:
    mkdir(path.parent)
    Image.fromarray(tensor_to_uint8_rgb(tensor), mode="RGB").save(path)


def save_phase_visual(path: Path, magnitude: torch.Tensor) -> None:
    mkdir(path.parent)
    mag = magnitude.detach().cpu().float()
    if mag.ndim == 4:
        mag = mag[0]
    # Average RGB measurement channels, log-compress, then min-max normalize.
    mag = mag.mean(dim=0)
    mag = torch.log1p(mag)
    mag = mag - mag.min()
    denom = mag.max().clamp_min(1e-12)
    arr = (mag / denom * 255.0).round().to(torch.uint8).numpy()
    Image.fromarray(arr, mode="L").save(path)


def make_sr_operator() -> Callable[[torch.Tensor], torch.Tensor]:
    add_dmplug_to_path()
    from util.resizer import Resizer

    resizer = Resizer((1, 3, 768, 768), SR_SCALE)
    resizer.eval()

    def forward(x: torch.Tensor) -> torch.Tensor:
        return resizer(x)

    return forward


def load_blur_kernel(state_root: Path, task: str) -> torch.Tensor:
    kernel = torch.load(state_root / task / "operator_state" / "kernel.pt", map_location="cpu")
    return kernel.float().reshape(1, 1, kernel.shape[-2], kernel.shape[-1])


def blur_forward(kernel: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    pad = kernel.shape[-1] // 2
    weight = kernel.repeat(x.shape[1], 1, 1, 1).to(x.device)
    return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), weight, groups=x.shape[1])


def load_resized_mask(state_root: Path, task: str, index: int, size: int = 768) -> torch.Tensor:
    mask = torch.load(
        state_root / task / "operator_state" / "mask" / f"{index:05d}.pt",
        map_location="cpu",
    ).float()
    if mask.shape[-1] != size or mask.shape[-2] != size:
        mask = F.interpolate(mask, size=(size, size), mode="nearest")
    return mask


def make_phase_operator() -> Callable[[torch.Tensor], torch.Tensor]:
    add_dmplug_to_path()
    from util.img_utils import fft2_m

    def forward(x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (PHASE_IMAGE_SIZE, PHASE_IMAGE_SIZE):
            raise ValueError(
                f"phase retrieval expects {PHASE_IMAGE_SIZE}x{PHASE_IMAGE_SIZE} input, "
                f"got {tuple(x.shape[-2:])}"
            )
        # Match the official DAPS phase operator: model-space [-1, 1]
        # becomes a nonnegative [0, 1] intensity before zero padding.
        x01 = x * 0.5 + 0.5
        padded = F.pad(x01, (PHASE_PAD, PHASE_PAD, PHASE_PAD, PHASE_PAD))
        return fft2_m(padded).abs()

    return forward


def make_jpeg_operator() -> Callable[[torch.Tensor], torch.Tensor]:
    add_dmplug_to_path()
    from guided_diffusion.jpeg_torch import jpeg_decode, jpeg_encode

    def forward(x: torch.Tensor) -> torch.Tensor:
        return jpeg_decode(jpeg_encode(x, 10), 10).clamp(-1, 1)

    return forward


def hdr_forward(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x / 0.5, -1, 1)


def color_forward(weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (x * weight.to(x.device)).sum(dim=1, keepdim=True)


def make_fourier_mask_state(path: Path, *, seed: int, overwrite: bool) -> dict:
    if path.exists() and not overwrite:
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(path, map_location="cpu")
        if not isinstance(state, dict) or "mask" not in state or "sampled_indices" not in state:
            raise TypeError(f"invalid partial-Fourier state: {path}")
        return state

    n = CS_IMAGE_SIZE
    coordinates = torch.round(torch.fft.fftfreq(n) * n).to(torch.int64)
    ky, kx = torch.meshgrid(coordinates, coordinates, indexing="ij")
    rows, cols = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    flat = rows * n + cols
    partner = ((-rows) % n) * n + ((-cols) % n)

    half_center = CS_CENTER_SIZE // 2
    center = (kx.abs() <= half_center) & (ky.abs() <= half_center)
    self_conjugate = flat == partner
    forced = center | self_conjugate
    pair_representatives = (flat < partner) & ~forced
    candidate_flat = flat[pair_representatives]
    candidate_partner = partner[pair_representatives]
    radius = torch.sqrt(kx[pair_representatives].double().square() + ky[pair_representatives].double().square())
    weights = (radius + 1.0).pow(-2)

    forced_count = int(forced.sum().item())
    remaining = CS_SAMPLE_COUNT - forced_count
    if remaining < 0 or remaining % 2:
        raise RuntimeError(f"invalid forced Fourier count {forced_count} for target {CS_SAMPLE_COUNT}")
    pair_count = remaining // 2
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    chosen = torch.multinomial(weights, pair_count, replacement=False, generator=generator)

    mask = forced.flatten().clone()
    mask[candidate_flat[chosen]] = True
    mask[candidate_partner[chosen]] = True
    mask = mask.reshape(n, n)
    sampled_indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten().to(torch.int64)
    partner_mask = mask.flatten()[partner.flatten()].reshape(n, n)
    if sampled_indices.numel() != CS_SAMPLE_COUNT:
        raise RuntimeError(f"expected {CS_SAMPLE_COUNT} Fourier samples, got {sampled_indices.numel()}")
    if not torch.equal(mask, partner_mask):
        raise RuntimeError("generated Fourier mask is not conjugate symmetric")

    state = {
        "mask": mask.to(torch.bool),
        "sampled_indices": sampled_indices,
        "image_size": n,
        "sample_ratio": CS_SAMPLE_RATIO,
        "sample_count": CS_SAMPLE_COUNT,
        "center_size": CS_CENTER_SIZE,
        "self_conjugate_count": int(self_conjugate.sum().item()),
        "forced_count": forced_count,
        "sampled_pair_count": pair_count,
        "weight": "(sqrt(kx^2 + ky^2) + 1)^-2",
        "seed": int(seed),
        "protocol": CS_PROTOCOL,
        "fft_norm": "ortho",
        "shared_across_rgb": True,
        "shared_across_images": True,
    }
    mkdir(path.parent)
    torch.save(state, path)
    write_json(path.parent / "config.json", {key: value for key, value in state.items() if not torch.is_tensor(value)})
    return state


def partial_fourier_forward(x: torch.Tensor, sampled_indices: torch.Tensor) -> torch.Tensor:
    if x.shape[-2:] != (CS_IMAGE_SIZE, CS_IMAGE_SIZE):
        raise ValueError(f"partial Fourier CS expects 768x768 input, got {tuple(x.shape)}")
    spectrum = torch.fft.fft2(x.float(), norm="ortho").flatten(-2)
    return spectrum.index_select(-1, sampled_indices.to(x.device))


def partial_fourier_adjoint(y: torch.Tensor, sampled_indices: torch.Tensor) -> torch.Tensor:
    full = torch.zeros(
        *y.shape[:-1],
        CS_IMAGE_SIZE * CS_IMAGE_SIZE,
        dtype=torch.complex64,
        device=y.device,
    )
    full.index_copy_(-1, sampled_indices.to(y.device), y.to(torch.complex64))
    return torch.fft.ifft2(full.reshape(*y.shape[:-1], CS_IMAGE_SIZE, CS_IMAGE_SIZE), norm="ortho").real


def write_json(path: Path, obj: object) -> None:
    mkdir(path.parent)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def task_config(
    task: str,
    *,
    nonlinear_kernel_base_seed: int = 20260711,
    nonlinear_kernel_scale: float = 1.2,
    fourier_mask_seed: int = CS_MASK_SEED,
) -> dict:
    base = {
        "task": task,
        "image_size": 768,
        "noise": "none",
        "input_range": "[-1, 1]",
    }
    if task == "super_resolution":
        base.update({
            "operator": "Resizer((1,3,768,768), 1/12)",
            "scale_factor": SR_SCALE,
            "downsampling_factor": 12,
            "output_shape": [1, 3, SR_OUTPUT_SIZE, SR_OUTPUT_SIZE],
            "protocol": "sr_768_to_64_resizer_12x_v1",
        })
    elif task in {"random_inpainting", "box_inpainting"}:
        base.update({"operator": "old 256 mask resized to 768 with nearest-neighbor", "output_shape": [1, 3, 768, 768]})
    elif task in {"motion_deblur", "gaussian_deblur"}:
        base.update({"operator": "reflect-padded depthwise convolution with saved 61x61 kernel", "output_shape": [1, 3, 768, 768]})
    elif task == "nonlinear_deblur":
        base.update({
            "operator": "full-image BKSE KernelWizard adaptKernel with fixed per-image fresh Gaussian 6x6 latent",
            "output_shape": [1, 3, 768, 768],
            "kernel_shape": list(NONLINEAR_KERNEL_SHAPE),
            "kernel_scale": float(nonlinear_kernel_scale),
            "kernel_base_seed": int(nonlinear_kernel_base_seed),
            "protocol": NONLINEAR_PROTOCOL,
            "formula": "clamp(2 * BKSE((x + 1) / 2, k_i) - 1, -1, 1)",
            "note": "Each image receives one independently sampled, permanently saved k_i. The same state is reused for measurement generation and every inverse solver call. No tiling is used.",
        })
    elif task == "phase_retrieval":
        base.update({
            "operator": "abs(fft2_m(pad192((x + 1) / 2)))",
            "input_model_range": [-1.0, 1.0],
            "fft_intensity_range": [0.0, 1.0],
            "pre_fft_transform": "x01 = x * 0.5 + 0.5",
            "output_shape": [1, 3, PHASE_OUTPUT_SIZE, PHASE_OUTPUT_SIZE],
            "pad_per_side": PHASE_PAD,
            "linear_oversampling_factor": PHASE_OUTPUT_SIZE / PHASE_IMAGE_SIZE,
            "measurement_ratio": (PHASE_OUTPUT_SIZE / PHASE_IMAGE_SIZE) ** 2,
            "dps_oversample_parameter": PHASE_DPS_OVERSAMPLE,
            "fft_norm": "ortho",
            "centered_fft": True,
            "protocol": PHASE_PROTOCOL,
        })
    elif task == "jpeg_restoration":
        base.update({"operator": "jpeg_decode(jpeg_encode(x, qf=10), qf=10)", "output_shape": [1, 3, 768, 768]})
    elif task == "hdr_restoration":
        base.update({"operator": "clip(x / 0.5, -1, 1)", "output_shape": [1, 3, 768, 768]})
    elif task == "compressed_sensing":
        base.update({
            "operator": "packed global variable-density partial Fourier with orthonormal 2D FFT",
            "output_shape": [1, 3, CS_SAMPLE_COUNT],
            "output_dtype": "complex64",
            "sample_ratio": CS_SAMPLE_RATIO,
            "sample_count_per_channel": CS_SAMPLE_COUNT,
            "fully_sampled_center": [CS_CENTER_SIZE, CS_CENTER_SIZE],
            "all_self_conjugate_bins": True,
            "weight": "(sqrt(kx^2 + ky^2) + 1)^-2",
            "mask_seed": int(fourier_mask_seed),
            "fft_norm": "ortho",
            "same_mask_for_rgb": True,
            "same_mask_for_all_images": True,
            "conjugate_symmetric": True,
            "protocol": CS_PROTOCOL,
        })
    elif task == "colorization":
        base.update({"operator": "sum_c weight_c x_c with saved weights", "output_shape": [1, 1, 768, 768]})
    return base


def generate_dataset(
    *,
    task: str,
    dataset: str,
    image_paths: list[Path],
    state_root: Path,
    out_root: Path,
    device: torch.device,
    max_images: int | None,
    skip_existing: bool,
    nonlinear_kernel_base_seed: int,
    nonlinear_kernel_scale: float,
    regenerate_nonlinear_kernels: bool,
    fourier_mask_seed: int,
    regenerate_fourier_mask: bool,
) -> None:
    out_dir = out_root / task / dataset
    pt_dir = out_dir / "degraded_pt"
    png_dir = out_dir / "visual_png"
    mkdir(pt_dir)
    manifest_path = out_dir / "manifest.jsonl"

    images = image_paths[:max_images] if max_images is not None else image_paths

    # Shared state for the task.
    sr_forward = make_sr_operator() if task == "super_resolution" else None
    phase_forward = make_phase_operator() if task == "phase_retrieval" else None
    jpeg_forward = make_jpeg_operator() if task == "jpeg_restoration" else None
    blur_kernel = load_blur_kernel(state_root, task) if task in {"motion_deblur", "gaussian_deblur"} else None
    fourier_state = None
    if task == "compressed_sensing":
        fourier_state = make_fourier_mask_state(
            state_root / "compressed_sensing" / "operator_state" / "fourier_mask.pt",
            seed=fourier_mask_seed,
            overwrite=regenerate_fourier_mask,
        )
    color_weight = torch.load(state_root / "colorization" / "operator_state" / "weight.pt", map_location="cpu").float().reshape(1, 3, 1, 1) if task == "colorization" else None

    nonlinear_model = load_bkse_model(device) if task == "nonlinear_deblur" else None

    existing_manifest = manifest_path.exists() and skip_existing
    mf = manifest_path.open("a" if existing_manifest else "w", encoding="utf-8")
    try:
        for local_idx, img_path in enumerate(images):
            stem = img_path.stem
            pt_path = pt_dir / f"{stem}.pt"
            if skip_existing and pt_path.exists():
                continue

            x = load_rgb_tensor(img_path).to(device)

            with torch.no_grad():
                if task == "super_resolution":
                    y = sr_forward(x.cpu()).cpu()
                    visual = y
                elif task in {"random_inpainting", "box_inpainting"}:
                    mask = load_resized_mask(state_root, task, local_idx).to(device)
                    y = x * mask
                    visual = y
                elif task in {"motion_deblur", "gaussian_deblur"}:
                    y = blur_forward(blur_kernel, x)
                    visual = y
                elif task == "nonlinear_deblur":
                    kernel_path = (
                        state_root
                        / "nonlinear_deblur"
                        / "operator_state"
                        / "random_kernel"
                        / f"{local_idx:05d}.pt"
                    )
                    kernel, nonlinear_seed = save_nonlinear_kernel_state(
                        kernel_path,
                        image_index=local_idx,
                        base_seed=nonlinear_kernel_base_seed,
                        scale=nonlinear_kernel_scale,
                        overwrite=regenerate_nonlinear_kernels,
                    )
                    kernel = kernel.to(device)
                    x01 = (x + 1.0) / 2.0
                    y_unclamped = 2.0 * nonlinear_model.adaptKernel(x01, kernel=kernel) - 1.0
                    nonlinear_saturation_fraction = float((y_unclamped.abs() > 1.0).float().mean().item())
                    y = y_unclamped.clamp(-1, 1)
                    visual = y
                elif task == "phase_retrieval":
                    y = phase_forward(x)
                    visual = None
                elif task == "jpeg_restoration":
                    y = jpeg_forward(x)
                    visual = y
                elif task == "hdr_restoration":
                    y = hdr_forward(x)
                    visual = y
                elif task == "compressed_sensing":
                    sampled_indices = fourier_state["sampled_indices"].to(device)
                    y = partial_fourier_forward(x, sampled_indices)
                    visual = partial_fourier_adjoint(y, sampled_indices)
                elif task == "colorization":
                    y = color_forward(color_weight, x)
                    visual = y.repeat(1, 3, 1, 1)
                else:
                    raise KeyError(task)

            save_tensor(pt_path, y)
            if visual is not None:
                save_visual(png_dir / f"{stem}.png", visual)
            elif task == "phase_retrieval":
                save_phase_visual(png_dir / f"{stem}.png", y)

            row = {
                "dataset": dataset,
                "task": task,
                "local_index": local_idx,
                "operator_index": local_idx,
                "source_image": str(img_path),
                "source_name": img_path.name,
                "degraded_pt": str(pt_path),
                "measurement_shape": list(y.shape),
                "measurement_dtype": str(y.dtype),
            }
            if task == "compressed_sensing":
                row.update({
                    "operator_state": str(state_root / "compressed_sensing" / "operator_state" / "fourier_mask.pt"),
                    "protocol": CS_PROTOCOL,
                    "sample_count_per_channel": CS_SAMPLE_COUNT,
                    "sample_ratio": CS_SAMPLE_RATIO,
                    "mask_seed": int(fourier_mask_seed),
                })
            if task == "phase_retrieval":
                row.update({
                    "protocol": PHASE_PROTOCOL,
                    "formula": "abs(fft2_m(pad192((x + 1) / 2)))",
                    "pad_per_side": PHASE_PAD,
                    "fft_intensity_range": [0.0, 1.0],
                })
            if task == "nonlinear_deblur":
                row.update({
                    "operator_state": str(kernel_path),
                    "operator_seed": nonlinear_seed,
                    "kernel_shape": list(NONLINEAR_KERNEL_SHAPE),
                    "kernel_scale": float(nonlinear_kernel_scale),
                    "protocol": NONLINEAR_PROTOCOL,
                    "preclamp_saturation_fraction": nonlinear_saturation_fraction,
                })
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            mf.flush()
            if (local_idx + 1) % 25 == 0:
                print(f"[{time.strftime('%F %T')}] {task}/{dataset}: {local_idx + 1}/{len(images)}", flush=True)
    finally:
        mf.close()


def write_readme(out_root: Path, args: argparse.Namespace, tar_sha: str) -> None:
    text = f"""# SD3.5 768x768 fixed noiseless degraded data

This directory contains fixed, noiseless degraded observations for the two
immutable SD3.5 image sets:

- `your path/FFHQ768` (1000 RGB PNGs)
- `your path/DIV2K768` (800 RGB PNGs)

The source fixed operator states are loaded from the supplied benchmark archive:

- `{args.operator_tar}`
- SHA256: `{tar_sha}`

Output layout:

```text
your path/<task>/<dataset>/degraded_pt/<image_stem>.pt
your path/<task>/<dataset>/visual_png/<image_stem>.png
your path/<task>/<dataset>/manifest.jsonl
```

`degraded_pt` is the exact measurement used by experiments. `visual_png` is
only a preview where a meaningful visualization exists.

All measurements use clean/noiseless operators. No Gaussian observation noise
is added.

## Tasks

The 11 generated tasks are:

{chr(10).join(f'- `{task}`' for task in TASKS)}

Most tasks are direct 768x768 applications of the old fixed operator state.
`nonlinear_deblur` uses full-image BKSE inference. Each image has one fixed
fresh Gaussian latent with shape `1x512x6x6`, scale
`{args.nonlinear_kernel_scale}`, and seed
`{args.nonlinear_kernel_base_seed} + image_index`. The latent is sampled once,
saved with metadata, and reused by all methods. The exact operator is
`clamp(2 * BKSE((x + 1) / 2, k_i) - 1, -1, 1)`.

`compressed_sensing` is global variable-density partial-Fourier sensing. It
uses an orthonormal 2D FFT, a fixed conjugate-symmetric 25% mask shared across
RGB and all images, a fully sampled 33x33 center, all four self-conjugate bins,
radial pair weight `(sqrt(kx^2 + ky^2) + 1)^-2`, and mask seed
`{args.fourier_mask_seed}`. Measurements are packed complex64 tensors with
shape `[1, 3, 147456]`.

`phase_retrieval` is the resolution-scaled extension of the DAPS operator. It
keeps the original DAPS relative geometry by setting
`pad = int((2.0 / 8.0) * image_size) = 192` per side. The exact noiseless
measurement is `abs(fft2_m(pad192((x + 1) / 2)))`: the model-space image is
mapped from `[-1, 1]` to a nonnegative `[0, 1]` intensity before zero padding.
The centered orthonormal FFT output has shape `[1, 3, 1152, 1152]`.

Generation script:

- `your path/generate_degraded_sd35_768.py`

Re-run command:

```bash
python generate_degraded_sd35_768.py \\
  --original-root "your path" \\
  --out-root "your path" \\
  --operator-tar "your path" \\
  --device cuda \\
  --skip-existing
```
"""
    (out_root / "README.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-root", type=Path, default=Path("your path"))
    parser.add_argument("--out-root", type=Path, default=Path("your path"))
    parser.add_argument("--operator-tar", type=Path, default=Path("your path"))
    parser.add_argument("--state-root", type=Path, default=None)
    parser.add_argument("--tasks", nargs="*", default=TASKS)
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--write-sha256", action="store_true")
    parser.add_argument("--nonlinear-kernel-base-seed", type=int, default=20260711)
    parser.add_argument("--nonlinear-kernel-scale", type=float, default=1.2)
    parser.add_argument("--regenerate-nonlinear-kernels", action="store_true")
    parser.add_argument("--fourier-mask-seed", type=int, default=CS_MASK_SEED)
    parser.add_argument("--regenerate-fourier-mask", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = args.out_root
    state_root = args.state_root or (out_root / "operator_state_source")
    mkdir(out_root)
    mkdir(out_root / "generation_scripts")

    nonlinear_only_fresh = (
        set(args.tasks) == {"nonlinear_deblur"}
        and args.regenerate_nonlinear_kernels
    )
    fourier_only_fresh = (
        set(args.tasks) == {"compressed_sensing"}
        and args.regenerate_fourier_mask
    )
    if nonlinear_only_fresh or fourier_only_fresh:
        mkdir(state_root)
    else:
        ensure_operator_state(args.operator_tar, state_root)
    tar_sha = sha256_file(args.operator_tar)

    # Record per-task configs before generation.
    for task in args.tasks:
        write_json(
            out_root / task / "config_768.json",
            task_config(
                task,
                nonlinear_kernel_base_seed=args.nonlinear_kernel_base_seed,
                nonlinear_kernel_scale=args.nonlinear_kernel_scale,
                fourier_mask_seed=args.fourier_mask_seed,
            ),
        )

    # Keep a copy of this script inside the generated dataset.
    script_src = Path(__file__).resolve()
    script_dst = out_root / "generation_scripts" / script_src.name
    if script_src != script_dst:
        script_dst.write_text(script_src.read_text(encoding="utf-8"), encoding="utf-8")

    write_readme(out_root, args, tar_sha)

    device = torch.device(args.device)
    print(f"Using device: {device}", flush=True)
    print(f"State root: {state_root}", flush=True)

    for task in args.tasks:
        if task not in TASKS:
            raise ValueError(f"unknown task: {task}")
        for dataset in args.datasets:
            dataset_dir = args.original_root / dataset
            images = list_images(dataset_dir)
            if not images:
                raise FileNotFoundError(f"no images found in {dataset_dir}")
            print(f"[{time.strftime('%F %T')}] start {task}/{dataset} images={len(images)}", flush=True)
            generate_dataset(
                task=task,
                dataset=dataset,
                image_paths=images,
                state_root=state_root,
                out_root=out_root,
                device=device,
                max_images=args.max_images,
                skip_existing=args.skip_existing,
                nonlinear_kernel_base_seed=args.nonlinear_kernel_base_seed,
                nonlinear_kernel_scale=args.nonlinear_kernel_scale,
                regenerate_nonlinear_kernels=args.regenerate_nonlinear_kernels,
                fourier_mask_seed=args.fourier_mask_seed,
                regenerate_fourier_mask=args.regenerate_fourier_mask,
            )
            print(f"[{time.strftime('%F %T')}] done {task}/{dataset}", flush=True)

    if args.write_sha256:
        sha_path = out_root / "SHA256SUMS.txt"
        with sha_path.open("w", encoding="utf-8") as f:
            for p in sorted(out_root.rglob("*.pt")):
                f.write(f"{sha256_file(p)}  {p.relative_to(out_root)}\n")
        print(f"wrote {sha_path}", flush=True)


if __name__ == "__main__":
    main()
