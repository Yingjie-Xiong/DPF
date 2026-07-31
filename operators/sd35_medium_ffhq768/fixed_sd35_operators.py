#!/usr/bin/env python3
"""Shared fixed degradation operators for the SD3.5 768x768 benchmark.

This module is intentionally project-independent.  All experiments should load
operators from the immutable state tree under `your path` instead of
resampling masks, kernels, permutations, JPEG settings, or phase settings.

Typical use:

    import sys
    sys.path.insert(0, "your path")
    from fixed_sd35_operators import load_fixed_operator, load_fixed_measurement

    op = load_fixed_operator("motion_deblur", dataset="FFHQ768", index=0, device="cuda")
    y = load_fixed_measurement("motion_deblur", dataset="FFHQ768", index=0, device="cuda")
    Ax = op.A(x)
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


DEFAULT_DEGRADED_ROOT = Path("your path")
DEFAULT_STATE_ROOT = DEFAULT_DEGRADED_ROOT / "operator_state_source"
DEFAULT_DATASET = "FFHQ768"
IMAGE_SIZE = 768
TILE_SIZE = 256
SR_SCALE = 1 / 12
SR_OUTPUT_SIZE = 64
CS_SAMPLE_COUNT = 147456
CS_PROTOCOL = "variable_density_partial_fourier_25pct_v1"
PHASE_DPS_OVERSAMPLE = 2.0
PHASE_PAD = int((PHASE_DPS_OVERSAMPLE / 8.0) * IMAGE_SIZE)
PHASE_OUTPUT_SIZE = IMAGE_SIZE + 2 * PHASE_PAD
PHASE_PROTOCOL = "daps_intensity01_scaled_padding_768_to_1152_v2"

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

TASK_ALIASES = {
    "sr": "super_resolution",
    "superres": "super_resolution",
    "sr_avgpool": "super_resolution",
    "sr_bicubic": "super_resolution",
    "random_inpaint": "random_inpainting",
    "inpainting": "random_inpainting",
    "box_inpaint": "box_inpainting",
    "deblur_motion": "motion_deblur",
    "motion_blur": "motion_deblur",
    "deblur_gauss": "gaussian_deblur",
    "gaussian_blur": "gaussian_deblur",
    "nonlinear_blur": "nonlinear_deblur",
    "phase": "phase_retrieval",
    "pr": "phase_retrieval",
    "jpeg": "jpeg_restoration",
    "hdr": "hdr_restoration",
    "cs": "compressed_sensing",
    "color": "colorization",
}


def canonical_task(task: str) -> str:
    task = TASK_ALIASES.get(task, task)
    if task not in TASKS:
        raise KeyError(f"unknown fixed SD3.5 task: {task}")
    return task


def _add_dmplug_to_path() -> None:
    dmplug = Path("your path")
    if str(dmplug) not in sys.path:
        sys.path.insert(0, str(dmplug))


DMPLUG_ROOT = Path("your path")
BKSE_ROOT = DMPLUG_ROOT / "bkse"


def _prefer_bkse_imports() -> None:
    """Load BKSE's absolute imports without relying on another project tree."""
    for path in (DMPLUG_ROOT, BKSE_ROOT):
        path_s = str(path)
        if path_s in sys.path:
            sys.path.remove(path_s)
    sys.path.insert(0, str(DMPLUG_ROOT))
    sys.path.insert(0, str(BKSE_ROOT))
    for package in ("models", "utils", "data", "options"):
        module = sys.modules.get(package)
        module_file = (getattr(module, "__file__", "") or "") if module else ""
        if module is not None and str(BKSE_ROOT) not in module_file:
            for name in list(sys.modules):
                if name == package or name.startswith(package + "."):
                    del sys.modules[name]


class _NonlinearBlurFixed:
    """Minimal fixed BKSE wrapper without importing DMPlug's global operators."""

    _model_cache: dict[str, Any] = {}

    def __init__(self, root: Path, image_index: int, device: torch.device) -> None:
        self.root = Path(root).expanduser().resolve()
        self.image_id = f"{int(image_index):05d}"
        self.device = device
        self.blur_model = self._load_model(device)
        kernel_path = (
            self.root
            / "nonlinear_deblur"
            / "operator_state"
            / "random_kernel"
            / f"{self.image_id}.pt"
        )
        self.random_kernel = _load_tensor(kernel_path, device=device).float()
        expected_shape = (1, 512, 6, 6)
        if tuple(self.random_kernel.shape) != expected_shape:
            raise ValueError(
                f"nonlinear-deblur kernel {kernel_path} has shape "
                f"{tuple(self.random_kernel.shape)}; full 768 BKSE requires {expected_shape}"
            )

    @classmethod
    def _load_model(cls, device: torch.device):
        key = str(device)
        if key in cls._model_cache:
            return cls._model_cache[key]
        _prefer_bkse_imports()
        from bkse.models.kernel_encoding.kernel_wizard import KernelWizard

        opt_path = BKSE_ROOT / "options" / "generate_blur" / "default.yml"
        model_path = BKSE_ROOT / "experiments" / "pretrained" / "GOPRO_wVAE.pth"
        with opt_path.open("r", encoding="utf-8") as f:
            opt = yaml.safe_load(f)["KernelWizard"]
        opt["pretrained"] = str(model_path)
        model = KernelWizard(opt)
        model.eval()
        try:
            state = torch.load(str(model_path), map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(str(model_path), map_location=device)
        model.load_state_dict(state)
        model = model.to(device)
        for param in model.parameters():
            param.requires_grad = False
        cls._model_cache[key] = model
        return model

    def __call__(self, x: torch.Tensor, skip_clamp: bool = False) -> torch.Tensor:
        x01 = (x.to(self.device) + 1.0) / 2.0
        out = self.blur_model.adaptKernel(x01, kernel=self.random_kernel)
        out = out * 2.0 - 1.0
        return out if skip_clamp else out.clamp(-1, 1)


def _load_tensor(path: Path, device: str | torch.device = "cpu") -> torch.Tensor:
    try:
        obj = torch.load(str(path), map_location=device, weights_only=True)
    except TypeError:
        obj = torch.load(str(path), map_location=device)
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        for key in ("kernel_latent", "measurement", "y", "degraded", "data", "tensor"):
            value = obj.get(key)
            if isinstance(value, torch.Tensor):
                return value
    raise TypeError(f"cannot find tensor payload in {path}")


def _as_device(device: str | torch.device) -> torch.device:
    return torch.device(device)


def _least_used_cuda_device(primary: torch.device) -> torch.device:
    if primary.type != "cuda" or torch.cuda.device_count() < 2:
        return primary
    primary_index = primary.index if primary.index is not None else torch.cuda.current_device()
    candidates = [i for i in range(torch.cuda.device_count()) if i != primary_index]
    free_bytes = []
    for index in candidates:
        try:
            free_bytes.append((torch.cuda.mem_get_info(index)[0], index))
        except RuntimeError:
            pass
    if not free_bytes:
        return primary
    return torch.device(f"cuda:{max(free_bytes)[1]}")


@dataclass(frozen=True)
class ManifestRecord:
    task: str
    dataset: str
    local_index: int
    source_name: str
    source_stem: str
    degraded_pt: Path


@lru_cache(maxsize=None)
def _read_manifest(
    degraded_root_s: str,
    task: str,
    dataset: str,
) -> tuple[ManifestRecord, ...]:
    degraded_root = Path(degraded_root_s)
    manifest = degraded_root / task / dataset / "manifest.jsonl"
    records: list[ManifestRecord] = []
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            source_name = row["source_name"]
            records.append(
                ManifestRecord(
                    task=task,
                    dataset=dataset,
                    local_index=int(row["local_index"]),
                    source_name=source_name,
                    source_stem=Path(source_name).stem,
                    degraded_pt=Path(row["degraded_pt"]),
                )
            )
    return tuple(records)


def resolve_record(
    task: str,
    *,
    dataset: str = DEFAULT_DATASET,
    index: int | None = None,
    image_name: str | None = None,
    image_stem: str | None = None,
    degraded_root: str | Path = DEFAULT_DEGRADED_ROOT,
) -> ManifestRecord:
    """Resolve a dataset item to the fixed per-image operator index."""
    task = canonical_task(task)
    records = _read_manifest(str(Path(degraded_root)), task, dataset)
    if index is not None:
        try:
            return records[int(index)]
        except IndexError as exc:
            raise IndexError(f"{task}/{dataset} index out of range: {index}") from exc
    if image_name is not None:
        stem = Path(image_name).stem
    elif image_stem is not None:
        stem = image_stem
    else:
        raise ValueError("provide one of index, image_name, or image_stem")
    for record in records:
        if record.source_stem == stem or record.source_name == image_name:
            return record
    raise KeyError(f"no fixed record for {task}/{dataset}: {stem}")


def load_fixed_measurement(
    task: str,
    *,
    dataset: str = DEFAULT_DATASET,
    index: int | None = None,
    image_name: str | None = None,
    image_stem: str | None = None,
    degraded_root: str | Path = DEFAULT_DEGRADED_ROOT,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    record = resolve_record(
        task,
        dataset=dataset,
        index=index,
        image_name=image_name,
        image_stem=image_stem,
        degraded_root=degraded_root,
    )
    measurement = _load_tensor(record.degraded_pt, device=device)
    return measurement.to(torch.complex64) if measurement.is_complex() else measurement.float()


class FixedOperator:
    task: str

    def A(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.forward(x, **kwargs)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.forward(x, **kwargs)

    @staticmethod
    def measurement_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.real(torch.sum(torch.conj(a) * b))

    @staticmethod
    def measurement_loss(
        prediction: torch.Tensor,
        measurement: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        squared = (prediction - measurement).abs().square()
        if reduction == "mean":
            return squared.mean()
        if reduction == "sum":
            return squared.sum()
        if reduction == "none":
            return squared
        raise ValueError(f"unknown measurement loss reduction: {reduction}")

    @staticmethod
    def residual_norm(prediction: torch.Tensor, measurement: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm((prediction - measurement).reshape(-1))


class SuperResolutionOperator(FixedOperator):
    task = "super_resolution"

    def __init__(self, state_root: Path, device: str | torch.device = "cpu") -> None:
        from _vendor.resizer import Resizer

        self.device = _as_device(device)
        self.resizer = Resizer((1, 3, IMAGE_SIZE, IMAGE_SIZE), SR_SCALE).to(self.device)
        self.resizer.eval()

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        output = self.resizer(x.to(self.device))
        if output.shape[-2:] != (SR_OUTPUT_SIZE, SR_OUTPUT_SIZE):
            raise RuntimeError(f"SR operator produced unexpected shape {tuple(output.shape)}")
        return output


class InpaintingOperator(FixedOperator):
    def __init__(
        self,
        state_root: Path,
        task: str,
        image_index: int,
        device: str | torch.device = "cpu",
    ) -> None:
        self.task = task
        self.device = _as_device(device)
        path = state_root / task / "operator_state" / "mask" / f"{image_index:05d}.pt"
        mask = _load_tensor(path, device="cpu").float()
        if mask.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            mask = F.interpolate(mask, size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest")
        self.mask = mask.to(self.device)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return x.to(self.device) * self.mask

    def At(self, y: torch.Tensor) -> torch.Tensor:
        return y.to(self.device) * self.mask


class BlurOperator(FixedOperator):
    def __init__(self, state_root: Path, task: str, device: str | torch.device = "cpu") -> None:
        self.task = task
        self.device = _as_device(device)
        kernel = _load_tensor(state_root / task / "operator_state" / "kernel.pt", device="cpu").float()
        self.kernel = kernel.reshape(1, 1, kernel.shape[-2], kernel.shape[-1]).to(self.device)
        self.pad = kernel.shape[-1] // 2

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        x = x.to(self.device)
        weight = self.kernel.repeat(x.shape[1], 1, 1, 1)
        x_pad = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        return F.conv2d(x_pad, weight, groups=x.shape[1])


class NonlinearDeblurOperator(FixedOperator):
    task = "nonlinear_deblur"

    def __init__(
        self,
        state_root: Path,
        image_index: int,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = _as_device(device)
        self.compute_device = _least_used_cuda_device(self.device)
        self.inner = _NonlinearBlurFixed(state_root, image_index, self.compute_device)

    def forward(self, x: torch.Tensor, skip_clamp: bool = False, **kwargs: Any) -> torch.Tensor:
        output_device = x.device
        x = x.to(self.compute_device)
        if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"fixed nonlinear-deblur benchmark expects 768x768 input, got {tuple(x.shape[-2:])}"
            )
        return self.inner(x, skip_clamp=skip_clamp).to(output_device)


class PhaseRetrievalOperator(FixedOperator):
    task = "phase_retrieval"

    def __init__(self, state_root: Path, device: str | torch.device = "cpu") -> None:
        self.device = _as_device(device)
        self.pad = PHASE_PAD

    @staticmethod
    def fft2_m(x: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(x):
            x = x.to(torch.complex64)
        x = torch.fft.ifftshift(x, dim=(-2, -1))
        x = torch.fft.fft2(x, dim=(-2, -1), norm="ortho")
        return torch.fft.fftshift(x, dim=(-2, -1))

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        x = x.to(self.device)
        if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"fixed phase-retrieval benchmark expects {IMAGE_SIZE}x{IMAGE_SIZE} input, "
                f"got {tuple(x.shape[-2:])}"
            )
        x01 = x * 0.5 + 0.5
        return self.fft2_m(
            F.pad(x01, (self.pad, self.pad, self.pad, self.pad))
        ).abs()


class JPEGOperator(FixedOperator):
    task = "jpeg_restoration"

    def __init__(self, state_root: Path, device: str | torch.device = "cpu", qf: int = 10) -> None:
        from _vendor.guided_diffusion.jpeg_torch import jpeg_decode, jpeg_encode

        self.device = _as_device(device)
        self.qf = qf
        self.jpeg_decode = jpeg_decode
        self.jpeg_encode = jpeg_encode

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        x = x.to(self.device)
        return self.jpeg_decode(self.jpeg_encode(x, self.qf), self.qf).clamp(-1, 1)


class HDROperator(FixedOperator):
    task = "hdr_restoration"

    def __init__(self, state_root: Path, device: str | torch.device = "cpu") -> None:
        self.device = _as_device(device)
        self.scale = 0.5

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return torch.clamp(x.to(self.device) / self.scale, -1, 1)


class CompressedSensingOperator(FixedOperator):
    task = "compressed_sensing"

    def __init__(self, state_root: Path, device: str | torch.device = "cpu") -> None:
        self.device = _as_device(device)
        state_path = state_root / "compressed_sensing" / "operator_state" / "fourier_mask.pt"
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(state_path, map_location="cpu")
        if not isinstance(state, dict) or state.get("protocol") != CS_PROTOCOL:
            raise TypeError(f"invalid fixed partial-Fourier state: {state_path}")
        self.mask = state["mask"].to(torch.bool)
        self.sampled_indices = state["sampled_indices"].to(self.device, dtype=torch.int64)
        if tuple(self.mask.shape) != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"invalid Fourier mask shape {tuple(self.mask.shape)}")
        if self.sampled_indices.numel() != CS_SAMPLE_COUNT:
            raise ValueError(f"invalid Fourier sample count {self.sampled_indices.numel()}")
        self.protocol = CS_PROTOCOL

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        x = x.to(self.device).float()
        if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"compressed sensing expects 768x768 input, got {tuple(x.shape)}")
        spectrum = torch.fft.fft2(x, norm="ortho").flatten(-2)
        return spectrum.index_select(-1, self.sampled_indices)

    def At(self, y: torch.Tensor) -> torch.Tensor:
        y = y.to(self.device, dtype=torch.complex64)
        if y.shape[-2:] != (3, CS_SAMPLE_COUNT):
            raise ValueError(f"compressed sensing adjoint expects [...,3,{CS_SAMPLE_COUNT}], got {tuple(y.shape)}")
        spectrum = torch.zeros(
            *y.shape[:-1],
            IMAGE_SIZE * IMAGE_SIZE,
            dtype=torch.complex64,
            device=self.device,
        )
        spectrum.index_copy_(-1, self.sampled_indices, y)
        spectrum = spectrum.reshape(*y.shape[:-1], IMAGE_SIZE, IMAGE_SIZE)
        return torch.fft.ifft2(spectrum, norm="ortho").real

    def A_pinv(self, y: torch.Tensor) -> torch.Tensor:
        return self.At(y)

    def project(self, x: torch.Tensor, measurement: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device).float()
        measurement = measurement.to(self.device, dtype=torch.complex64)
        spectrum = torch.fft.fft2(x, norm="ortho").flatten(-2).clone()
        spectrum.index_copy_(-1, self.sampled_indices, measurement)
        spectrum = spectrum.reshape(*x.shape[:-2], IMAGE_SIZE, IMAGE_SIZE)
        return torch.fft.ifft2(spectrum, norm="ortho").real


class ColorizationOperator(FixedOperator):
    task = "colorization"

    def __init__(self, state_root: Path, device: str | torch.device = "cpu") -> None:
        self.device = _as_device(device)
        weight = _load_tensor(state_root / "colorization" / "operator_state" / "weight.pt", device="cpu")
        self.weight = weight.float().reshape(1, 3, 1, 1).to(self.device)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return (x.to(self.device) * self.weight).sum(dim=1, keepdim=True)

    def At(self, y: torch.Tensor) -> torch.Tensor:
        return y.to(self.device) * self.weight


def load_fixed_operator(
    task: str,
    *,
    dataset: str = DEFAULT_DATASET,
    index: int | None = None,
    image_name: str | None = None,
    image_stem: str | None = None,
    degraded_root: str | Path = DEFAULT_DEGRADED_ROOT,
    state_root: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> FixedOperator:
    """Load the fixed operator used to generate a measurement.

    `index`, `image_name`, or `image_stem` is required for per-image operators:
    random/box inpainting and nonlinear deblur.  It is also accepted for all
    tasks so callers can use a uniform signature.
    """
    task = canonical_task(task)
    degraded_root = Path(degraded_root)
    state_root = Path(state_root) if state_root is not None else degraded_root / "operator_state_source"

    record: ManifestRecord | None = None
    if index is not None or image_name is not None or image_stem is not None:
        record = resolve_record(
            task,
            dataset=dataset,
            index=index,
            image_name=image_name,
            image_stem=image_stem,
            degraded_root=degraded_root,
        )

    if task == "super_resolution":
        return SuperResolutionOperator(state_root, device=device)
    if task in {"random_inpainting", "box_inpainting"}:
        if record is None:
            raise ValueError(f"{task} requires index, image_name, or image_stem")
        return InpaintingOperator(state_root, task, record.local_index, device=device)
    if task in {"motion_deblur", "gaussian_deblur"}:
        return BlurOperator(state_root, task, device=device)
    if task == "nonlinear_deblur":
        if record is None:
            raise ValueError("nonlinear_deblur requires index, image_name, or image_stem")
        return NonlinearDeblurOperator(state_root, record.local_index, device=device)
    if task == "phase_retrieval":
        return PhaseRetrievalOperator(state_root, device=device)
    if task == "jpeg_restoration":
        return JPEGOperator(state_root, device=device)
    if task == "hdr_restoration":
        return HDROperator(state_root, device=device)
    if task == "compressed_sensing":
        return CompressedSensingOperator(state_root, device=device)
    if task == "colorization":
        return ColorizationOperator(state_root, device=device)
    raise KeyError(task)


def load_operator_and_measurement(
    task: str,
    *,
    dataset: str = DEFAULT_DATASET,
    index: int | None = None,
    image_name: str | None = None,
    image_stem: str | None = None,
    degraded_root: str | Path = DEFAULT_DEGRADED_ROOT,
    state_root: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[FixedOperator, torch.Tensor, ManifestRecord]:
    record = resolve_record(
        task,
        dataset=dataset,
        index=index,
        image_name=image_name,
        image_stem=image_stem,
        degraded_root=degraded_root,
    )
    op = load_fixed_operator(
        task,
        dataset=dataset,
        index=record.local_index,
        degraded_root=degraded_root,
        state_root=state_root,
        device=device,
    )
    y = _load_tensor(record.degraded_pt, device=device)
    y = y.to(torch.complex64) if y.is_complex() else y.float()
    return op, y, record
