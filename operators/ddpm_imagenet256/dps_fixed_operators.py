"""Fixed DPS degradation operators backed by v2 operator_state.

These operators reconstruct the exact A used to generate the fixed DPS v2
measurements. Per-image stochastic state, such as masks and nonlinear blur
kernels, is loaded from disk and never resampled here.
"""

from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import yaml

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

PROJECT_ROOT = Path(__file__).resolve().parent
BKSE_ROOT = PROJECT_ROOT / "bkse"
for _path in (PROJECT_ROOT, BKSE_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from util.resizer import Resizer
from util.img_utils import fft2_m
from guided_diffusion.jpeg_torch import jpeg_encode, jpeg_decode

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

NOISY_TASKS = {
    "super_resolution",
    "random_inpainting",
    "box_inpainting",
    "motion_deblur",
    "gaussian_deblur",
    "nonlinear_deblur",
    "phase_retrieval",
}


def _as_root(root):
    return Path(root).expanduser().resolve()


def _image_id(image_id):
    if isinstance(image_id, int):
        return f"{image_id:05d}"
    return str(image_id)


def _torch_load(path, map_location="cpu"):
    try:
        return torch.load(str(path), map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def _prefer_bkse_imports():
    # BKSE uses absolute imports such as `models.*` and `utils.*`, which
    # collide with iMeanFlow packages in the same Python process. Remove only
    # already-loaded top-level packages that point outside BKSE, then place the
    # BKSE root first for the duration of BKSE model loading.
    for _path in (PROJECT_ROOT, BKSE_ROOT):
        if str(_path) in sys.path:
            sys.path.remove(str(_path))
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(BKSE_ROOT))
    for package in ("models", "utils", "data", "options"):
        module = sys.modules.get(package)
        module_file = getattr(module, "__file__", "") if module is not None else ""
        module_file = module_file or ""
        if module is not None and str(BKSE_ROOT) not in module_file:
            for name in list(sys.modules):
                if name == package or name.startswith(package + "."):
                    del sys.modules[name]


def _load_tensor(path, device="cpu"):
    return _torch_load(path, map_location=device)


def tensor_path(root, task, kind, image_id):
    root = _as_root(root)
    image_id = _image_id(image_id)
    if task == "clean":
        return root / "clean" / f"{image_id}.pt"
    return root / task / kind / f"{image_id}.pt"


def load_clean(root, image_id, device="cpu"):
    return _load_tensor(tensor_path(root, "clean", "", image_id), device=device)


def load_clean_degraded(root, task, image_id, device="cpu"):
    return _load_tensor(tensor_path(root, task, "clean_degraded", image_id), device=device)


def load_degraded(root, task, image_id, device="cpu"):
    return _load_tensor(tensor_path(root, task, "degraded", image_id), device=device)


def load_noise(root, task, image_id, device="cpu"):
    return _load_tensor(tensor_path(root, task, "noise", image_id), device=device)


class SuperResolutionFixed:
    def __init__(self, root, device="cpu"):
        self.root = _as_root(root)
        self.device = torch.device(device)
        self.down_sample = Resizer((1, 3, 256, 256), 1 / 4).to(self.device)
        state = _load_tensor(self.root / "super_resolution" / "operator_state" / "resizer_state.pt", device=self.device)
        self.down_sample.load_state_dict(state)
        self.down_sample.eval()

    def forward(self, x):
        return self.down_sample(x.to(self.device))

    __call__ = forward


class InpaintingFixed:
    def __init__(self, root, task, image_id, device="cpu"):
        self.root = _as_root(root)
        self.task = task
        self.image_id = _image_id(image_id)
        self.device = torch.device(device)
        path = self.root / task / "operator_state" / "mask" / f"{self.image_id}.pt"
        self.mask = _load_tensor(path, device=self.device)

    def forward(self, x):
        return x.to(self.device) * self.mask

    __call__ = forward


class BlurFixed:
    def __init__(self, root, task, device="cpu"):
        self.root = _as_root(root)
        self.task = task
        self.device = torch.device(device)
        kernel = _load_tensor(self.root / task / "operator_state" / "kernel.pt", device=self.device).float()
        self.kernel = kernel.reshape(1, 1, kernel.shape[-2], kernel.shape[-1])
        self.pad = kernel.shape[-1] // 2

    def forward(self, x):
        x = x.to(self.device)
        weight = self.kernel.repeat(x.shape[1], 1, 1, 1)
        x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        return F.conv2d(x, weight, stride=1, padding=0, groups=x.shape[1])

    __call__ = forward


class PhaseRetrievalFixed:
    def __init__(self, root, device="cpu"):
        self.root = _as_root(root)
        self.device = torch.device(device)
        self.pad = 64

    def forward(self, x):
        x = x.to(self.device)
        padded = F.pad(x, (self.pad, self.pad, self.pad, self.pad))
        return fft2_m(padded).abs()

    __call__ = forward


class JPEGFixed:
    def __init__(self, root, device="cpu"):
        self.root = _as_root(root)
        self.device = torch.device(device)
        self.qf = 10

    def forward(self, x):
        x = x.to(self.device)
        return jpeg_decode(jpeg_encode(x, self.qf), self.qf)

    __call__ = forward


class HDRFixed:
    def __init__(self, root, device="cpu"):
        self.root = _as_root(root)
        self.device = torch.device(device)

    def forward(self, x):
        return torch.clip(x.to(self.device) / 0.5, -1, 1)

    __call__ = forward


class CompressedSensingFixed:
    def __init__(self, root, device="cpu"):
        self.root = _as_root(root)
        self.device = torch.device(device)
        self.channels = 3
        self.img_dim = 256
        self.divisor = 4
        path = self.root / "compressed_sensing" / "operator_state" / "perm.pt"
        self.perm = _load_tensor(path, device=self.device).long()

    def fwht(self, vec):
        a = vec.reshape(vec.shape[0], self.channels, self.img_dim**2)
        h = 1
        while h < self.img_dim**2:
            a = a.reshape(vec.shape[0], self.channels, -1, h * 2)
            b = a.clone()
            a[:, :, :, :h] = b[:, :, :, :h] + b[:, :, :, h : 2 * h]
            a[:, :, :, h : 2 * h] = b[:, :, :, :h] - b[:, :, :, h : 2 * h]
            h *= 2
        a = a.reshape(vec.shape[0], self.channels, self.img_dim**2) / self.img_dim
        return a

    def forward(self, x):
        x = x.to(self.device)
        temp = self.fwht(x.clone())
        temp = temp[:, :, self.perm].permute(0, 2, 1).reshape(x.shape[0], -1)
        keep = self.channels * self.img_dim**2 // self.divisor
        return temp[:, :keep]

    __call__ = forward


class ColorizationFixed:
    def __init__(self, root, device="cpu"):
        self.root = _as_root(root)
        self.device = torch.device(device)
        path = self.root / "colorization" / "operator_state" / "weight.pt"
        self.weight = _load_tensor(path, device=self.device).float().reshape(1, 3, 1, 1)

    def forward(self, x):
        x = x.to(self.device)
        return (x * self.weight).sum(dim=1, keepdim=True)

    __call__ = forward


class NonlinearBlurFixed:
    _model_cache = {}

    def __init__(self, root, image_id, device="cpu"):
        self.root = _as_root(root)
        self.image_id = _image_id(image_id)
        self.device = torch.device(device)
        self.blur_model = self._load_model(self.device)
        kernel_path = self.root / "nonlinear_deblur" / "operator_state" / "random_kernel" / f"{self.image_id}.pt"
        self.random_kernel = _load_tensor(kernel_path, device=self.device).float()

    @classmethod
    def _load_model(cls, device):
        key = str(device)
        if key in cls._model_cache:
            return cls._model_cache[key]
        _prefer_bkse_imports()
        from bkse.models.kernel_encoding.kernel_wizard import KernelWizard

        opt_path = PROJECT_ROOT / "bkse" / "options" / "generate_blur" / "default.yml"
        model_path = PROJECT_ROOT / "bkse" / "experiments" / "pretrained" / "GOPRO_wVAE.pth"
        with opt_path.open("r", encoding="utf-8") as f:
            opt = yaml.safe_load(f)["KernelWizard"]
        opt["pretrained"] = str(model_path)
        model = KernelWizard(opt)
        model.eval()
        state = _torch_load(model_path, map_location=device)
        model.load_state_dict(state)
        model = model.to(device)
        for param in model.parameters():
            param.requires_grad = False
        cls._model_cache[key] = model
        return model

    def forward(self, x, skip_clamp=False):
        x = x.to(self.device)
        x01 = (x + 1.0) / 2.0
        out = self.blur_model.adaptKernel(x01, kernel=self.random_kernel)
        out = out * 2.0 - 1.0
        if not skip_clamp:
            out = out.clamp(-1, 1)
        return out

    __call__ = forward


def get_fixed_operator(root, task, image_id=None, device="cpu"):
    if task == "super_resolution":
        return SuperResolutionFixed(root, device=device)
    if task in {"random_inpainting", "box_inpainting"}:
        if image_id is None:
            raise ValueError(f"{task} requires image_id")
        return InpaintingFixed(root, task, image_id, device=device)
    if task in {"motion_deblur", "gaussian_deblur"}:
        return BlurFixed(root, task, device=device)
    if task == "nonlinear_deblur":
        if image_id is None:
            raise ValueError("nonlinear_deblur requires image_id")
        return NonlinearBlurFixed(root, image_id, device=device)
    if task == "phase_retrieval":
        return PhaseRetrievalFixed(root, device=device)
    if task == "jpeg_restoration":
        return JPEGFixed(root, device=device)
    if task == "hdr_restoration":
        return HDRFixed(root, device=device)
    if task == "compressed_sensing":
        return CompressedSensingFixed(root, device=device)
    if task == "colorization":
        return ColorizationFixed(root, device=device)
    raise KeyError(f"unknown fixed DPS task: {task}")
