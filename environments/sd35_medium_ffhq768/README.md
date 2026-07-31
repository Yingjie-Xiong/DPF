# SD3.5-Medium Experiment Environment

This document records the environment used for the SD3.5-Medium experiments.
The values below were queried directly from the experiment server and
cross-checked against the interpreter specified by the formal experiment
contract, preflight reports, launch scripts, and run logs.

Create the pinned environment from the repository root with:

```bash
conda env create \
  -f environments/sd35_medium_ffhq768/environment.yml
```

The root `environment.yml` and `requirements.txt` are equivalent convenience
copies of this SD3.5-Medium profile.

## Hardware

| Component | Configuration |
|---|---|
| GPU | 4 x NVIDIA GeForce RTX 4090 (24 GB class) |
| GPU compute capability | 8.9 |
| CPU | AMD EPYC 7Y43, 2 sockets, 48 cores per socket, 2 threads per core |
| Logical CPU count | 192 |
| System memory | approximately 503.7 GiB |
| Swap | approximately 2 GiB |

## Operating System and Toolchain

| Component | Version |
|---|---|
| Operating system | Ubuntu 18.04.6 LTS |
| Kernel | Linux 5.15.0-113-generic, x86_64 |
| glibc | 2.27 |
| GCC | 7.5.0 |
| Python | 3.9.13 |
| pip | 26.0.1 |
| conda | 22.9.0 |
| NVIDIA driver | 550.54.14 |
| CUDA compatibility reported by `nvidia-smi` | 12.4 |
| CUDA version used to build PyTorch | 12.1 |
| cuDNN reported by PyTorch | 9.1.0 |

The standalone CUDA compiler (`nvcc`) was not installed on `PATH`. Therefore,
CUDA 12.4 above denotes the maximum CUDA compatibility reported by the
installed NVIDIA driver, while CUDA 12.1 is the runtime/build version relevant
to the PyTorch binaries used by the experiments.

## Model and Runtime Packages

| Package | Version |
|---|---|
| PyTorch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| diffusers | 0.36.0 |
| transformers | 4.57.6 |
| accelerate | 1.10.1 |
| safetensors | 0.7.0 |
| huggingface-hub | 0.36.2 |
| tokenizers | 0.22.2 |
| sentencepiece | 0.2.1 |
| protobuf | 4.25.9 |

## Numerical, Imaging, and Metric Packages

| Package | Version |
|---|---|
| NumPy | 1.24.4 |
| SciPy | 1.9.1 |
| Pillow | 9.2.0 |
| scikit-image | 0.24.0 |
| OpenCV (`opencv-python`) | 4.11.0 |
| Matplotlib | 3.9.4 |
| PyYAML | 6.0.3 |
| OmegaConf | 2.3.0 |
| hydra-core | 1.3.2 |
| Kornia | 0.7.3 |
| PIQ | 0.8.0 |
| LPIPS | 0.1.4 |
| torch-fidelity | 0.4.0 |
| tqdm | 4.67.3 |

The runtime did not contain `xformers`, `bitsandbytes`, `peft`, `einops`,
`pytorch-lightning`, `torchmetrics`, or `clean-fid`. The frozen implementation
does not depend on these optional packages.

## Runtime Identification

The formal experiment contract, preflight reports, task launchers, and metric
launcher all specify the same Python 3.9 runtime. A direct probe of that
interpreter confirmed CUDA availability and visibility of all four GPUs.
This is the environment used for SD3.5-Medium model loading, restoration, and
metric computation.

## Reproducibility Notes

- Use PyTorch CUDA 12.1 binaries with an NVIDIA driver compatible with CUDA
  12.1 or newer.
- Keep `diffusers`, `transformers`, `accelerate`, `safetensors`, and the
  Hugging Face support packages fixed because they define SD3.5-Medium model
  loading and scheduler behavior.
- Keep image and metric package versions fixed, especially NumPy, Pillow,
  scikit-image, PIQ, LPIPS, and torch-fidelity.
- Hardware-dependent floating-point differences may remain across GPU models,
  CUDA kernels, and cuDNN implementations even when random seeds are fixed.
