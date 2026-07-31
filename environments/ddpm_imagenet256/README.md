# DDPM Experiment Environment

This document records the environment used for the pixel-space DDPM
experiments. The values below were queried directly from the experiment
server and cross-checked against the Python interpreter recorded by the
formal launch scripts and run logs.

Create the pinned environment from the repository root with:

```bash
conda env create \
  -f environments/ddpm_imagenet256/environment.yml
```

Alternatively, install
`environments/ddpm_imagenet256/requirements.txt` into a Python 3.9.23
environment.

## Hardware

| Component | Configuration |
|---|---|
| GPU | 3 x NVIDIA GeForce RTX 4090 (24 GB class) |
| GPU compute capability | 8.9 |
| CPU | AMD EPYC 7Y43, 2 sockets, 48 cores per socket, 2 threads per core |
| Logical CPU count | 192 |
| System memory | approximately 503.8 GiB |
| Swap | approximately 2 GiB |

## Operating System and Toolchain

| Component | Version |
|---|---|
| Operating system | Ubuntu 18.04.6 LTS |
| Kernel | Linux 5.15.0-113-generic, x86_64 |
| glibc | 2.27 |
| GCC | 7.5.0 |
| Python | 3.9.23 |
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

## Python Packages

| Package | Version |
|---|---|
| PyTorch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| diffusers | 0.36.0 |
| NumPy | 2.0.2 |
| SciPy | 1.13.1 |
| Pillow | 11.3.0 |
| scikit-image | 0.24.0 |
| OpenCV (`opencv-python`) | 4.13.0 |
| Matplotlib | 3.9.4 |
| PyYAML | 6.0.3 |
| OmegaConf | 2.3.0 |
| PIQ | 0.8.0 |
| LPIPS | 0.1.4 |
| torch-fidelity | 0.4.0 |
| tqdm | 4.67.3 |

`transformers`, `accelerate`, `hydra-core`, `einops`, `kornia`, and
`pytorch-lightning` were not installed in this DDPM runtime. They are not
required by the frozen pixel-space DDPM implementation.

## Runtime Identification

The server contained more than one Python installation. The system/base
installation did not contain PyTorch and was not the DDPM inference runtime.
Formal task launch scripts and their corresponding logs consistently invoked
the same dedicated Python 3.9 environment listed above. A direct probe of that
interpreter confirmed CUDA availability and visibility of all three GPUs.

## Reproducibility Notes

- Use PyTorch CUDA 12.1 binaries with an NVIDIA driver compatible with CUDA
  12.1 or newer.
- Keep image and metric package versions fixed, especially NumPy, Pillow,
  scikit-image, PIQ, LPIPS, and torch-fidelity.
- Hardware-dependent floating-point differences may remain across GPU models,
  CUDA kernels, and cuDNN implementations even when random seeds are fixed.
