# Experiment Environments

The two subdirectories record the hardware, operating system, CUDA runtime,
Python version, and package versions queried from the formal experiment
environments.

- `ddpm_imagenet256`: pixel-space DDPM runtime.
- `sd35_medium_ffhq768`: SD3.5-Medium runtime.

Each subdirectory includes a pinned `requirements.txt` and `environment.yml`.
The repository-root environment files select the SD3.5-Medium setting by
default because it has the larger dependency surface.

These records separate the CUDA compatibility reported by the NVIDIA driver
from the CUDA version used to build PyTorch.
