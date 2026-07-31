# Degradation Operators

This directory contains the source implementations of the fixed forward
operators used by the two experimental settings.

- `ddpm_imagenet256`: 256x256 pixel-space operators and their required source
  dependencies.
- `sd35_medium_ffhq768`: 768x768 operators, fixed-operator index, generation
  program, and required source dependencies.

Per-image masks, blur kernels, compressed-sensing indices, BKSE kernel
latents, checkpoints, and generated measurements are not included. Their
expected form and frozen parameters are documented in each subdirectory.

## One-command generation

The release includes complete generation entry points for both benchmarks.
Run them from the repository root with a new, empty `OUTPUT_ROOT`.

DDPM / ImageNet-256:

```bash
IMAGENET_ROOT="your path/ImageNet" \
OUTPUT_ROOT="your path/generated_ddpm_operator_data" \
BKSE_CHECKPOINT="your path/GOPRO_wVAE.pth" \
DEVICE="cuda:0" \
bash operators/GENERATE_ALL.sh ddpm
```

SD3.5-Medium / FFHQ-768:

```bash
FFHQ768_ROOT="your path/FFHQ768" \
OUTPUT_ROOT="your path/generated_sd35_operator_data" \
BKSE_CHECKPOINT="your path/GOPRO_wVAE.pth" \
DEVICE="cuda:0" \
bash operators/GENERATE_ALL.sh sd35
```

Each command generates the fixed states and all ten task measurements, writes
generation metadata, and fails if the expected counts, tensor shapes, or
finite-value checks do not pass. See the benchmark-specific README for the
exact output layout and noise convention.
