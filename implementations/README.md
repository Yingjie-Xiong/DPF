# Implementations

This directory contains the two formal DPF implementations used in the paper.

## `ddpm_imagenet256`

- Backbone: pixel-space DDPM
- Dataset: ImageNet validation images at 256x256
- Native schedule: 12 DDPM noise levels
- Shared Algorithm 1 code: `common/paper_algorithm1.py`

## `sd35_medium_ffhq768`

- Backbone: SD3.5-Medium rectified flow
- Dataset: FFHQ at 768x768
- Native schedule: 10 finite flow levels
- Task solvers: each task's `code/sd35_dpf` package

Both implementations contain the same ten task directories:

```text
linear/
  box_inpainting/
  random_inpainting/
  super_resolution/
  compressed_sensing/
  gaussian_deblur/
  motion_deblur/
nonlinear/
  nonlinear_deblur/
  jpeg/
  hdr/
  colorization/
```

Every task directory exposes the same formal interface:

```text
code/
  README.md
  FROZEN_CONFIG.json
  RUN_FULL.sh
```

Task runners and optional diagnostics live beside that interface. Model
weights, datasets, measurements, and outputs are intentionally external.

The formal method name throughout the paper, frozen configurations, and
package namespaces is **Direct Posterior Flow (DPF)**.
