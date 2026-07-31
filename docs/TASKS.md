# Task Index

Each row links the two paper-aligned implementations. The frozen configuration
for every task is named `FROZEN_CONFIG.json`.

| Task | Type | DDPM / ImageNet-256 | SD3.5-Medium / FFHQ-768 |
|---|---|---|---|
| Box inpainting | Linear | [`code`](../implementations/ddpm_imagenet256/linear/box_inpainting/code) | [`code`](../implementations/sd35_medium_ffhq768/linear/box_inpainting/code) |
| Random inpainting | Linear | [`code`](../implementations/ddpm_imagenet256/linear/random_inpainting/code) | [`code`](../implementations/sd35_medium_ffhq768/linear/random_inpainting/code) |
| Super-resolution | Linear | [`code`](../implementations/ddpm_imagenet256/linear/super_resolution/code) | [`code`](../implementations/sd35_medium_ffhq768/linear/super_resolution/code) |
| Compressed sensing | Linear | [`code`](../implementations/ddpm_imagenet256/linear/compressed_sensing/code) | [`code`](../implementations/sd35_medium_ffhq768/linear/compressed_sensing/code) |
| Gaussian deblurring | Linear | [`code`](../implementations/ddpm_imagenet256/linear/gaussian_deblur/code) | [`code`](../implementations/sd35_medium_ffhq768/linear/gaussian_deblur/code) |
| Motion deblurring | Linear | [`code`](../implementations/ddpm_imagenet256/linear/motion_deblur/code) | [`code`](../implementations/sd35_medium_ffhq768/linear/motion_deblur/code) |
| Nonlinear deblurring | Nonlinear | [`code`](../implementations/ddpm_imagenet256/nonlinear/nonlinear_deblur/code) | [`code`](../implementations/sd35_medium_ffhq768/nonlinear/nonlinear_deblur/code) |
| JPEG restoration | Nonlinear | [`code`](../implementations/ddpm_imagenet256/nonlinear/jpeg/code) | [`code`](../implementations/sd35_medium_ffhq768/nonlinear/jpeg/code) |
| HDR reconstruction | Nonlinear | [`code`](../implementations/ddpm_imagenet256/nonlinear/hdr/code) | [`code`](../implementations/sd35_medium_ffhq768/nonlinear/hdr/code) |
| Colorization | Nonlinear | [`code`](../implementations/ddpm_imagenet256/nonlinear/colorization/code) | [`code`](../implementations/sd35_medium_ffhq768/nonlinear/colorization/code) |

The operator definitions are indexed separately under `operators/`. Dataset
selection and preprocessing are under `datasets/`.
