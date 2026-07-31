# DPF: Direct Posterior Flow for Image Inverse problems

This repository contains the source code and reproducibility metadata for DPF
on ten inverse problems. It includes two experimental settings:

- a pixel-space DDPM on ImageNet-256;
- SD3.5-Medium on FFHQ-768.

## External Model Weights

Model weights are not redistributed in this source package. Use the following
upstream checkpoints:

- DDPM / ImageNet-256: OpenAI unconditional ADM from
  [guided-diffusion](https://github.com/openai/guided-diffusion), specifically
  [256x256_diffusion_uncond.pt](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt).
  This matches the packaged `class_cond: False` ImageNet-256 configuration and
  may be stored locally as `checkpoints/imagenet256.pt`, matching the DAPS
  naming convention. It is not the Ho and Salimans classifier-free guidance
  checkpoint. DAPS reference links: [repository](https://github.com/zhangbingliang2019/DAPS)
  and [checkpoint folder](https://drive.google.com/drive/folders/1jElnRoFv7b31fG0v6pTSQkelbSX3xGZh).
- SD3.5-Medium / FFHQ-768: [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)
  on Hugging Face. The full file tree is available
  [here](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/tree/main).
  This is a gated model; log in to Hugging Face and accept the Stability AI
  license before downloading or loading it.

## Project Layout

```text
.
|-- implementations/
|   |-- ddpm_imagenet256/
|   `-- sd35_medium_ffhq768/
|-- operators/
|   |-- ddpm_imagenet256/
|   `-- sd35_medium_ffhq768/
|-- datasets/
|   |-- imagenet256/
|   `-- ffhq768/
|-- environments/
|   |-- ddpm_imagenet256/
|   `-- sd35_medium_ffhq768/
|-- metrics/
|   |-- ddpm_imagenet256/
|   `-- sd35_ffhq768/
|-- docs/
|   |-- ANONYMITY_AUDIT.md
|   |-- REPRODUCIBILITY.md
|   `-- TASKS.md
|-- requirements.txt
|-- environment.yml
|-- verify_release.py
`-- MANIFEST_SHA256.txt
```

## Included Tasks

| Category | Task |
|---|---|
| Linear | Box inpainting |
| Linear | Random inpainting |
| Linear | Super-resolution |
| Linear | Compressed sensing |
| Linear | Gaussian deblurring |
| Linear | Motion deblurring |
| Nonlinear | Nonlinear deblurring |
| Nonlinear | JPEG restoration |
| Nonlinear | HDR reconstruction |
| Nonlinear | Colorization |

## Algorithm Organization

Both implementations follow the paper's Algorithm 1:

1. construct a task-specific observation anchor;
2. initialize the bridge state consistently;
3. compute the prior clean estimate at each native noise/flow level;
4. obtain a covariance-aware posterior correction with a matrix-free solver;
5. apply denoiser-aware TransportLS;
6. use adaptive corrected-endpoint extrapolation;
7. perform the bridge-exact transition to the next level;
8. return the direct state at `t=0`.

The released DDPM configuration uses 12 outer noise levels, and the released
SD3.5-Medium configuration uses 10 outer flow levels.

## Getting Started

1. Select an implementation under `implementations/`.
2. Recreate the corresponding environment from `environments/`. The root
   `requirements.txt` and `environment.yml` select SD3.5-Medium by default;
   the DDPM-specific files live under `environments/ddpm_imagenet256/`.
3. Prepare the exact evaluation subset using `datasets/`.
4. Generate the frozen operator states and measurements with
   `bash operators/GENERATE_ALL.sh ddpm` or
   `bash operators/GENERATE_ALL.sh sd35`.
5. Replace each `your path` placeholder with a local path.
6. Open the selected task's `code/FROZEN_CONFIG.json` and README.
7. Run `code/RUN_FULL.sh` from that task directory, supplying any shard
   arguments or confirmation variable documented in its README.
8. Evaluate the formal outputs with the matching manifest-driven evaluator
   under `metrics/ddpm_imagenet256/` or `metrics/sd35_ffhq768/`.

Detailed setup and asset expectations are documented in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). A complete task-to-code
map is available in [`docs/TASKS.md`](docs/TASKS.md). The exact
operator-generation inputs and output layouts are documented in
[`operators/OPERATOR_STATE_GENERATION.md`](operators/OPERATOR_STATE_GENERATION.md).
