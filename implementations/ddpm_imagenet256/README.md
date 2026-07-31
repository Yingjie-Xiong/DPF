# DPF with Pixel-Space DDPM on ImageNet-256

This directory is the paper-aligned implementation for the ten ImageNet-256
inverse problems.

## Shared Core

- `common/paper_algorithm1.py`: Algorithm 1 bridge, TransportLS, and adaptive
  corrected-endpoint extrapolation.
- `common/paper_protocol.py`: shared protocol constants and validation.
- `common/model.py` and `common/ddpm/`: the self-contained ImageNet-256 DDPM
  adapter and U-Net implementation.
- `common/eval.py`: paired PSNR, SSIM, and LPIPS evaluation used by the task
  runners.
- `common/matrix_free.py`: shared VJP and PCG utilities.
- `common/configs/model/imagenet256ddpm.yaml`: checkpoint/model architecture
  configuration.
- `common/SOURCE_PROVENANCE.md`: source snapshot hashes and the two documented
  release-only adaptations.
- `PAPER_ALGORITHM1_MIGRATION.md`: migration record for the formal code path.
- `PAPER_CODE_AUDIT.md`: implementation audit.

Each task contributes its forward operator, anchor construction, matrix-free
posterior action, and task-specific numerical settings. Every task has one
runner, one launcher, one README, and one `FROZEN_CONFIG.json`.

The formal output is the direct unmodified `t=0` tensor. Visualization PNGs
may clamp to `[-1, 1]`.

## Model Weights

Use the OpenAI unconditional ADM / guided-diffusion ImageNet-256 checkpoint:
[256x256_diffusion_uncond.pt](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt).
The architecture matches the packaged
`common/configs/model/imagenet256ddpm.yaml` configuration, including
`class_cond: False`. DAPS commonly stores these same weights as
`checkpoints/imagenet256.pt`; see the [DAPS repository](https://github.com/zhangbingliang2019/DAPS)
and [checkpoint folder](https://drive.google.com/drive/folders/1jElnRoFv7b31fG0v6pTSQkelbSX3xGZh).
This is not the Ho and Salimans classifier-free guidance checkpoint.

## Sampling-Budget Terminology

The frozen DDPM protocol uses **12 outer noise levels**. The value 12 denotes
the number of selected levels in the native additive-noise schedule; it is
not labeled or interpreted as a neural-function-evaluation count.

No external DMPlug/DAPS Python package is imported. Set the checkpoint path in
the packaged YAML and the data path exposed by each runner, then invoke the
task's `RUN_FULL.sh`.
