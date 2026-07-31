# Reproducibility Guide

## External Assets

This source package expects the following external assets:

1. the selected ImageNet or FFHQ source images;
2. the corresponding generative-model checkpoint;
3. frozen task states such as masks, kernels, Fourier indices, or BKSE
   latents;
4. the pretrained BKSE checkpoint for nonlinear deblurring;
5. an output directory with sufficient storage.

No observation or operator state should be resampled during evaluation.
The DDPM implementation does not require a separate DMPlug/DAPS source tree:
the evaluator, ImageNet-256 DDPM network definition, model adapter, model
configuration, and matrix-free utilities required by the task runners are
included under `implementations/ddpm_imagenet256/common/`. The external DDPM
asset is the pretrained checkpoint referenced by
`common/configs/model/imagenet256ddpm.yaml`.

Generative model checkpoints:

- DDPM / ImageNet-256 uses the OpenAI unconditional ADM checkpoint from
  [guided-diffusion](https://github.com/openai/guided-diffusion):
  [256x256_diffusion_uncond.pt](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt).
  The packaged configuration has `class_cond: False`; in DAPS-style layouts the
  same weights may be renamed to `checkpoints/imagenet256.pt`. This is not the
  Ho and Salimans classifier-free guidance checkpoint. For the DAPS naming
  convention, see the [DAPS repository](https://github.com/zhangbingliang2019/DAPS)
  and its [Google Drive checkpoint folder](https://drive.google.com/drive/folders/1jElnRoFv7b31fG0v6pTSQkelbSX3xGZh).
- SD3.5-Medium / FFHQ-768 uses
  [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium);
  the full Hugging Face file tree is
  [here](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/tree/main).
  This model is gated, so download and local loading require Hugging Face login
  and acceptance of the Stability AI license.

## Path Configuration

Machine-specific paths were replaced by `your path`. Search for that exact
literal and map each occurrence to the appropriate local resource. Most
launchers also expose environment-variable overrides.

Common path roles are:

- model checkpoint;
- clean dataset root;
- fixed degraded-measurement root;
- fixed operator source/state root;
- Python interpreter;
- result root.

Do not replace internal relative imports or the portable `/dev/null` device.

## Recommended Order

1. Recreate the environment under `environments/`. For the default SD3.5
   setup, run `conda env create -f environment.yml` from the repository root.
   The DDPM-specific pinned files are under
   `environments/ddpm_imagenet256/`.
2. Prepare and verify the exact image set under `datasets/`.
3. Generate the immutable states and measurements with
   `bash operators/GENERATE_ALL.sh ddpm` or
   `bash operators/GENERATE_ALL.sh sd35`, after setting the environment
   variables documented in `operators/README.md`.
4. Select a task under `implementations/`.
5. Inspect its README and `FROZEN_CONFIG.json`.
6. Run the operator validation utility when one is provided.
7. Run a small index range before launching a full evaluation.
8. Preserve the direct `t=0` tensor as the formal output.

The paper protocol uses the fixed 1,000-image manifest for each benchmark.
`paper_evaluation_images: 1000` in the frozen configurations records this
protocol; frozen configuration files intentionally contain no mutable job
state or development-run status.

## Formal Output

The formal method output is the direct decode/state at `t=0` specified by
Algorithm 1. Task-specific terminal projections, harmonization, overwrites,
and additional readouts are excluded from the paper-aligned code path.

PNG files may clamp to the display range and therefore are visualization
artifacts unless a task README explicitly states otherwise. Metrics should use
the formal tensor according to the corresponding experiment protocol.

## Evaluation

Both benchmark evaluators compute PSNR, SSIM, LPIPS, and FID; IS and KID are
disabled.

The DDPM evaluator under `metrics/ddpm_imagenet256/` uses saved float tensors
for paired metrics and formal PNGs for FID. It reconstructs exact ImageNet-256
references from the fixed 1,000-image manifest with `Resize(256)` and
`CenterCrop(256)`. Configure it through a copy of
`metrics/ddpm_imagenet256/example_manifest.json`.

The SD3.5 evaluator under `metrics/sd35_ffhq768/` expects exactly 1,000
integer-indexed RGB PNG files, uses native 768x768 resolution without crop or
resize, and validates pairing before evaluation. Configure it through a copy
of `metrics/sd35_ffhq768/example_manifest.json`.

## Integrity

Run:

```bash
python verify_release.py
```

Then verify external data with the loader in the corresponding dataset
directory. The top-level SHA-256 manifest covers every released file except
the manifest itself.
