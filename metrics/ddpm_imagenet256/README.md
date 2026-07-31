# DDPM / ImageNet-256 Metrics

This directory contains the fixed evaluator for the pixel-space DDPM
ImageNet-256 benchmark. It preserves the metric definitions used on the
experiment server while exposing only the four metrics reported by this
release: PSNR, SSIM, LPIPS, and FID.

## Fixed Protocol

- The exact 1,000-image subset and order come from
  `datasets/imagenet256/imagenet1000_manifest.json`.
- Ground truth is loaded from the original ImageNet JPEG and transformed with
  `Resize(256)`, `CenterCrop(256)`, `ToTensor()`, and normalization to
  `[-1,1]`.
- Paired metrics use the saved float reconstruction tensors. Both reference
  and reconstruction are mapped by `(x + 1) / 2` and clipped to `[0,1]`.
- PSNR: `piq.psnr(data_range=1.0, reduction="none")`.
- SSIM: `piq.ssim(data_range=1.0, reduction="none")`.
- LPIPS: `piq.LPIPS(replace_pooling=True, reduction="none")`.
- FID: `torch_fidelity.calculate_metrics(isc=False, fid=True, kid=False)`.
- FID uses the formal reconstructed PNGs and reference PNGs generated from the
  exact transformed ImageNet tensors.
- Input shuffling and recursive sample discovery are disabled; the metric seed
  is 42.

IS and KID are intentionally disabled and are not written to any result table.

## Manifest

Copy `example_manifest.json` and replace every `your path` value. Each task
points to its formal reconstruction tensor and PNG directories. The default
tensor filename is `{image_id}.pt`; compressed sensing uses
`{image_id}_sample.pt`.

## One Task

From the repository root:

```bash
python metrics/ddpm_imagenet256/evaluate_ddpm.py \
  --manifest "your path/experiment_manifest.json" \
  --task box_inpainting \
  --device cuda:0
```

Each task produces `metrics.json`, `metrics.md`, and
`per_image_metrics.csv`.

## Full Ten-Task Evaluation

The three-GPU launcher evaluates all ten tasks and aggregates the results:

```bash
bash metrics/ddpm_imagenet256/RUN_ALL.sh \
  "your path/experiment_manifest.json"
```

The aggregate outputs are `summary.csv`, `summary.json`, and `summary.md`
under the manifest's `output_dir`.

## Source Lock

`PROTOCOL_LOCK.json` records hashes of the metric sources located on the
experiment server and of this portable four-metric implementation.
