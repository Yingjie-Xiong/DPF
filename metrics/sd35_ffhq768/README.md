# SD3.5-Medium / FFHQ-768 Metrics

This directory contains the fixed evaluator used by the formal SD3.5
benchmark. The source was copied from the experiment server and reduced to the
four metrics used by this release: PSNR, SSIM, LPIPS, and FID.

## Fixed Protocol

- Inputs are saved RGB PNG files decoded to float32 `[0,1]`.
- Images remain at native `768x768` resolution, without resizing or cropping.
- Reconstruction index `0000..0999` is paired with the lexicographically
  sorted fixed FFHQ-768 reference list.
- PSNR: `piq.psnr(data_range=1.0, reduction="none")`.
- SSIM: `piq.ssim(data_range=1.0, reduction="none")`.
- LPIPS: `piq.LPIPS(replace_pooling=True, reduction="none")`.
- FID: `torch_fidelity.calculate_metrics(isc=False, fid=True, kid=False)`.
- Input shuffling and deep recursive sample discovery are disabled.
- The metric RNG seed is 42.

The evaluator checks exact file counts, integer reconstruction indices, image
shapes, and optional seed-manifest pairing before computing metrics.

## Manifest

Copy `example_manifest.json` and replace every `your path` value. Each task
entry points to the directory containing its formal reconstructed PNG files.
The optional `seed_manifest` field may be added when exact source-image pairing
records are available.

## One Task

From the repository root:

```bash
python metrics/sd35_ffhq768/evaluate_sd35.py \
  --manifest "your path/experiment_manifest.json" \
  --task box_inpainting \
  --device cuda:0
```

Each task produces:

```text
metrics.json
metrics.md
per_image_metrics.csv
```

## Full Ten-Task Evaluation

The four-GPU launcher evaluates all ten tasks and then aggregates them:

```bash
bash metrics/sd35_ffhq768/RUN_ALL.sh \
  "your path/experiment_manifest.json"
```

Set `PYTHON` to choose a non-default interpreter. The aggregate command can
also be run independently:

```bash
python metrics/sd35_ffhq768/aggregate_results.py \
  --manifest "your path/experiment_manifest.json"
```

It writes `summary.csv`, `summary.json`, and `summary.md` under the manifest's
`output_dir`.

## Source Lock

`PROTOCOL_LOCK.json` records the SHA-256 hashes of the formal server sources
and the packaged four-metric evaluator. The paired metric definitions and FID
implementation are unchanged.
