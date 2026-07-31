# Fixed SD3.5 Degradation Operators

This directory contains the degradation-operator code used by the formal
SD3.5-Medium / FFHQ-768 experiments for the following ten tasks:

1. box inpainting;
2. random inpainting;
3. 12x super-resolution;
4. compressed sensing;
5. Gaussian deblurring;
6. motion deblurring;
7. nonlinear deblurring;
8. JPEG restoration;
9. HDR reconstruction;
10. colorization.

The formal benchmark uses one shared implementation,
`fixed_sd35_operators.py`. `TASK_INDEX.json` maps each requested task to its
operator class and fixed state type. The original shared source is monolithic,
so it also contains the phase-retrieval class, but phase retrieval is not part
of the ten-task index in this package.

`generate_degraded_sd35_768.py` is the corresponding dataset-generation
program. The `_vendor` directory contains the exact resizer and JPEG codec
dependencies used by the shared operator. `third_party/bkse` contains the BKSE
network source required by nonlinear deblurring.

## Frozen operator settings

- Box and random inpainting load the permanently saved per-image masks and use
  nearest-neighbor resizing when a source mask is not already 768x768.
- Super-resolution uses `Resizer((1, 3, 768, 768), 1/12)` and produces 64x64
  observations.
- Compressed sensing uses 147456 global partial-Fourier samples per channel, a
  33x33 fully sampled center, conjugate-pair sampling, orthonormal FFTs, and
  mask seed 20260711.
- Gaussian and motion deblurring use reflect-padded depthwise convolution with
  the saved 61x61 kernel.
- Nonlinear deblurring uses full-image BKSE with one saved
  `[1, 512, 6, 6]` kernel latent per image, scale 1.2, and no tiling.
- JPEG restoration uses quality factor 10.
- HDR reconstruction uses `clip(x / 0.5, -1, 1)`.
- Colorization uses the permanently saved RGB channel weights.

## Generate all fixed states and measurements

From the repository root, run:

```bash
FFHQ768_ROOT="your path/FFHQ768" \
OUTPUT_ROOT="your path/generated_sd35_operator_data" \
BKSE_CHECKPOINT="your path/GOPRO_wVAE.pth" \
DEVICE="cuda:0" \
bash operators/GENERATE_ALL.sh sd35
```

`FFHQ768_ROOT` must be the prepared 1,000-image directory described under
`datasets/ffhq768/`. The launcher follows
`datasets/ffhq768/ffhq768_manifest.json` order and verifies every prepared PNG
against its recorded SHA-256. `OUTPUT_ROOT` must be new and empty. No separate
operator archive is required: this entry point reconstructs every fixed state
from the frozen parameters and packaged source.

The command creates:

```text
OUTPUT_ROOT/
  operator_state_source/<task>/operator_state/...
  operator_state_source/STATE_MANIFEST.json
  <task>/FFHQ768/degraded_pt/<image_stem>.pt
  <task>/FFHQ768/manifest.jsonl
  generation_metadata.json
  SHA256SUMS.txt
```

The ten `degraded_pt` trees contain the exact noiseless measurements consumed
by the formal runners. `operator_state_source` contains the matching masks,
kernels, partial-Fourier mask, color weights, and per-image BKSE latents. The
launcher verifies all counts, manifest lengths, representative tensor shapes,
fixed-state counts, and NaN/Inf before returning success.

For a bounded generation check:

```bash
FFHQ768_ROOT="your path/FFHQ768" \
OUTPUT_ROOT="your path/sd35_operator_check" \
BKSE_CHECKPOINT="your path/GOPRO_wVAE.pth" \
DEVICE="cuda:0" MAX_IMAGES=2 \
bash operators/sd35_medium_ffhq768/GENERATE_ALL.sh
```

## Integrity

The SHA-256 digest recorded by the formal experiment contract, before path
anonymization, is:

```text
c9d2e989f608c76b57ec2800c509e96cca85799ff4139f84f2359bb0bc328289
```

The packaged anonymous copy differs only in machine-specific path literals and
has SHA-256:

```text
1c0d5d574d294a922b114f63bc6aee0f03789a54d23e38677fe2cc4764a73913
```

`SOURCE_LOCK.json` records both values, and `COPY_MANIFEST_SHA256.txt` records
every local file in this directory.

## Excluded assets

This source-only package intentionally excludes:

- fixed `.pt` masks, kernels, Fourier indices, and per-image BKSE latents;
- the 1000 generated measurements and visualization images;
- SD3.5 model weights;
- the pretrained BKSE checkpoint.

Generate the fixed state and degraded-data roots with the command above, then
reuse them unchanged for every compared method.
