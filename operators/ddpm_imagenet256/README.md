# Fixed DDPM Degradation Operators

This directory contains the degradation-operator source used by the formal
pixel-space DDPM / ImageNet-256 experiments for ten tasks:

1. box inpainting;
2. random inpainting;
3. 4x super-resolution;
4. compressed sensing;
5. Gaussian deblurring;
6. motion deblurring;
7. nonlinear deblurring;
8. JPEG restoration;
9. HDR reconstruction;
10. colorization.

The shared implementation is `dps_fixed_operators.py`. It reconstructs each
operator from an immutable `operator_state` tree and never resamples a saved
mask, kernel, permutation, or BKSE latent. `TASK_INDEX.json` maps the ten
requested tasks to their classes, configuration snapshots, and fixed states.

The original shared source is monolithic and also contains a phase-retrieval
class. Phase retrieval is not part of the ten-task index in this package.

## Frozen operator settings

- Box and random inpainting use one permanently saved mask per image.
- Super-resolution uses a 4x cubic antialiased Resizer and maps 256x256 images
  to 64x64 measurements.
- Compressed sensing uses normalized Walsh-Hadamard measurements, sampling
  ratio 0.25, and a fixed CUDA permutation generated with seed 42.
- Gaussian deblurring uses a saved 61x61 Gaussian kernel with intensity 3.0,
  reflect padding, and depthwise RGB convolution.
- Motion deblurring uses a saved 61x61 motion kernel with intensity 0.5,
  reflect padding, and depthwise RGB convolution.
- Nonlinear deblurring uses BKSE with one saved `[1, 512, 2, 2]` kernel latent
  per image and latent scale 1.2.
- JPEG restoration uses a full JPEG round trip at quality factor 10.
- HDR reconstruction uses `clip(x / 0.5, -1, 1)`.
- Colorization uses RGB weights `[0.3333, 0.3334, 0.3333]`.

The operators in this package define the clean forward map `A(x)`. Any
experiment-side observation-noise protocol is handled by the corresponding
runner rather than by these operator classes.

## Generate all fixed states and measurements

From the repository root, run:

```bash
IMAGENET_ROOT="your path/ImageNet" \
OUTPUT_ROOT="your path/generated_ddpm_operator_data" \
BKSE_CHECKPOINT="your path/GOPRO_wVAE.pth" \
DEVICE="cuda:0" \
bash operators/GENERATE_ALL.sh ddpm
```

`IMAGENET_ROOT` must contain the files addressed by
`datasets/imagenet256/imagenet1000_manifest.json`, under
`val/<WNID>/<filename>`. The launcher verifies every source-image SHA-256
against that fixed 1,000-image manifest.

The command creates:

```text
OUTPUT_ROOT/
  clean/<image_id>.pt
  <task>/clean_degraded/<image_id>.pt
  <task>/degraded/<image_id>.pt
  <task>/operator_state/...
  metadata/operator_manifest.json
  metadata/generation_meta.json
  metadata/tensor_manifest_00000_01000.json
```

Both measurement directories store the deterministic noiseless value `A(x)`.
The formal DDPM runners add the fixed `sigma=0.005` measurement noise at
evaluation time; the noise is deliberately not baked into this state tree.

The compressed-sensing permutation was defined with CUDA
`torch.randperm(seed=42)`, so the formal generator requires a CUDA device.
`OUTPUT_ROOT` must be new and empty. The command finishes only after checking
all ten tasks for 1,000 tensors, fixed-state counts, expected tensor shapes,
and NaN/Inf.

For a bounded generation check, invoke the benchmark-specific launcher with
`START` and `END`:

```bash
IMAGENET_ROOT="your path/ImageNet" \
OUTPUT_ROOT="your path/ddpm_operator_check" \
BKSE_CHECKPOINT="your path/GOPRO_wVAE.pth" \
DEVICE="cuda:0" START=0 END=2 \
bash operators/ddpm_imagenet256/GENERATE_ALL.sh
```

## Included dependencies

- `util`: exact Resizer and Fourier helper sources expected by the shared
  module;
- `guided_diffusion`: exact differentiable JPEG codec sources;
- `motionblur`: the motion-kernel helper imported by `util/img_utils.py`;
- `bkse`: BKSE network source and YAML options required by nonlinear blur;
- `extend_dps_fixed_degradations_v2_extra_tasks.py`: the source used to add
  fixed compressed-sensing and colorization measurements to the v2 data tree.

## Excluded assets

This is a source-only package. It intentionally excludes:

- `.pt` operator states and per-image masks or kernel latents;
- the 1000 clean and degraded ImageNet tensors;
- visualization images;
- DDPM model weights;
- the pretrained BKSE checkpoint.

Generate the immutable fixed-state/data root with the command above and retain
it unchanged across methods. File-level SHA-256 digests are recorded in
`COPY_MANIFEST_SHA256.txt`; source provenance is recorded in
`SOURCE_LOCK.json`. When a source file required path anonymization, the lock
records both the original formal-source digest and the packaged anonymous-copy
digest.
