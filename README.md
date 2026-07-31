# DPF: Direct Posterior Flow for Image Inverse problems

This repository contains the source code and reproducibility metadata for DPF
on ten inverse problems. It includes two experimental settings:

- a pixel-space DDPM on ImageNet-256;
- SD3.5-Medium on FFHQ-768.

The release is source-only. Model checkpoints, datasets, fixed per-image
operator states, degraded measurements, and experiment outputs are not
redistributed.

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

Phase retrieval is outside the ten-task study and is not included.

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
SD3.5-Medium configuration uses 10 outer flow levels. These are outer
discretization counts, not neural-function-evaluation counts.

Task-specific terminal projections, overwrites, harmonization, and readouts are
not part of the formal output path.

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

## Integrity Check

Run the source-package audit from the repository root:

```bash
python verify_release.py
```

The script checks the project layout, task coverage, frozen configurations,
Python syntax, JSON syntax, excluded binary assets, cache files, and common
identity/path leaks. `MANIFEST_SHA256.txt` records the final file-level
SHA-256 digests.

## Anonymous Release

Machine-specific paths are represented by the literal placeholder
`your path`. No checkpoints, private credentials, server addresses, generated
results, or repository metadata are included. See
[`docs/ANONYMITY_AUDIT.md`](docs/ANONYMITY_AUDIT.md) for the release audit.
