# Operator-state Generation

The anonymous release reconstructs the complete fixed operator-state and
measurement trees for both experimental benchmarks. The two commands below
cover the ten paper tasks and include post-generation integrity checks.

## DDPM / ImageNet-256

```bash
IMAGENET_ROOT="your path/ImageNet" \
OUTPUT_ROOT="your path/generated_ddpm_operator_data" \
BKSE_CHECKPOINT="your path/GOPRO_wVAE.pth" \
DEVICE="cuda:0" \
bash operators/GENERATE_ALL.sh ddpm
```

Inputs:

- the fixed ImageNet selection in
  `datasets/imagenet256/imagenet1000_manifest.json`;
- ImageNet files rooted at `IMAGENET_ROOT`;
- the external pretrained BKSE checkpoint.

Outputs:

- one clean tensor per image;
- one fixed mask or BKSE latent per image where required;
- global blur, resizer, compressed-sensing, and colorization states;
- noiseless `A(x)` under both `clean_degraded` and `degraded`;
- tensor-level and operator-level JSON metadata.

The formal DDPM runner deterministically adds `sigma=0.005` observation noise.

## SD3.5-Medium / FFHQ-768

```bash
FFHQ768_ROOT="your path/FFHQ768" \
OUTPUT_ROOT="your path/generated_sd35_operator_data" \
BKSE_CHECKPOINT="your path/GOPRO_wVAE.pth" \
DEVICE="cuda:0" \
bash operators/GENERATE_ALL.sh sd35
```

Inputs:

- the prepared 1,000-image FFHQ-768 tree, verified against
  `datasets/ffhq768/ffhq768_manifest.json`;
- the external pretrained BKSE checkpoint.

Outputs:

- a complete `operator_state_source` tree;
- one noiseless `degraded_pt` measurement per image and task;
- one JSONL pairing manifest per task;
- a state manifest and measurement SHA-256 file.

## Completion checks

Both generators stop with a nonzero status on a missing source/checkpoint,
unexpected image count, missing fixed state, unexpected tensor shape, or
NaN/Inf. A successful full command ends with:

```text
PASS: generated and verified 1000 images x 10 tasks
```

Use a new output directory for each generation. Preserve the resulting tree
unchanged and point all compared methods at the same state and measurement
roots.
