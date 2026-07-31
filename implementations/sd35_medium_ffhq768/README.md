# DPF with SD3.5-Medium on FFHQ-768

This directory is the paper-aligned latent rectified-flow implementation for
the ten FFHQ-768 inverse problems.

## Shared Protocol

- deterministic SD3.5 VAE posterior mode;
- paired native flow sigma and model timestep;
- strict bridge initialization;
- covariance-aware matrix-free posterior correction;
- denoiser-aware TransportLS;
- adaptive corrected-endpoint extrapolation;
- bridge-exact state transition;
- direct `t=0` output.

Each task's `code/sd35_dpf` package contains the shared latent solver and its
task adapter. `verify_paper_algorithm1.py` and
`verify_paper_extrapolation.py` audit the ten frozen implementations.

Every task has one `FROZEN_CONFIG.json`. Model weights, clean images,
measurements, fixed operator states, and result files are external.

## Model Weights

Use [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)
for the SD3.5-Medium prior. The complete Hugging Face file tree is available
[here](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/tree/main).
This is a gated model: log in to Hugging Face and accept the Stability AI
license before downloading the files or loading the model from a local cache.

## Sampling-Budget Terminology

The frozen SD3.5-Medium protocol uses **10 outer flow levels**. The value 10
denotes the number of selected scheduler levels, paired with their native
model timesteps; it is not labeled or interpreted as a
neural-function-evaluation count.
