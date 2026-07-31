# Paper-Protocol DPF: Colorization

The public operator is
`clip(0.3333*R + 0.3334*G + 0.3333*B, -0.9, 0.9)`.
The anchor follows the paper protocol: replicate the gray observation, obtain
a preliminary SD3.5 color proposal, retain its chroma null-space component,
project to the bounded color constraint, and encode deterministically.

The formal single-particle run uses 10 `flowdps_finite` levels, shift 4,
`tau_anchor=0.5`, isotropic latent covariance, PCG(3), deterministic
`sigma_y=0.005`, and `Sigma_y=2.5e-5 I`. Prompt and guidance are
`a high-quality face image` and 1. Adaptive gain and adaptive
corrected-endpoint extrapolation are enabled.

The formal output is `D(Z_t0)`. No terminal gray-plane or bounded exact
projection is applied. The K=4 oracle utility remains diagnostic only and is
not a formal output.

Use `run_colorization_range.sh` for a range and
`CONFIRM_FULL=YES bash RUN_FULL.sh` for the full run.
