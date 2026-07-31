# Paper-Protocol DPF: Super-Resolution

Task: fixed cubic x12 super-resolution, FFHQ 768 to 64 pixels.

- Anchor: bicubic lift followed by the regularized linear correction.
- Covariance and solve: isotropic latent covariance, matrix-free PCG(3).
- Schedule: exactly 10 `flowdps_finite` levels, shift 4.
- Bridge: `tau_anchor=0.5`.
- Measurement protocol: deterministic `sigma_y=0.005`,
  `Sigma_y=2.5e-5 I`.
- Prompt: `a high-quality face image`, guidance scale 1.
- Algorithm 1: adaptive next-level gain and adaptive corrected-endpoint
  extrapolation.

The formal tensor is the direct decode `D(Z_t0)` in `reconstructed_pt`; its
clipped PNG serialization is in `reconstructed`. No exact SR projection is
performed.

Use `run_sr_frozen_candidate.sh` for a range and
`CONFIRM_FULL=YES bash RUN_FULL.sh` for the locked full run.
