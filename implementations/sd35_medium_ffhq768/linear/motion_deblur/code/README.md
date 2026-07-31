# Paper-Protocol DPF: Motion Deblur

The public fixed reflect-padded motion kernel is used for both measurement
generation and restoration. The anchor is the regularized damped inverse
`A^T (A A^T + lambda I)^-1 y`; it is not a terminal readout.

The trajectory uses 10 `flowdps_finite` levels, shift 4, `tau_anchor=0.5`,
isotropic latent covariance, matrix-free PCG(3), deterministic
`sigma_y=0.005`, and `Sigma_y=2.5e-5 I`. Prompt and guidance are fixed to
`a high-quality face image` and 1. Algorithm 1 adaptive gain and adaptive
corrected-endpoint extrapolation are enabled.

The formal output is `D(Z_t0)`. No damped-DC operation is run at the end.

Use `run_motion_candidate.sh` for a range and
`CONFIRM_FULL=YES bash RUN_FULL.sh` for the locked full run.
