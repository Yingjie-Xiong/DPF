# Paper-Protocol DPF: Gaussian Deblur

The public reflect-padded Gaussian operator is reused without reimplementation.
The anchor is the regularized damped inverse
`A^T (A A^T + lambda I)^-1 y`; this is initialization only.

The trajectory uses 10 `flowdps_finite` levels, shift 4, `tau_anchor=0.5`,
isotropic latent covariance, PCG(3), deterministic `sigma_y=0.005`, and
`Sigma_y=2.5e-5 I`. The fixed prompt is
`a high-quality face image` with guidance scale 1. Algorithm 1 adaptive gain
and adaptive corrected-endpoint extrapolation are enabled.

The formal output is the direct decode `D(Z_t0)`. No damped-DC or strict
projection is applied after sampling.

Use `run_gaussian_candidate.sh` for a range and
`CONFIRM_FULL=YES bash RUN_FULL.sh` for the locked full run.
