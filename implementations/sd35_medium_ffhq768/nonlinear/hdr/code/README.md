# Paper-Protocol DPF: HDR

Operator: `A(x)=clip(2*x,-1,1)`. The anchor is `y/2`.

The only active formal variant is HDR-D. It uses 10 `flowdps_finite` levels,
shift 4, `tau_anchor=0.5`, isotropic latent covariance, PCG(3), deterministic
`sigma_y=0.005`, and `Sigma_y=2.5e-5 I`. The prompt is
`a high-quality face image`, guidance scale 1. Algorithm 1 adaptive gain and
adaptive corrected-endpoint extrapolation are enabled.

The formal output is the direct decode `D(Z_t0)`. There is no per-level
projection/re-encoding, strict terminal HDR projection, residual
harmonization, fixed gain 4, or HDR-P launch path.

Use `run_hdr_range.sh hdr_d ...` for a range and
`CONFIRM_FULL=YES bash RUN_FULL.sh` for the full run.
