# Paper-Protocol DPF: JPEG Restoration

The fixed QF=10 decoded JPEG image is the measurement target and pixel anchor.
The local differentiable measurement map is the QF=10 JPEG round trip with a
straight-through quantizer, which supplies the Algorithm 1 Jacobian action.

The formal configuration uses an uncapped 10-level `flowdps_finite` schedule,
shift 4, `tau_anchor=0.5`, isotropic latent covariance, GMRES(3),
deterministic `sigma_y=0.005`, and `Sigma_y=2.5e-5 I`. Prompt and guidance are
`a high-quality face image` and 1. Adaptive gain and adaptive
corrected-endpoint extrapolation are enabled.

The output is the direct decode `D(Z_t0)`. Coefficient interval projection,
alternating projection, and nearest-feasible terminal optimization are not
executed.

Use `run_jpeg_c1.sh` for a range and
`CONFIRM_FULL=YES bash RUN_FULL.sh` for the locked full run.
