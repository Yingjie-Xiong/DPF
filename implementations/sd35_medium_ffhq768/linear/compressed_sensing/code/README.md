# Paper-Protocol DPF: Compressed Sensing

The task uses the frozen 25 percent variable-density partial-Fourier mask and
packed complex measurements.

- Anchor: real adjoint `A^T y`.
- Covariance and solve: isotropic latent covariance and complex matrix-free
  PCG(3), using real complex inner products.
- Schedule: 10 `flowdps_finite` levels, shift 4, `tau_anchor=0.5`.
- Noise: deterministic circular complex Gaussian noise with total RMS
  `sigma_y=0.005`; `Sigma_y=2.5e-5 I`.
- Prompt: `a high-quality face image`, guidance scale 1.
- Gain and higher order: Algorithm 1 adaptive gain and corrected-endpoint
  extrapolation.

The formal tensor is the direct decode `D(Z_t0)`. Sampled frequencies are not
replaced at the terminal state.

Use `run_cs_candidate.sh` for a range and
`CONFIRM_FULL=YES bash RUN_FULL.sh` for the locked full run.
