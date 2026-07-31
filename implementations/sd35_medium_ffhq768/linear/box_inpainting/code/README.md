# Paper-Protocol DPF: Box Inpainting

This is the active SD3.5-Medium implementation for Algorithm 1.

- Operator: fixed box mask from the public degradation package.
- Anchor: 512-iteration harmonic fill of the observed image.
- Covariance: latent Tweedie finite-difference action.
- Linear solve: matrix-free GMRES(3).
- Protocol: 10 `flowdps_finite` levels, shift 4, `tau_anchor=0.5`.
- Observation: deterministic Gaussian noise with `sigma_y=0.005`;
  `Sigma_y=2.5e-5 I`.
- Prompt: `a high-quality face image`, guidance scale 1.
- Gain: next-level finite-difference TransportLS in `[0,2]`.
- Higher order: adaptive corrected-endpoint extrapolation with beta in `[0,1]`.

The formal output is the direct decode `D(Z_t0)`. No mask overwrite, Poisson
blend, edge harmonization, or other task-specific terminal readout is run.
PNG clipping is serialization only.

Run one range with `run_frozen_box.sh`. The locked four-GPU entry is
`CONFIRM_FULL=YES bash RUN_FULL.sh`.
