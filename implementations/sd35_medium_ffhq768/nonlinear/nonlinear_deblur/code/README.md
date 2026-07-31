# Paper-Protocol DPF: Nonlinear Deblur

The public full-image BKSE operator and each image's saved kernel latent are
reused exactly. The pixel anchor is the noisy measurement itself.

- Schedule: uncapped 10-level `flowdps_finite`, shift 4.
- Bridge: `tau_anchor=0.5`.
- Covariance: isotropic latent covariance.
- Local operator: BKSE-decoder map with central finite-difference JVP.
- Linear solve: matrix-free GMRES(5).
- Observation: deterministic `sigma_y=0.005`, `Sigma_y=2.5e-5 I`.
- Prompt: `a high-quality face image`, guidance scale 1.
- Trajectory: one posterior correction per level, adaptive gain, and adaptive
  corrected-endpoint extrapolation.

The formal output is `D(Z_t0)`. No terminal BKSE-GN readout is performed.

Run a shard with `run_full_nonlinear_deblur.sh`; run four GPUs with
`CONFIRM_FULL=YES bash RUN_FULL.sh`.
