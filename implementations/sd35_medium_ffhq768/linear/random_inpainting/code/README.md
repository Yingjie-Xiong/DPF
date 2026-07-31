# Paper-Protocol DPF: Random Inpainting

The active implementation follows Algorithm 1 with the fixed public random
mask. It uses a harmonic-fill anchor, latent Tweedie covariance action,
matrix-free GMRES(3), 10 `flowdps_finite` levels, shift 4, and
`tau_anchor=0.5`.

Measurements receive deterministic Gaussian noise with `sigma_y=0.005`, and
the posterior system uses `Sigma_y=2.5e-5 I`. The prompt is
`a high-quality face image` with guidance scale 1. Adaptive next-level gain
and adaptive corrected-endpoint extrapolation are enabled.

The formal output is `D(Z_t0)`. There is no terminal observed-pixel overwrite,
edge harmonization, or other task-specific terminal readout.

Run a range with `run_random_candidate.sh`; the locked full entry is
`CONFIRM_FULL=YES bash RUN_FULL.sh`.
