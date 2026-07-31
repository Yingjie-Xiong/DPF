# JPEG Restoration

Formal paper implementation for JPEG quality factor 10.

- Anchor: decoded noisy JPEG observation.
- Posterior: JPEG-aware local Gauss-Newton with isotropic covariance and
  matrix-free PCG(3).
- Output: direct `Z_t0`; no interval projection or terminal readout.

Run `bash RUN_FULL.sh GPU START END`.
