# Nonlinear Deblur

Formal paper implementation for the fixed BKSE nonlinear degradation.

- Anchor: measurement `y`.
- Posterior: decoder/operator-aware local Gauss-Newton with isotropic
  covariance and matrix-free PCG(10).
- Output: direct `Z_t0`; no nonlinear terminal readout.

Run `bash RUN_FULL.sh GPU START END`.
