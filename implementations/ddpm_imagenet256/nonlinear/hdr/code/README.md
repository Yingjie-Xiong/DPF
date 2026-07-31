# High Dynamic Range

Formal paper implementation for `A(x) = clip(2x, -1, 1)`.

- Anchor: `y / 2`.
- Variant: HDR-D only.
- Posterior: clipping-aware local Gauss-Newton with isotropic covariance and
  matrix-free PCG(3).
- Output: direct `Z_t0`; no per-step or terminal feasible projection.

Run `bash RUN_FULL.sh GPU START END`.
