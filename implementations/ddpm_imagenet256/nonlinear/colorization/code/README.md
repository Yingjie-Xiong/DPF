# Colorization

Formal paper implementation for the fixed clipped grayscale operator
`clip(0.3333 R + 0.3334 G + 0.3333 B, -0.9, 0.9)`.

- Anchor: observed gray copied to RGB.
- Posterior: fixed linear grayscale correction with isotropic covariance and
  matrix-free PCG(3), as specified by Table C.1.
- Output: direct `Z_t0`; no chroma lift or terminal feasible projection.

Run `bash RUN_FULL.sh GPU START END`.
