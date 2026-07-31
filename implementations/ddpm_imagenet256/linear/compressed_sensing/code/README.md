# Compressed Sensing

Formal paper implementation for fixed 25% normalized FWHT compressed sensing.

- Anchor: `A^T y`.
- Posterior: Tweedie automatic-differentiation JVP covariance, matrix-free PCG(3).
- Output: direct `Z_t0`; no terminal exact projection.

Run `bash RUN_FULL.sh GPU START END`.
