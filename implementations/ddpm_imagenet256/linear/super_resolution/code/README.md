# Super-Resolution

Formal paper implementation for ImageNet-256 4x cubic antialiased
super-resolution.

- Anchor: bicubic upsample with regularized measurement correction.
- Posterior: Tweedie automatic-differentiation JVP covariance, matrix-free PCG(3).
- Output: direct `Z_t0`; no terminal projection.

Run `bash RUN_FULL.sh GPU START END`.
