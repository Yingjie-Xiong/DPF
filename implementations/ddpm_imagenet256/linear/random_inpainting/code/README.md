# Random Inpainting

Formal paper implementation for ImageNet-256 random inpainting.

- Operator: fixed random observation mask.
- Anchor: `M * y`.
- Posterior: Tweedie automatic-differentiation JVP covariance, matrix-free PCG(8).
- Output: direct `Z_t0`; PNG clamping is visualization only.

Run `bash RUN_FULL.sh GPU START END`.
