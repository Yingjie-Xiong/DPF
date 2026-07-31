# Gaussian Deblur

Formal paper implementation for the fixed 61x61, standard-deviation 3,
reflect-padded Gaussian blur.

- Anchor: `A^T(AA^T + lambda_a I)^-1 y`.
- Posterior: isotropic `sigma_k^2 I`, matrix-free PCG(10).
- Output: direct `Z_t0`; no damped or feasible terminal readout.

Run `bash RUN_FULL.sh GPU START END`.
