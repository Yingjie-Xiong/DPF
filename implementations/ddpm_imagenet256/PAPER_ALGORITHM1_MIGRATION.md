# DDPM / ImageNet-256 Paper Migration

This tree is the single formal implementation of the ten DDPM tasks covered by
the paper. Phase retrieval is intentionally excluded.

## Shared paper protocol

- 12 DDPM outer noise levels on the native additive-noise schedule.
- `tau_anchor = 0.5`.
- Fixed Gaussian observation noise with standard deviation `0.005`.
- Base seed `42`; image `i` uses seed `42 + i`.
- Strict bridge initialization:
  `Z_tN = m_y + t_N * tau_anchor * epsilon`.
- Covariance-aware matrix-free posterior direction.
- Denoiser-aware next-level TransportLS.
- Corrected-endpoint higher-order extrapolation from the previous two
  corrected endpoints, with adaptive beta in `[0, 1]`.
- Direct `Z_t0` output. There is no task-specific terminal projection,
  overwrite, harmonization, or readout.

The shared implementation is in `common/paper_algorithm1.py`. Task runners
provide only the degradation operator, anchor, posterior direction, and
task-specific numerical parameters that are not overridden by the paper.

## Formal outputs

The `.pt` tensor is the direct, unmodified `Z_t0` result and is the formal
method output. PNG files clamp to `[-1, 1]` only for visualization. The main
`metrics.json` is computed from the direct tensor, not from a task-specific
terminal result.

## Ten task directories

1. `linear/box_inpainting/code`
2. `linear/random_inpainting/code`
3. `linear/super_resolution/code`
4. `linear/compressed_sensing/code`
5. `linear/gaussian_deblur/code`
6. `linear/motion_deblur/code`
7. `nonlinear/nonlinear_deblur/code`
8. `nonlinear/jpeg/code`
9. `nonlinear/hdr/code`
10. `nonlinear/colorization/code`

Each directory contains exactly one runner, one launch script, one frozen
configuration, and one README. Historical result images and metrics remain
outside these code directories.
