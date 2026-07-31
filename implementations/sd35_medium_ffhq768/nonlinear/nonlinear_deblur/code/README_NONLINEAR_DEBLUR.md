# Nonlinear Deblur Implementation Notes

`run_sd35_nonlinear_deblur.py` is the active runner and
`sd35_dpf/nonlinear_solver.py` supplies the task-specific anchor and BKSE
measurement action. The common Algorithm 1 trajectory is implemented in
`sd35_dpf/solver.py`.

The public BKSE weights and per-image `[1,512,6,6]` kernel latent are frozen.
No kernel resampling, tiling, sigma cap, extra GN loop, or task-specific
terminal readout is part of the formal path.

See `FROZEN_CONFIG.json` for the machine-readable protocol.
