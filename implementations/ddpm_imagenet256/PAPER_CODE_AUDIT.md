# Paper Algorithm 1 Code Audit

Audit target: the ten ImageNet-256 pixel-space DDPM tasks in
`your path`. Phase retrieval is excluded.

## Authoritative sources

- Main manuscript, Algorithm 1.
- Supplementary material, Sections B.1, B.2, B.5, C.2, and C.3,
  including Table C.1.

## Shared Algorithm 1 implementation

All ten task runners call `common/paper_algorithm1.py`. The shared loop
implements:

- task-specific lifting `m_y = B(y)`;
- strict initialization `Z_tN = m_y + t_N * tau_a * epsilon`;
- recovery of the additive-noise state
  `R_t = (Z_t - t*m_y)/(1-t)`;
- prior clean prediction `mu_t^p = G_sigma(R_t)`;
- covariance-aware matrix-free posterior correction;
- next-level adaptive correction gain using the actual composed JVP;
- corrected endpoint `mu_hat_t = mu_t^p + eta_t*delta_t`;
- first-order bridge propagation;
- extrapolation from the immediately preceding corrected endpoint;
- measurement-adaptive extrapolation coefficient clipped to `[0, 1]`;
- first-order handling on the first and terminal intervals;
- direct `Z_t0` return without a task-specific terminal readout.

For Tweedie-based tasks, the covariance action is evaluated as
`sigma_t^2 * J_G(R_t)v` by automatic-differentiation JVP. Isotropic
task configurations use `sigma_t^2 I`.

## Frozen common protocol

- 12 outer noise levels.
- Native variance-preserving DDPM noise levels.
- `tau_anchor = 0.5`.
- Observation-noise standard deviation `0.005`.
- Base seed `42`; image `i` uses seed `42 + i`.

## Task-specific implementations

The degradation operators, lifting maps, covariance realizations, local
linearizations, solver budgets, and task numerical parameters follow
Table C.1 and the task definitions in the supplementary material. HDR keeps
only the HDR-D code path.

## Removed legacy behavior

- Adjacent raw-direction smoothing and all historical recursive smoothing.
- Fixed direction-fusion coefficients.
- Task-specific terminal projections, overwrites, harmonization, and readouts.
- Extra HDR-P implementation.
- Duplicate runners, launch scripts, and archived code snapshots inside the
  ten task trees.

## Verification

- Python AST parsing: passed for all formal runners and shared modules.
- JSON parsing: passed for all frozen configurations.
- Canonical layout: passed; each task has one runner, one `RUN_FULL.sh`, one
  `FROZEN_CONFIG.json`, and one `README.md`.
- Legacy-token scan: passed.
- Staging-to-install SHA-256 comparison: passed.
- Formal file manifest: 42 files.
