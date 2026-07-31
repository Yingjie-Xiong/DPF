# SD3.5-Medium Paper/Code Audit

Date: 2026-07-29

Scope: the ten FFHQ-768 tasks in `your path`, excluding phase
retrieval. The two supplied 2027 paper PDFs are authoritative wherever the
previous implementation conflicted with them.

## Shared Protocol

All ten formal runners now use:

- SD3.5-Medium with deterministic VAE posterior mode.
- Prompt `a high-quality face image`, guidance scale 1.
- Ten `flowdps_finite` levels with scheduler shift 4.
- `tau_anchor=0.5`.
- Fixed per-image Gaussian measurement noise `sigma_y=0.005`.
- Observation covariance `Sigma_y=2.5e-5 I`.
- One posterior correction per flow level.
- Next-level finite-difference adaptive gain, clipped to `[0,2]`.
- Adaptive corrected-endpoint extrapolation with beta clipped to `[0,1]`.
- First and terminal intervals forced to beta zero by construction.
- Formal output `D(Z_t0)`.

The legacy CLI/config name `epsilon_post` is retained for compatibility, but
its formal value and semantics are now the paper's observation covariance
`sigma_y^2`, not an independent numerical damping parameter.

Saved public measurements remain clean source measurements. Every formal
runner applies deterministic per-image noise at load time with seed
`20260711 + image_index`, so all methods can replay the same noisy
measurement without rewriting the source package. Complex CS noise is
circular complex Gaussian with total RMS `sigma_y`.

## Algorithm 1 Core

Each task's active `sd35_dpf/solver.py` now executes the same core:

1. Construct `m_y=B(y)` in the task adapter.
2. Initialize `bar_Z=m_y+sigma_N*epsilon` and
   `Z_tN=(1-t_N)*bar_Z+t_N*m_y`.
3. At every level explicitly recover
   `bar_Z=(Z_t-t*m_y)/(1-t)`.
4. Compute the SD3.5 clean prediction and the local covariance-conditioned
   posterior direction.
5. Estimate the next-readout directional derivative by normalized finite
   difference and compute the clipped adaptive gain.
6. Form the corrected endpoint `mu_hat=mu_p+eta*delta`.
7. Perform the first-order bridge-exact update.
8. Extrapolate the current and previous corrected endpoints in `u=1/t`
   coordinates.
9. Measure the actual next-readout response, compute beta in `[0,1]`, and add
   the higher-order correction.
10. Return the direct terminal decode.

No active solver contains adjacent-raw, historical-smoothed, or
`previous_smoothed_delta` state.

## Task Realizations

| Task | Anchor `B(y)` | Covariance | Matrix-free solve / local map |
|---|---|---|---|
| Box inpainting | harmonic fill | latent Tweedie FD | GMRES(3), fixed mask |
| Random inpainting | harmonic fill | latent Tweedie FD | GMRES(3), fixed mask |
| Super-resolution | bicubic lift + regularized correction | isotropic | PCG(3), cubic x12 |
| Compressed sensing | real adjoint `A^T y` | isotropic | complex PCG(3), fixed partial Fourier mask |
| Gaussian deblur | regularized damped inverse | isotropic | PCG(3), reflect Gaussian blur |
| Motion deblur | regularized damped inverse | isotropic | PCG(3), fixed reflect motion blur |
| Nonlinear deblur | measurement image | isotropic | GMRES(5), local BKSE-decoder map |
| JPEG | decoded JPEG measurement | isotropic | GMRES(3), local QF=10 STE round trip |
| HDR | `y/2` | isotropic | PCG(3), clipped exposure-decoder map |
| Colorization | prior-chroma lifted bounded anchor | isotropic | PCG(3), clipped gray-decoder map |

The colorization operator is exactly
`clip(0.3333 R + 0.3334 G + 0.3333 B, -0.9, 0.9)`.

## Removed Conflicts

The following are no longer part of any formal execution path:

- adjacent raw-direction smoothing;
- 20-step SR/nonlinear variants;
- GN2 or other repeated posterior corrections;
- task-specific additive-sigma caps;
- fixed gain 4;
- residual-gating/backtracking that replaces the paper gain;
- box/random terminal overwrite or edge harmonization;
- SR and CS exact terminal projection;
- Gaussian/motion damped-DC terminal readout;
- nonlinear terminal BKSE-GN readout;
- JPEG alternating/nearest-feasible terminal projection;
- HDR strict terminal projection and HDR-P;
- colorization terminal gray-plane/bounded projection.

Task-specific projection utilities that are needed to build an anchor remain
available. They are not called on `D(Z_t0)`.

## Verification

Run:

```bash
python implementations/sd35_medium_ffhq768/verify_paper_algorithm1.py
python implementations/sd35_medium_ffhq768/verify_paper_extrapolation.py
```

Both audits must pass before a formal launch. Runtime diagnostics additionally
check:

- finite tensors;
- realized measurement-noise RMS near `0.005`;
- bridge-coordinate equivalence near float precision;
- first/terminal beta equal to zero;
- output count and resume behavior.
