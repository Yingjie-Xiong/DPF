# Adaptive Posterior-Endpoint Extrapolation

This checkout implements the nonuniform second-order extrapolation from
the main manuscript and supplementary material.

## Scope

The migration covers the ten SD3.5-Medium tasks used by the paper:

- box inpainting
- random inpainting
- super-resolution
- compressed sensing
- Gaussian deblurring
- motion deblurring
- nonlinear deblurring
- JPEG restoration
- HDR restoration
- colorization

Phase retrieval is intentionally unchanged because it is outside the paper's
ten-task algorithm specification.

## Update

The former adjacent raw-direction interpolation

```text
(1 - alpha_k) * delta_k + alpha_k * delta_{k+1}
```

has been removed from active Python code. Each solver now stores the previous
adaptively corrected posterior endpoint instead:

```text
mu_hat_k = mu_prior_k + eta_k * delta_k
mu_hat_previous = mu_hat_{k+1}
```

After the first-order bridge update, the nonuniform second-order increment is

```text
gamma_k = t_{k-1} / t_k
Delta u_previous = 1 / t_k - 1 / t_{k+1}
Delta u_current = 1 / t_{k-1} - 1 / t_k

q_k = (1 - gamma_k)
      * Delta u_current / (2 * Delta u_previous)
      * (mu_hat_k - mu_hat_{k+1})
```

The extrapolation coefficient is selected in the true next-level measurement
space:

```text
beta_ls = <r_first, g_k> / (||g_k||^2 + epsilon_beta)
beta_k = clip(beta_ls, 0, 1)
Z_{k-1} = Z_{k-1}^{first} + beta_k * q_k
```

Here `g_k` is a matrix-free directional response of the complete next-level
clean-readout and measurement map. The SD3.5 implementation evaluates it with
a normalized forward finite difference to avoid reverse-over-reverse
autodiff through the transformer and VAE.

The second-order term is disabled on the first interval because no previous
corrected endpoint exists, and on the terminal interval because `t_{k-1}=0`.

## Runtime Interface

The active command-line options are:

```text
--extrapolation_mode adaptive|none
--epsilon_beta 1e-8
```

`adaptive` is the formal mode. `none` is retained only for first-order
ablations. The removed options `direction_fusion_mode` and `adjacent_raw`
must not be used.

HDR has one formal configuration only: HDR-D with adaptive extrapolation.
HDR-P has been removed from the active configuration and launch path.

## Diagnostics

Each step records the relevant subset of:

```text
delta_u_prev
delta_u_curr
extrapolation_scale
beta_raw
beta_used
corrected_endpoint_rms
extrapolation_q_rms
extrapolation_response_rms
extrapolation_residual_before_rms
extrapolation_residual_predicted_after_rms
```

Run the repository-level verification before a formal experiment:

```bash
python verify_paper_extrapolation.py
```
