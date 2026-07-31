# Evaluation Metrics

Two manifest-driven evaluators are included:

- `ddpm_imagenet256/` evaluates the pixel-space DDPM benchmark using exact
  float reconstruction tensors for PSNR, SSIM, and LPIPS, and formal PNGs for
  FID.
- `sd35_ffhq768/` evaluates the SD3.5-Medium benchmark from the saved formal
  reconstruction PNGs.

Both protocols enforce exact 1,000-image pairing and expose only PSNR, SSIM,
LPIPS, and FID. IS and KID are disabled.
