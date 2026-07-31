from __future__ import annotations

import torch


PAPER_MEASUREMENT_NOISE_STD = 0.005
PAPER_MEASUREMENT_NOISE_VARIANCE = PAPER_MEASUREMENT_NOISE_STD**2
PAPER_MEASUREMENT_NOISE_BASE_SEED = 42
PAPER_DDPM_OUTER_NOISE_LEVELS = 12
PAPER_TAU_ANCHOR = 0.5


def add_fixed_measurement_noise(
    clean_measurement: torch.Tensor,
    *,
    image_index: int,
    noise_std: float = PAPER_MEASUREMENT_NOISE_STD,
) -> tuple[torch.Tensor, float]:
    """Add the fixed ImageNet-256 measurement noise used by the paper."""
    if noise_std < 0.0:
        raise ValueError("noise_std must be nonnegative")
    if noise_std == 0.0:
        return clean_measurement, 0.0

    generator = torch.Generator(device="cpu")
    generator.manual_seed(PAPER_MEASUREMENT_NOISE_BASE_SEED + int(image_index))
    noise_cpu = torch.randn(
        tuple(clean_measurement.shape),
        generator=generator,
        dtype=torch.float32,
    )
    noise = noise_cpu.to(
        device=clean_measurement.device,
        dtype=clean_measurement.dtype,
    )
    noise = noise * float(noise_std)
    noisy_measurement = clean_measurement + noise
    noise_rms = float(noise.square().mean().sqrt().detach().cpu())
    return noisy_measurement, noise_rms
