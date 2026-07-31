from __future__ import annotations

import math

import torch


PAPER_PROMPT = "a high-quality face image"
PAPER_MEASUREMENT_NOISE_STD = 0.005
PAPER_MEASUREMENT_NOISE_BASE_SEED = 20260711


def add_fixed_measurement_noise(
    clean_measurement: torch.Tensor,
    *,
    image_index: int,
    noise_std: float = PAPER_MEASUREMENT_NOISE_STD,
) -> tuple[torch.Tensor, float]:
    """Apply the paper's fixed per-image Gaussian measurement noise."""
    if noise_std < 0.0:
        raise ValueError("noise_std must be nonnegative")
    if noise_std == 0.0:
        return clean_measurement, 0.0

    generator = torch.Generator(device="cpu")
    generator.manual_seed(PAPER_MEASUREMENT_NOISE_BASE_SEED + int(image_index))
    shape = tuple(clean_measurement.shape)
    if clean_measurement.is_complex():
        component_std = float(noise_std) / math.sqrt(2.0)
        real = torch.randn(shape, generator=generator, dtype=torch.float32)
        imag = torch.randn(shape, generator=generator, dtype=torch.float32)
        noise_cpu = torch.complex(real, imag) * component_std
    else:
        noise_cpu = (
            torch.randn(shape, generator=generator, dtype=torch.float32)
            * float(noise_std)
        )

    noise = noise_cpu.to(
        clean_measurement.device,
        dtype=clean_measurement.dtype,
    )
    noisy_measurement = clean_measurement + noise
    noise_rms = float(noise.detach().abs().square().mean().sqrt().cpu())
    return noisy_measurement, noise_rms
