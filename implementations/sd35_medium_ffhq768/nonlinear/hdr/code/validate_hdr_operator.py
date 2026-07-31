#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

PUBLIC_OPERATOR_ROOT = Path("your path")
if str(PUBLIC_OPERATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(PUBLIC_OPERATOR_ROOT))

from fixed_sd35_operators import load_operator_and_measurement  # noqa: E402
from sd35_dpf.hdr_solver import HDRClipConstraint  # noqa: E402


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def rms(value: torch.Tensor) -> float:
    return float(value.detach().float().square().mean().sqrt().cpu())


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    public_operator, measurement, record = load_operator_and_measurement(
        "hdr_restoration",
        dataset="FFHQ768",
        index=0,
        degraded_root="your path",
        device=device,
    )
    reference = load_image(
        Path("your path") / record.source_name,
        device,
    )
    operator = HDRClipConstraint(public_operator, measurement)
    anchor = operator.anchor()
    payload = {
        "source_name": record.source_name,
        "public_replay_rms": rms(public_operator.A(reference) - measurement),
        "formula_rms": rms(public_operator.A(reference) - torch.clamp(2 * reference, -1, 1)),
        "anchor_measurement_rms": rms(operator.A(anchor) - measurement),
        "saturation": operator.saturation_statistics(),
    }
    print(json.dumps(payload, indent=2))
    for name in (
        "public_replay_rms",
        "formula_rms",
        "anchor_measurement_rms",
    ):
        if payload[name] > 1.0e-6:
            raise RuntimeError(f"HDR validation failed: {name}={payload[name]}")


if __name__ == "__main__":
    main()
