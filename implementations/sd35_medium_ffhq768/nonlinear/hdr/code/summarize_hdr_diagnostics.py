#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize HDR DPF diagnostics")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted((Path(args.run_dir) / "diagnostics").glob("*.json"))
    if not paths:
        raise ValueError(f"no diagnostics found under {args.run_dir}")
    samples = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    traces = [row for sample in samples for row in sample["trace"]]
    eta = np.asarray([float(row["eta_used"]) for row in traces], dtype=np.float64)
    eta_cap = np.asarray([float(row["eta_cap"]) for row in traces], dtype=np.float64)
    ratios = np.asarray(
        [float(row["transport_residual_ratio"]) for row in traces],
        dtype=np.float64,
    )
    backtracking = np.asarray(
        [int(row.get("transport_backtracking_steps", 0)) for row in traces],
        dtype=np.int64,
    )
    payload = {
        "count": len(samples),
        "step_count": len(traces),
        "eta": {
            "mean": float(eta.mean()),
            "median": float(np.median(eta)),
            "min": float(eta.min()),
            "max": float(eta.max()),
            "hit_zero_ratio": float(np.mean(eta <= 1.0e-8)),
            "hit_cap_ratio": float(np.mean(eta >= eta_cap - 1.0e-8)),
        },
        "transport": {
            "nonincrease_count": int(np.sum(ratios <= 1.0 + 1.0e-6)),
            "increase_count": int(np.sum(ratios > 1.0 + 1.0e-6)),
            "mean_residual_ratio": float(ratios.mean()),
            "max_residual_ratio": float(ratios.max()),
            "backtracked_step_count": int(np.sum(backtracking > 0)),
            "total_backtracking_steps": int(backtracking.sum()),
        },
        "measurement_rms": {
            key: float(
                np.mean([float(sample["diagnostics"][key]) for sample in samples])
            )
            for key in (
                "anchor_decoded_measurement_rms",
                "raw_unclipped_measurement_rms",
            )
        },
        "max_bridge_equivalence_rms": float(
            max(float(row["bridge_equivalence_rms"]) for row in traces)
        ),
    }
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
