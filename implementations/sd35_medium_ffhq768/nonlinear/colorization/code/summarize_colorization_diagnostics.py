#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize frozen colorization traces")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted((Path(args.run_dir) / "diagnostics").glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no diagnostics under {args.run_dir}")
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    traces = [trace for row in rows for trace in row["trace"]]
    diagnostics = [row["diagnostics"] for row in rows]
    eta = np.asarray([trace["eta_used"] for trace in traces], dtype=np.float64)
    transport_ratio = np.asarray(
        [trace["transport_residual_ratio"] for trace in traces], dtype=np.float64
    )

    output = {
        "count": len(rows),
        "updates": len(traces),
        "eta_mean": float(eta.mean()),
        "eta_min": float(eta.min()),
        "eta_max": float(eta.max()),
        "eta_hit_min_count": int(sum(trace["eta_hit_min"] for trace in traces)),
        "eta_hit_max_count": int(sum(trace["eta_hit_max"] for trace in traces)),
        "transport_nonincrease_count": int(
            np.count_nonzero(transport_ratio <= 1.0 + 1.0e-7)
        ),
        "transport_max_ratio": float(transport_ratio.max()),
        "transport_mean_ratio": float(transport_ratio.mean()),
        "nonzero_alpha_steps": int(
            sum(diag["nonzero_alpha_steps"] for diag in diagnostics)
        ),
        "mean_color_anchor_measurement_rms": float(
            np.mean([diag["color_lifted_anchor_measurement_rms"] for diag in diagnostics])
        ),
        "mean_vae_anchor_measurement_rms": float(
            np.mean([diag["anchor_decoded_measurement_rms"] for diag in diagnostics])
        ),
        "mean_raw_measurement_rms": float(
            np.mean([diag["raw_unclipped_measurement_rms"] for diag in diagnostics])
        ),
        "formal_output_all_direct_decode": all(
            diag["formal_output"] == "direct_decode_D_Z_t0"
            for diag in diagnostics
        ),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
