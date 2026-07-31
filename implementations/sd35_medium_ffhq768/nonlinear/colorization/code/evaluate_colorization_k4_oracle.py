#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute diagnostic best-of-K colorization oracles"
    )
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    records = source["records"]
    labels = sorted(records)
    if len(labels) < 2:
        raise ValueError("oracle analysis requires at least two candidates")
    count = int(source["count"])
    if any(len(records[label]) != count for label in labels):
        raise ValueError("candidate record counts differ")

    metric_modes = {
        "psnr": "max",
        "ssim": "max",
        "lpips": "min",
        "delta_e76": "min",
        "ab_error": "min",
        "chroma_rmse": "min",
    }
    oracles: dict[str, dict[str, object]] = {}
    for metric, mode in metric_modes.items():
        selected_labels: list[str] = []
        selected_values: list[float] = []
        for image_offset in range(count):
            values = np.asarray(
                [records[label][image_offset][metric] for label in labels],
                dtype=np.float64,
            )
            winner = int(values.argmax() if mode == "max" else values.argmin())
            selected_labels.append(labels[winner])
            selected_values.append(float(values[winner]))
        oracles[metric] = {
            "mean": float(np.mean(selected_values)),
            "selected_labels": selected_labels,
        }

    output = {
        "count": count,
        "candidate_labels": labels,
        "ground_truth_used_for_selection": True,
        "formal_method_output": False,
        "purpose": "candidate_coverage_diagnostic_only",
        "oracles": oracles,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
