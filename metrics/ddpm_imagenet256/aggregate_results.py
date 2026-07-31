#!/usr/bin/env python3
"""Aggregate completed DDPM metric JSON files into summary tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = ["task", "psnr", "ssim", "lpips", "fid"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    output_dir = Path(manifest["output_dir"])
    rows = []
    payloads = []
    for task in manifest["tasks"]:
        metric_path = output_dir / task / "metrics.json"
        if not metric_path.exists():
            raise RuntimeError(f"Missing task metrics: {metric_path}")
        payload = json.loads(metric_path.read_text(encoding="utf-8"))
        payloads.append(payload)
        paired = payload["paired"]
        distribution = payload["distribution"]
        rows.append(
            {
                "task": task,
                "psnr": paired["psnr"]["mean"],
                "ssim": paired["ssim"]["mean"],
                "lpips": paired["lpips"]["mean"],
                "fid": distribution["frechet_inception_distance"],
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(
        json.dumps(payloads, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (output_dir / "summary.md").open("w", encoding="utf-8") as handle:
        handle.write("| Task | PSNR | SSIM | LPIPS | FID |\n")
        handle.write("|---|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['task']} | {float(row['psnr']):.4f} | "
                f"{float(row['ssim']):.4f} | {float(row['lpips']):.4f} | "
                f"{float(row['fid']):.4f} |\n"
            )
    print(output_dir / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
