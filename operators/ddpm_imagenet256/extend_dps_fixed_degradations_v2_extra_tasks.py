#!/usr/bin/env python3
"""Add fixed compressed_sensing and colorization tasks to DPS v2 tensors.

This script is intentionally incremental: it only creates the two extra task
directories and extends metadata. Existing v2 task tensors are left untouched.
"""

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch

SEED_BASE = 42
IMG_SIZE = 256
CHANNELS = 3
CS_RATIO = 0.25
CS_DIVISOR = round(1.0 / CS_RATIO)
TASK_COMPRESSED_SENSING = "compressed_sensing"
TASK_COLORIZATION = "colorization"
EXTRA_TASKS = [TASK_COMPRESSED_SENSING, TASK_COLORIZATION]


def tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_stats(t: torch.Tensor):
    tc = t.detach().cpu()
    return {
        "shape": list(tc.shape),
        "dtype": str(tc.dtype),
        "min": float(tc.min()),
        "max": float(tc.max()),
        "mean": float(tc.mean()),
        "sha256": tensor_sha256(tc),
    }


def save_tensor(path: Path, tensor: torch.Tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor.detach().cpu(), path)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json_atomic(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def backup_once(path: Path, stamp: str):
    if path.exists():
        backup = path.with_name(path.name + f".bak_extra_tasks_{stamp}")
        if not backup.exists():
            shutil.copy2(path, backup)


def hardlink_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class WalshHadamardCS:
    def __init__(self, channels, img_dim, divisor, perm):
        self.channels = channels
        self.img_dim = img_dim
        self.divisor = divisor
        self.perm = perm

    def fwht(self, vec):
        a = vec.reshape(vec.shape[0], self.channels, self.img_dim**2)
        h = 1
        while h < self.img_dim**2:
            a = a.reshape(vec.shape[0], self.channels, -1, h * 2)
            b = a.clone()
            a[:, :, :, :h] = b[:, :, :, :h] + b[:, :, :, h : 2 * h]
            a[:, :, :, h : 2 * h] = b[:, :, :, :h] - b[:, :, :, h : 2 * h]
            h *= 2
        a = a.reshape(vec.shape[0], self.channels, self.img_dim**2) / self.img_dim
        return a

    def A(self, vec):
        temp = self.fwht(vec.clone())
        temp = temp[:, :, self.perm].permute(0, 2, 1).reshape(vec.shape[0], -1)
        keep = self.channels * self.img_dim**2 // self.divisor
        return temp[:, :keep]


def make_dps_cs_perm(device):
    # Matches eval_fixed/worker_cs_dps.py exactly: CUDA randperm with seed 42.
    with torch.random.fork_rng():
        torch.manual_seed(SEED_BASE)
        return torch.randperm(IMG_SIZE**2, device=device)


def add_task_name(payload, task):
    tasks = payload.setdefault("tasks", [])
    if task not in tasks:
        tasks.append(task)


def add_note(payload, note):
    notes = payload.setdefault("notes", [])
    if note not in notes:
        notes.append(note)


def save_deterministic_task(root, task, image_id, y, record):
    clean_path = root / task / "clean_degraded" / f"{image_id}.pt"
    degraded_path = root / task / "degraded" / f"{image_id}.pt"
    save_tensor(clean_path, y)
    hardlink_or_copy(clean_path, degraded_path)
    record.setdefault("tasks", {})[task] = {
        "clean_degraded": tensor_stats(y),
        "degraded": tensor_stats(y),
        "deterministic_no_noise": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="your path")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    root = Path(args.root)
    metadata_dir = root / "metadata"
    manifest_path = metadata_dir / f"tensor_manifest_{args.start:05d}_{args.end:05d}.json"
    generation_meta_path = metadata_dir / "generation_meta.json"
    operator_manifest_path = metadata_dir / "operator_manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA is required to reproduce DPS compressed sensing permutation")
    device = torch.device(args.device)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for path in [manifest_path, generation_meta_path, operator_manifest_path]:
        backup_once(path, stamp)

    manifest = load_json(manifest_path)
    generation_meta = load_json(generation_meta_path)
    operator_manifest = load_json(operator_manifest_path)

    perm = make_dps_cs_perm(device)
    cs = WalshHadamardCS(CHANNELS, IMG_SIZE, CS_DIVISOR, perm)
    color_weight = torch.tensor([0.3333, 0.3334, 0.3333], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    cs_state = root / TASK_COMPRESSED_SENSING / "operator_state"
    color_state = root / TASK_COLORIZATION / "operator_state"
    save_tensor(cs_state / "perm.pt", perm)
    save_json_atomic(
        cs_state / "config.json",
        {
            "operator": "walsh_hadamard_compressed_sensing",
            "dps_task_alias": "cs_restoration",
            "dps_worker": "your path",
            "channels": CHANNELS,
            "img_size": IMG_SIZE,
            "ratio": CS_RATIO,
            "internal_divisor": CS_DIVISOR,
            "seed": SEED_BASE,
            "perm_path": str(cs_state / "perm.pt"),
            "measurement_shape": [1, CHANNELS * IMG_SIZE**2 // CS_DIVISOR],
            "deterministic_no_noise": True,
        },
    )
    save_tensor(color_state / "weight.pt", color_weight)
    save_json_atomic(
        color_state / "config.json",
        {
            "operator": "colorization_rgb_to_gray",
            "dps_worker": "your path",
            "weights": [0.3333, 0.3334, 0.3333],
            "formula": "sum_c x_c * weight_c",
            "measurement_shape": [1, 1, IMG_SIZE, IMG_SIZE],
            "deterministic_no_noise": True,
        },
    )

    operator_manifest.setdefault("tasks", {})[TASK_COMPRESSED_SENSING] = {
        "config": str(cs_state / "config.json"),
        "perm": str(cs_state / "perm.pt"),
        "perm_sha256": sha256_file(cs_state / "perm.pt"),
        "perm_tensor_sha256": tensor_sha256(perm),
        "dps_task_alias": "cs_restoration",
    }
    operator_manifest.setdefault("tasks", {})[TASK_COLORIZATION] = {
        "config": str(color_state / "config.json"),
        "weight": str(color_state / "weight.pt"),
        "weight_sha256": sha256_file(color_state / "weight.pt"),
        "weight_tensor_sha256": tensor_sha256(color_weight),
    }
    operator_manifest["extra_tasks_added_utc"] = stamp

    records = manifest.get("records", [])
    selected = [r for r in records if args.start <= int(r["idx"]) < args.end]
    if len(selected) != args.end - args.start:
        raise RuntimeError(f"expected {args.end - args.start} records, found {len(selected)}")

    for offset, record in enumerate(selected, 1):
        image_id = record["image_id"]
        clean_path = root / "clean" / f"{image_id}.pt"
        ref = torch.load(str(clean_path), map_location=device)
        with torch.no_grad():
            y_cs = cs.A(ref)
            y_color = (ref * color_weight).sum(dim=1, keepdim=True)
        save_deterministic_task(root, TASK_COMPRESSED_SENSING, image_id, y_cs, record)
        save_deterministic_task(root, TASK_COLORIZATION, image_id, y_color, record)
        if offset % 50 == 0 or offset == len(selected):
            print(f"extra_tasks generated {offset}/{len(selected)} image={image_id}", flush=True)

    for payload in (manifest, generation_meta):
        for task in EXTRA_TASKS:
            add_task_name(payload, task)
        add_note(payload, "Extra v2 task compressed_sensing stores the DPS CUDA randperm generated with seed 42; A loads perm.pt and never resamples.")
        add_note(payload, "Extra v2 task colorization stores the fixed RGB-to-gray weights [0.3333, 0.3334, 0.3333].")
        payload["extra_tasks_added_utc"] = stamp

    save_json_atomic(operator_manifest_path, operator_manifest)
    save_json_atomic(generation_meta_path, generation_meta)
    save_json_atomic(manifest_path, manifest)

    print("root", root)
    for task in EXTRA_TASKS:
        clean_count = len(list((root / task / "clean_degraded").glob("*.pt")))
        degraded_count = len(list((root / task / "degraded").glob("*.pt")))
        print(f"{task} clean_degraded={clean_count} degraded={degraded_count}")


if __name__ == "__main__":
    main()
