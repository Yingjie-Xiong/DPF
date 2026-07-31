#!/usr/bin/env python3
"""Load the fixed 1,000-image ImageNet validation subset from its manifest."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_transform():
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


class ImageNet1000ManifestDataset(Dataset):
    def __init__(
        self,
        imagenet_root,
        manifest_path,
        verify_sha256=False,
        transform=None,
    ):
        self.imagenet_root = Path(imagenet_root)
        self.manifest_path = Path(manifest_path)
        self.verify_sha256 = verify_sha256
        self.transform = transform or build_transform()

        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.records = payload["records"]
        if len(self.records) != 1000:
            raise RuntimeError(
                f"Expected 1,000 manifest records, got {len(self.records)}"
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = self.imagenet_root / record["relative_path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if self.verify_sha256:
            actual = sha256_file(path)
            if actual != record["sha256"]:
                raise RuntimeError(
                    f"SHA-256 mismatch for {path}: {actual} != {record['sha256']}"
                )

        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        return tensor, record


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenet-root", required=True)
    parser.add_argument(
        "--manifest",
        default=str(Path(__file__).with_name("imagenet1000_manifest.json")),
    )
    parser.add_argument("--verify-sha256", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = ImageNet1000ManifestDataset(
        imagenet_root=args.imagenet_root,
        manifest_path=args.manifest,
        verify_sha256=args.verify_sha256,
    )
    indices = range(len(dataset)) if args.verify_all else [0, len(dataset) - 1]
    for index in indices:
        tensor, record = dataset[index]
        print(
            index,
            record["image_id"],
            record["wnid"],
            record["filename"],
            tuple(tensor.shape),
            float(tensor.min()),
            float(tensor.max()),
        )


if __name__ == "__main__":
    main()
