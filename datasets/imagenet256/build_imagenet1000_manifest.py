
#!/usr/bin/env python3
"""Build the fixed ImageNet-1000 manifest used by DPS eval_fixed.

Selection rule copied from eval_fixed/prepare_data.py:
- root: your path/ImageNet/val
- sorted class folders
- sorted JPEG filenames inside each class
- np.random.RandomState(42)
- one image per class
"""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

IMAGENET_ROOT = Path('your path/ImageNet')
VAL_DIR = IMAGENET_ROOT / 'val'
OUT_DIR = Path('your path/output')
SEED = 42
PER_CLASS = 1

TRANSFORM = [
    'PIL.Image.open(path).convert("RGB")',
    'torchvision.transforms.Resize(256)',
    'torchvision.transforms.CenterCrop(256)',
    'torchvision.transforms.ToTensor()',
    'torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))',
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def build_records():
    classes = sorted([
        p.name for p in VAL_DIR.iterdir()
        if p.is_dir()
    ])
    rng = np.random.RandomState(SEED)
    records = []

    for class_index, wnid in enumerate(classes):
        cls_dir = VAL_DIR / wnid
        images = sorted([
            p.name for p in cls_dir.iterdir()
            if p.name.endswith('.JPEG')
        ])
        selected = rng.choice(images, size=min(PER_CLASS, len(images)), replace=False)
        for selected_name in selected:
            path = cls_dir / str(selected_name)
            records.append({
                'idx': len(records),
                'image_id': f'{len(records):05d}',
                'class_index': class_index,
                'wnid': wnid,
                'filename': path.name,
                'relative_path': str(path.relative_to(IMAGENET_ROOT)),
                'source_path': str(path),
                'size_bytes': path.stat().st_size,
                'sha256': sha256_file(path),
            })
    return classes, records


def main():
    if not VAL_DIR.exists():
        raise FileNotFoundError(VAL_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    classes, records = build_records()
    if len(classes) != 1000:
        raise RuntimeError(f'Expected 1000 classes, got {len(classes)}')
    if len(records) != 1000:
        raise RuntimeError(f'Expected 1000 selected images, got {len(records)}')
    missing = [r['source_path'] for r in records if not Path(r['source_path']).exists()]
    if missing:
        raise RuntimeError(f'Missing source images: {missing[:5]}')

    payload = {
        'name': 'dps_eval_fixed_imagenet1000',
        'created_by': 'build_imagenet1000_manifest.py',
        'imagenet_root': str(IMAGENET_ROOT),
        'val_dir': str(VAL_DIR),
        'seed': SEED,
        'per_class': PER_CLASS,
        'class_order': 'sorted wnid directory names',
        'image_order_per_class': 'sorted *.JPEG filenames',
        'selection': 'np.random.RandomState(42).choice(images, size=1, replace=False) per class',
        'transform_for_tensor_truth': TRANSFORM,
        'notes': [
            'Use source_path plus transform_for_tensor_truth as the clean ground truth tensor.',
            'Do not use eval_fixed/data/original or eval_fixed/results/*/original as tensor truth; those PNGs were saved via clear_color min-max normalization and may be re-saved.',
        ],
        'num_classes': len(classes),
        'num_images': len(records),
        'records': records,
    }

    json_path = OUT_DIR / 'imagenet1000_manifest.json'
    csv_path = OUT_DIR / 'imagenet1000_manifest.csv'
    with json_path.open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(json_path)
    print(csv_path)
    print('num_classes', len(classes))
    print('num_images', len(records))
    print('first', records[0])
    print('last', records[-1])


if __name__ == '__main__':
    main()

