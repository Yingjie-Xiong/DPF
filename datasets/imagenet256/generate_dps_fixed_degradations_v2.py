
#!/usr/bin/env python3
"""Generate DPS fixed degradation tensors v2.

v2 differs from v1 by saving the fixed operator state needed to reconstruct
A during optimization, not just y = A(x) + noise.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

sys.path.insert(0, 'your path/DPS')
os.chdir('your path/DPS')

from guided_diffusion.measurements import get_noise, get_operator
from guided_diffusion.jpeg_torch import jpeg_encode, jpeg_decode
from util.img_utils import mask_generator

SEED_BASE = 42
TASKS = [
    'super_resolution',
    'random_inpainting',
    'box_inpainting',
    'motion_deblur',
    'gaussian_deblur',
    'nonlinear_deblur',
    'phase_retrieval',
    'jpeg_restoration',
    'hdr_restoration',
]
NOISY_TASKS = {
    'super_resolution',
    'random_inpainting',
    'box_inpainting',
    'motion_deblur',
    'gaussian_deblur',
    'nonlinear_deblur',
    'phase_retrieval',
}


def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def tensor_stats(t: torch.Tensor):
    tc = t.detach().cpu()
    return {
        'shape': list(tc.shape),
        'dtype': str(tc.dtype),
        'min': float(tc.min()),
        'max': float(tc.max()),
        'mean': float(tc.mean()),
        'sha256': tensor_sha256(tc),
    }


def save_tensor(path: Path, tensor: torch.Tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor.detach().cpu(), path)


def save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def hardlink_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_manifest(path: Path):
    payload = json.loads(path.read_text(encoding='utf-8'))
    return payload, payload['records']


def build_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def load_clean_tensor(source_path: str, transform, device):
    img = Image.open(source_path).convert('RGB')
    return transform(img).unsqueeze(0).to(device)


def make_prepare_data_masks(ref_img, idx: int):
    # Matches eval_fixed/prepare_data.py order exactly: random mask first, box mask second.
    set_seed(SEED_BASE + idx)
    random_mask_gen = mask_generator(mask_type='random', mask_prob_range=(0.3, 0.7), image_size=256)
    box_mask_gen = mask_generator(mask_type='box', mask_len_range=(32, 128), image_size=256)
    rand_mask = random_mask_gen(ref_img)[:, 0, :, :].unsqueeze(0)
    box_mask = box_mask_gen(ref_img)[:, 0, :, :].unsqueeze(0)
    return rand_mask, box_mask


class JPEGOperator:
    def __init__(self, qf=10):
        self.qf = qf

    def forward(self, data, **kwargs):
        return jpeg_decode(jpeg_encode(data, self.qf), self.qf)


class HDROperator:
    def forward(self, data, **kwargs):
        return torch.clip(data / 0.5, -1, 1)


def nonlinear_forward_with_kernel(operator, data, random_kernel, skip_clamp=False):
    data01 = (data + 1.0) / 2.0
    blurred = operator.blur_model.adaptKernel(data01, kernel=random_kernel)
    out = blurred * 2.0 - 1.0
    if not skip_clamp:
        out = out.clamp(-1, 1)
    return out


def build_operators(device):
    set_seed(SEED_BASE)
    return {
        'super_resolution': get_operator(device=device, name='super_resolution', in_shape=(1, 3, 256, 256), scale_factor=4),
        'inpainting': get_operator(device=device, name='inpainting'),
        'motion_deblur': get_operator(device=device, name='motion_blur', kernel_size=61, intensity=0.5),
        'gaussian_deblur': get_operator(device=device, name='gaussian_blur', kernel_size=61, intensity=3.0),
        'nonlinear_deblur': get_operator(device=device, name='nonlinear_blur', opt_yml_path='your path/DPS/bkse/options/generate_blur/default.yml'),
        'phase_retrieval': get_operator(device=device, name='phase_retrieval', oversample=2.0),
        'jpeg_restoration': JPEGOperator(qf=10),
        'hdr_restoration': HDROperator(),
    }


def save_global_operator_state(out_dir: Path, operators):
    operator_manifest = {
        'version': 'v2',
        'seed_base': SEED_BASE,
        'tasks': {},
    }

    sr_dir = out_dir / 'super_resolution' / 'operator_state'
    sr_dir.mkdir(parents=True, exist_ok=True)
    torch.save(operators['super_resolution'].down_sample.state_dict(), sr_dir / 'resizer_state.pt')
    save_json(sr_dir / 'config.json', {'in_shape': [1, 3, 256, 256], 'scale_factor': 4, 'kernel': 'cubic', 'antialiasing': True})
    operator_manifest['tasks']['super_resolution'] = {
        'state': str(sr_dir / 'resizer_state.pt'),
        'state_sha256': sha256_file(sr_dir / 'resizer_state.pt'),
        'config': str(sr_dir / 'config.json'),
    }

    motion_dir = out_dir / 'motion_deblur' / 'operator_state'
    motion_dir.mkdir(parents=True, exist_ok=True)
    motion_kernel = torch.tensor(operators['motion_deblur'].kernel.kernelMatrix, dtype=torch.float32)
    save_tensor(motion_dir / 'kernel.pt', motion_kernel)
    save_json(motion_dir / 'config.json', {'operator': 'motion_blur', 'kernel_size': 61, 'intensity': 0.5, 'padding': 'reflect', 'groups': 3})
    operator_manifest['tasks']['motion_deblur'] = {'kernel': str(motion_dir / 'kernel.pt'), 'kernel_sha256': tensor_sha256(motion_kernel)}

    gaussian_dir = out_dir / 'gaussian_deblur' / 'operator_state'
    gaussian_dir.mkdir(parents=True, exist_ok=True)
    gaussian_kernel = operators['gaussian_deblur'].kernel.detach().cpu().float()
    save_tensor(gaussian_dir / 'kernel.pt', gaussian_kernel)
    save_json(gaussian_dir / 'config.json', {'operator': 'gaussian_blur', 'kernel_size': 61, 'intensity': 3.0, 'padding': 'reflect', 'groups': 3})
    operator_manifest['tasks']['gaussian_deblur'] = {'kernel': str(gaussian_dir / 'kernel.pt'), 'kernel_sha256': tensor_sha256(gaussian_kernel)}

    phase_dir = out_dir / 'phase_retrieval' / 'operator_state'
    save_json(phase_dir / 'config.json', {'operator': 'phase_retrieval', 'oversample': 2.0, 'pad': 64})
    operator_manifest['tasks']['phase_retrieval'] = {'config': str(phase_dir / 'config.json')}

    jpeg_dir = out_dir / 'jpeg_restoration' / 'operator_state'
    save_json(jpeg_dir / 'config.json', {'operator': 'jpeg_roundtrip', 'qf': 10, 'input_range': '[-1,1]'})
    operator_manifest['tasks']['jpeg_restoration'] = {'config': str(jpeg_dir / 'config.json')}

    hdr_dir = out_dir / 'hdr_restoration' / 'operator_state'
    save_json(hdr_dir / 'config.json', {'operator': 'hdr_saturation', 'formula': 'clip(x / 0.5, -1, 1)'})
    operator_manifest['tasks']['hdr_restoration'] = {'config': str(hdr_dir / 'config.json')}

    nonlinear_dir = out_dir / 'nonlinear_deblur' / 'operator_state'
    save_json(nonlinear_dir / 'config.json', {
        'operator': 'nonlinear_blur',
        'bkse_options': 'your path/DPS/bkse/options/generate_blur/default.yml',
        'pretrained': 'your path/DPS/bkse/experiments/pretrained/GOPRO_wVAE.pth',
        'random_kernel_shape': [1, 512, 2, 2],
        'random_kernel_scale': 1.2,
        'input_mapping': '[-1,1] -> [0,1], adaptKernel, then [0,1] -> [-1,1], clamp',
    })
    operator_manifest['tasks']['nonlinear_deblur'] = {'config': str(nonlinear_dir / 'config.json'), 'per_image_random_kernel_dir': str(nonlinear_dir / 'random_kernel')}

    for task in ['random_inpainting', 'box_inpainting']:
        state_dir = out_dir / task / 'operator_state'
        save_json(state_dir / 'config.json', {'operator': 'inpainting', 'formula': 'x * mask', 'mask_dir': str(state_dir / 'mask')})
        operator_manifest['tasks'][task] = {'config': str(state_dir / 'config.json'), 'per_image_mask_dir': str(state_dir / 'mask')}

    save_json(out_dir / 'metadata' / 'operator_manifest.json', operator_manifest)


def save_noisy_task(out_dir, task, image_id, y_clean, y, idx_record):
    noise = y - y_clean
    clean_path = out_dir / task / 'clean_degraded' / f'{image_id}.pt'
    degraded_path = out_dir / task / 'degraded' / f'{image_id}.pt'
    noise_path = out_dir / task / 'noise' / f'{image_id}.pt'
    save_tensor(clean_path, y_clean)
    save_tensor(degraded_path, y)
    save_tensor(noise_path, noise)
    idx_record['tasks'][task] = {
        'clean_degraded': tensor_stats(y_clean),
        'degraded': tensor_stats(y),
        'noise': tensor_stats(noise),
    }


def save_deterministic_task(out_dir, task, image_id, y, idx_record):
    clean_path = out_dir / task / 'clean_degraded' / f'{image_id}.pt'
    degraded_path = out_dir / task / 'degraded' / f'{image_id}.pt'
    save_tensor(clean_path, y)
    hardlink_or_copy(clean_path, degraded_path)
    idx_record['tasks'][task] = {
        'clean_degraded': tensor_stats(y),
        'degraded': tensor_stats(y),
        'deterministic_no_noise': True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='your path/output/imagenet1000_manifest.json')
    parser.add_argument('--out-dir', default='your path/output/dps_fixed_degradations_v2')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=1000)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--tasks', nargs='*', default=TASKS)
    args = parser.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'metadata').mkdir(parents=True, exist_ok=True)

    manifest_payload, records = load_manifest(Path(args.manifest))
    selected = records[args.start:args.end]
    transform = build_transform()
    operators = build_operators(device)
    gaussian_noiser = get_noise(name='gaussian', sigma=0.05)
    save_global_operator_state(out_dir, operators)

    run_meta = {
        'name': 'dps_fixed_degradations_v2',
        'source_manifest': args.manifest,
        'source_manifest_sha256': sha256_file(Path(args.manifest)),
        'start': args.start,
        'end': args.end,
        'num_records': len(selected),
        'tasks': args.tasks,
        'seed_base': SEED_BASE,
        'device': str(device),
        'noisy_tasks': sorted(NOISY_TASKS),
        'notes': [
            'Generated on DPS original server/environment.',
            'v2 saves operator_state so A can be reconstructed during optimization.',
            'Inpainting mask generation order matches eval_fixed/prepare_data.py: random first, box second.',
            'For nonlinear_deblur, per-image random_kernel is saved and must be reused for A(x_hat).',
            'For noisy tasks, degraded = clean_degraded + saved noise. During optimization compare A(x_hat) to degraded; do not resample noise.',
        ],
    }
    save_json(out_dir / 'metadata' / 'generation_meta.json', run_meta)

    records_out = []
    for rec in selected:
        idx = int(rec['idx'])
        image_id = rec['image_id']
        source_path = rec['source_path']
        set_seed(SEED_BASE + idx)
        ref = load_clean_tensor(source_path, transform, device)

        save_tensor(out_dir / 'clean' / f'{image_id}.pt', ref)
        rand_mask, box_mask = make_prepare_data_masks(ref, idx)

        idx_record = {
            'idx': idx,
            'image_id': image_id,
            'source_path': source_path,
            'source_sha256': rec.get('sha256'),
            'clean': tensor_stats(ref),
            'tasks': {},
        }

        if 'super_resolution' in args.tasks:
            y_clean = operators['super_resolution'].forward(ref)
            set_seed(SEED_BASE + idx)
            y = gaussian_noiser(y_clean)
            save_noisy_task(out_dir, 'super_resolution', image_id, y_clean, y, idx_record)

        if 'random_inpainting' in args.tasks:
            state_path = out_dir / 'random_inpainting' / 'operator_state' / 'mask' / f'{image_id}.pt'
            save_tensor(state_path, rand_mask)
            y_clean = operators['inpainting'].forward(ref, mask=rand_mask)
            set_seed(SEED_BASE + idx)
            y = gaussian_noiser(y_clean)
            save_noisy_task(out_dir, 'random_inpainting', image_id, y_clean, y, idx_record)
            idx_record['tasks']['random_inpainting']['mask'] = tensor_stats(rand_mask)

        if 'box_inpainting' in args.tasks:
            state_path = out_dir / 'box_inpainting' / 'operator_state' / 'mask' / f'{image_id}.pt'
            save_tensor(state_path, box_mask)
            y_clean = operators['inpainting'].forward(ref, mask=box_mask)
            set_seed(SEED_BASE + idx)
            y = gaussian_noiser(y_clean)
            save_noisy_task(out_dir, 'box_inpainting', image_id, y_clean, y, idx_record)
            idx_record['tasks']['box_inpainting']['mask'] = tensor_stats(box_mask)

        if 'motion_deblur' in args.tasks:
            set_seed(SEED_BASE + idx)
            y_clean = operators['motion_deblur'].forward(ref)
            y = gaussian_noiser(y_clean)
            save_noisy_task(out_dir, 'motion_deblur', image_id, y_clean, y, idx_record)

        if 'gaussian_deblur' in args.tasks:
            set_seed(SEED_BASE + idx)
            y_clean = operators['gaussian_deblur'].forward(ref)
            y = gaussian_noiser(y_clean)
            save_noisy_task(out_dir, 'gaussian_deblur', image_id, y_clean, y, idx_record)

        if 'nonlinear_deblur' in args.tasks:
            set_seed(SEED_BASE + idx)
            random_kernel = torch.randn(1, 512, 2, 2, device=device) * 1.2
            state_path = out_dir / 'nonlinear_deblur' / 'operator_state' / 'random_kernel' / f'{image_id}.pt'
            save_tensor(state_path, random_kernel)
            y_clean = nonlinear_forward_with_kernel(operators['nonlinear_deblur'], ref, random_kernel)
            y = gaussian_noiser(y_clean)
            save_noisy_task(out_dir, 'nonlinear_deblur', image_id, y_clean, y, idx_record)
            idx_record['tasks']['nonlinear_deblur']['random_kernel'] = tensor_stats(random_kernel)

        if 'phase_retrieval' in args.tasks:
            set_seed(SEED_BASE + idx)
            y_clean = operators['phase_retrieval'].forward(ref)
            y = gaussian_noiser(y_clean)
            save_noisy_task(out_dir, 'phase_retrieval', image_id, y_clean, y, idx_record)

        if 'jpeg_restoration' in args.tasks:
            y = operators['jpeg_restoration'].forward(ref)
            save_deterministic_task(out_dir, 'jpeg_restoration', image_id, y, idx_record)

        if 'hdr_restoration' in args.tasks:
            y = operators['hdr_restoration'].forward(ref)
            save_deterministic_task(out_dir, 'hdr_restoration', image_id, y, idx_record)

        records_out.append(idx_record)
        if (len(records_out) % 10 == 0) or len(records_out) == len(selected):
            print(f'generated {len(records_out)}/{len(selected)} idx={image_id}', flush=True)

    manifest_out = {
        **run_meta,
        'records': records_out,
    }
    save_json(out_dir / 'metadata' / f'tensor_manifest_{args.start:05d}_{args.end:05d}.json', manifest_out)
    print('output_dir', out_dir)
    print('records', len(records_out))


if __name__ == '__main__':
    main()
