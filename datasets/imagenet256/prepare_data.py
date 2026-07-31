"""Pre-generate one image per ImageNet class and its fixed degradations."""

import os
import sys
sys.path.insert(0, 'your path/DPS')

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

from guided_diffusion.measurements import get_operator
from util.img_utils import mask_generator, clear_color

# Fixed seeds
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = 'cuda:0'
DATA_ROOT = 'your path/ImageNet'
OUT_DIR = 'your path/output/data'


class StratifiedImageNet:
    """Sample exactly `per_class` images from each ImageNet class (seed=42)."""

    def __init__(self, root, per_class=1):
        val_dir = os.path.join(root, 'val')
        classes = sorted(os.listdir(val_dir))
        classes = [c for c in classes if os.path.isdir(os.path.join(val_dir, c))]

        rng = np.random.RandomState(42)
        self.samples = []
        for cls in classes:
            cls_dir = os.path.join(val_dir, cls)
            images = sorted([img for img in os.listdir(cls_dir) if img.endswith('.JPEG')])
            selected = rng.choice(images, size=min(per_class, len(images)), replace=False)
            for img in selected:
                self.samples.append(os.path.join(cls_dir, img))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path = self.samples[idx]
        img = Image.open(path).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        return transform(img), path


def main():
    print("Loading dataset...")
    dataset = StratifiedImageNet(DATA_ROOT, per_class=1)
    print(f"Total images: {len(dataset)}")

    sr_operator = get_operator(device=DEVICE, name='super_resolution',
                               in_shape=(1, 3, 256, 256), scale_factor=4)
    inpaint_operator = get_operator(device=DEVICE, name='inpainting')
    random_mask_gen = mask_generator(mask_type='random', mask_prob_range=(0.3, 0.7), image_size=256)
    box_mask_gen = mask_generator(mask_type='box', mask_len_range=(32, 128), image_size=256)

    for idx in range(len(dataset)):
        # Reset seed per image for deterministic mask/noise generation
        seed = 42 + idx
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        ref_img, img_path = dataset[idx]
        ref_img = ref_img.unsqueeze(0).to(DEVICE)
        fname = f'{idx:05d}.png'

        # Save original
        plt.imsave(os.path.join(OUT_DIR, 'original', fname), clear_color(ref_img))

        # SR degraded
        sr_y = sr_operator.forward(ref_img)
        plt.imsave(os.path.join(OUT_DIR, 'sr_degraded', fname), clear_color(sr_y))

        # Random inpainting
        rand_mask = random_mask_gen(ref_img)
        rand_mask_sq = rand_mask[:, 0, :, :].unsqueeze(dim=0)
        rand_y = inpaint_operator.forward(ref_img, mask=rand_mask_sq)
        plt.imsave(os.path.join(OUT_DIR, 'random_inp_degraded', fname), clear_color(rand_y))
        torch.save(rand_mask_sq.cpu(), os.path.join(OUT_DIR, 'random_inp_mask', f'{idx:05d}.pt'))

        # Box inpainting
        box_mask = box_mask_gen(ref_img)
        box_mask_sq = box_mask[:, 0, :, :].unsqueeze(dim=0)
        box_y = inpaint_operator.forward(ref_img, mask=box_mask_sq)
        plt.imsave(os.path.join(OUT_DIR, 'box_inp_degraded', fname), clear_color(box_y))
        torch.save(box_mask_sq.cpu(), os.path.join(OUT_DIR, 'box_inp_mask', f'{idx:05d}.pt'))

        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(dataset)} images")

    print(f"Done. All data saved to {OUT_DIR}")


if __name__ == '__main__':
    main()
