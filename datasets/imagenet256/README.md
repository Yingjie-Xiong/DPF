# DDPM ImageNet-1K Evaluation Subset

This directory records the exact 1,000 ImageNet validation images used by the
pixel-space DDPM experiments and the code that selected and loaded them.

## Selection Rule

The subset contains exactly one validation image from each of the 1,000
ImageNet-1K classes:

1. Sort the 1,000 WNID class directories lexicographically.
2. Sort the `*.JPEG` filenames inside each class directory.
3. Initialize `numpy.random.RandomState(42)` once.
4. For each class in sorted order, select one filename with
   `rng.choice(images, size=1, replace=False)`.

The random generator is not reset between classes. Consequently, reproducing
the subset requires the same sorted class order, sorted per-class filename
order, and one persistent `RandomState(42)` instance.

## Exact 1,000 Images

- `imagenet1000_manifest.json` is the authoritative manifest.
- `imagenet1000_manifest.csv` contains the same records in tabular form.
- Each record stores the experiment index, WNID, original ImageNet filename,
  path relative to the ImageNet root, source file size, and source SHA-256.
- The 1,000 records cover 1,000 distinct WNIDs, with exactly one image per
  class.

The original, pre-anonymization JSON manifest had SHA-256:

```text
c748392b5eef4e24b6b8fd4d7a6e21baf7dac3f0d8f558bbc01c45ba8963b29f
```

Only absolute machine paths were replaced with `your path/...` for anonymous
release. The sample order, relative paths, filenames, WNIDs, file sizes, and
per-image SHA-256 values were not changed.

## Image Preprocessing

Ground-truth tensors were produced with:

```text
PIL.Image.open(path).convert("RGB")
torchvision.transforms.Resize(256)
torchvision.transforms.CenterCrop(256)
torchvision.transforms.ToTensor()
torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
```

The resulting tensor has shape `[3, 256, 256]` and nominal range `[-1, 1]`.

## Files

- `build_imagenet1000_manifest.py`: original manifest construction logic.
- `prepare_data.py`: original stratified ImageNet loader and initial
  fixed-data preparation logic.
- `generate_dps_fixed_degradations_v2.py`: formal manifest-based tensor loader
  and fixed-degradation generator.
- `load_imagenet1000.py`: portable manifest loader added for the anonymous
  release. It resolves `relative_path` against a user-supplied ImageNet root.
- `imagenet1000_manifest.json`: authoritative 1,000-image record set.
- `imagenet1000_manifest.csv`: compact human-readable version of the record
  set.

## Loading the Exact Subset

Replace `your path/ImageNet` with the local ImageNet root that contains the
`val/<WNID>/*.JPEG` tree:

```bash
python load_imagenet1000.py \
  --imagenet-root "your path/ImageNet" \
  --verify-sha256 \
  --verify-all
```

Without `--verify-all`, the script loads the first and last records as a quick
integrity check. `--verify-sha256` verifies each source JPEG against the hash
stored in the manifest.

ImageNet is not redistributed with this source package. Users must obtain it
under the dataset's applicable access and licensing terms.
