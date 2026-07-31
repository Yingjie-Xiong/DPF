# SD3.5 FFHQ768 Evaluation Subset

This directory records the exact 1,000 FFHQ images used by the
SD3.5-Medium experiments, their selection rule, the 1024-to-768 preparation
pipeline, and the formal runtime loader.

## Selection

The source index range is FFHQ `60000` through `69999`.

1. Validation subset: select 500 indices with
   `sorted(random.Random(20260705).sample(range(60000, 70000), 500))`.
2. Held-out subset: remove those 500 indices, then select 500 indices from the
   remaining 9,500 with `random.Random(20260706)`, again sorting the result.
3. The two subsets are merged without retaining a validation/test distinction
   in the formal benchmark.
4. Formal experiment order is lexicographic PNG filename order.

The source images were obtained from the lossless FFHQ WebDataset mirror
`gaunernst/ffhq-1024-wds`. FFHQ images are not redistributed in this source
package.

## Preprocessing

Every selected 1024x1024 image is processed as follows:

```python
with Image.open(source) as image:
    image = image.convert("RGB")
    image = image.resize((768, 768), Image.Resampling.LANCZOS)
    image.save(destination, format="PNG", compress_level=4)
```

This procedure was replayed against the formal files and reproduces their
pixels and PNG SHA-256 values.

At runtime, no additional resize or crop is performed. The loader requires
an RGB 768x768 image and converts it to a float32 BCHW tensor in `[-1, 1]`:

```python
array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
```

## Files

- `sample_ffhq_subsets.py`: exact seeded selection and download logic.
- `prepare_ffhq768.py`: exact RGB/LANCZOS/PNG preparation pipeline.
- `load_ffhq768.py`: formal sorted loader and integrity checker.
- `build_ffhq768_manifest.py`: builds the per-image integrity manifest.
- `validation_selected_indices.json`: exact first 500 indices.
- `held_out_selected_indices.json`: exact non-overlapping second 500 indices.
- `ffhq768_manifest.json`: authoritative formal order, source/prepared sizes,
  and SHA-256 hashes for all 1,000 images.
- `ffhq768_server_manifest.json`: anonymized copy of the manifest stored with
  the formal server dataset.

## Reproduction

Download the selected 1024x1024 images:

```bash
python sample_ffhq_subsets.py --output-root "your path/FFHQ"
```

Prepare the exact 768x768 set:

```bash
python prepare_ffhq768.py \
  --source-root "your path/FFHQ" \
  --output-root "your path/FFHQ768"
```

Verify the prepared files against the released manifest:

```bash
python load_ffhq768.py \
  --data-root "your path/FFHQ768" \
  --verify-sha256 \
  --verify-all
```

The original server-side dataset manifest had SHA-256:

```text
5e14d3b343c6ebee925bf94674cdacab6ce0fde14883987d484c7ed190d6a828
```

Absolute machine paths in the released copy were replaced with
`your path/...`; indices, filenames, subset membership, image dimensions, and
formal ordering were not changed.
