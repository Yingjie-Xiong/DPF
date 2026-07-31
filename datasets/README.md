# Dataset Preparation

This directory records the exact evaluation subsets and deterministic image
preprocessing used by the experiments.

- `imagenet256`: one ImageNet validation image from each of 1,000 classes,
  including the exact manifest and 256x256 preprocessing code.
- `ffhq768`: the exact 1,000 FFHQ indices, 1024-to-768 LANCZOS preparation
  code, formal ordering, and per-file integrity hashes.

The datasets themselves are not redistributed. Follow the README in the
selected subdirectory after obtaining the dataset under its applicable terms.
