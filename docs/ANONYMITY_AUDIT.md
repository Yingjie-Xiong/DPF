# Anonymous Source-Package Audit

## Scope

This audit covers the complete release: both implementations, all ten tasks,
fixed degradation-operator sources, exact dataset-selection manifests,
environment specifications, and project documentation. Model checkpoints,
datasets, generated measurements, restored images, metric outputs, caches,
and repository metadata are excluded.

## Path Sanitization

- Machine-specific Windows and Unix paths use the literal placeholder
  `your path`.
- Portable relative paths required by imports and launchers are retained.
- Portable interpreter shebangs and standard pseudo-devices are retained.
- Original experiment-source hashes are preserved in `SOURCE_LOCK.json`.
  Where path anonymization changes file bytes, the packaged-copy hash is
  recorded separately.

## Privacy Scan

The release verifier scans text files for user-directory paths, root-home
paths, private IPv4 addresses, email addresses, and private-key blocks. A
separate package-wide search also covered experiment host identifiers and
credential strings. No project-specific identity or machine information
remains.

Public URLs and author names inside vendored third-party source are retained
where needed for attribution and license provenance; they do not identify the
anonymous submission authors.

## Structural Validation

The release contains 442 files, including:

- 249 Python files;
- 43 JSON files;
- 46 shell scripts;
- 22 YAML files;
- 48 Markdown files.

The package verifier parses every Python and JSON file, checks both
implementations for the exact ten-task layout and one frozen configuration per
task, rejects binary experiment assets and cache files, scans for common
privacy leaks, and verifies the package-wide SHA-256 manifest.

All 46 shell scripts pass `bash -n` under GNU Bash 5.2.

The SD3.5 paper-alignment validators additionally confirm that all ten task
implementations use the Algorithm 1 core, adaptive corrected-endpoint
extrapolation, direct `t=0` output, and the single HDR-D configuration.
The DDPM and SD3.5 metric protocol locks separately verify the packaged PSNR,
SSIM, LPIPS, and FID evaluators against their recorded hashes.

## Reproduction Note

Before execution, replace each applicable `your path` placeholder with the
corresponding local model, dataset, degradation state, interpreter, code, or
output path. Environment-specific replacements should not be committed to a
double-blind release branch.
