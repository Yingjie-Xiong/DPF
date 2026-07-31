# DDPM Runtime Provenance

The ImageNet-256 task runners are self-contained at the source-code level.
They do not import a separate DMPlug or DAPS checkout.

The following runtime files were vendored from the exact experiment-runtime
snapshot used for the pixel-space DDPM evaluation:

| Packaged file | Reference snapshot SHA-256 |
|---|---|
| `eval.py` | `7be251df164d9afcffac69bc4175b30ff6e1cc95f9c0ce4aecf127652235c30e` |
| `precond.py` | `9181953201680fb39ed1ba027c1858865407b6fe974aeb86892b9ad1ec2564e2` |
| `ddpm/unet.py` | `ff5e096444c9b76325619d55927f94cf3233d32048ffc6a948cb0fbbde205af8` |
| `ddpm/nn.py` | `d305e0b0a61b482b3d247103c5c121965e50d960104c8e4f555b0eb1df474f13` |
| `ddpm/fp16_util.py` | `b845f44ab2b603c03f3a5264cc2928dba98b042cde0b1c570bc56c5f2e42a457` |
| `configs/model/imagenet256ddpm.yaml` | `4af419ca10c93c399c06e4400af8c524675ccbb6b3b68204406a10b315da033c` |

`model.py` is the DDPM-only extraction of the experiment runtime's model
registry and adapter. Unrelated latent-diffusion and Stable Diffusion model
classes were intentionally omitted. `matrix_free.py` contains only the VJP and
PCG helpers required by the paper super-resolution runner.

For release safety, `ddpm/unet.py` was changed to fail explicitly when the
checkpoint is absent instead of silently using random weights, and the YAML
checkpoint field was anonymized to `your path`. Packaged-file hashes after
these release changes are covered by the repository-level
`MANIFEST_SHA256.txt`.
