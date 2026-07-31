"""Minimal pixel-space DDPM model adapter required by the DPF runners."""

import warnings

import torch
import torch.nn as nn

from ddpm.unet import create_model
from precond import VPPrecond


_MODELS = {}


def register_model(name):
    def wrapper(cls):
        if name in _MODELS and _MODELS[name] is not cls:
            warnings.warn(f"Model '{name}' is already registered.", UserWarning)
        _MODELS[name] = cls
        return cls

    return wrapper


def get_model(name, **kwargs):
    if name not in _MODELS:
        raise NameError(f"Model '{name}' is not registered.")
    return _MODELS[name](**kwargs)


class DiffusionModel(nn.Module):
    def score(self, x, sigma):
        return (self.tweedie(x, sigma) - x) / sigma.square()

    def get_in_shape(self):
        raise NotImplementedError


@register_model("ddpm")
class DDPM(DiffusionModel):
    def __init__(self, model_config, device="cuda", requires_grad=False):
        super().__init__()
        network = create_model(**model_config)
        self.model = VPPrecond(
            model=network,
            conditional=model_config["class_cond"],
            learn_sigma=model_config["learn_sigma"],
        ).to(device)
        self.model.eval()
        self.model.requires_grad_(requires_grad)
        self.image_size = model_config["image_size"]

    def tweedie(self, x, sigma):
        sigma = torch.as_tensor(sigma, device=x.device)
        return self.model(x, sigma)

    def get_in_shape(self):
        return (3, self.image_size, self.image_size)
