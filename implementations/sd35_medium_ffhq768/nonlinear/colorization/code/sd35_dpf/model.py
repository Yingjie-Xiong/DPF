from __future__ import annotations

import copy
import gc
from pathlib import Path
from typing import Callable

import torch
from diffusers import StableDiffusion3Pipeline


def uniform_finite_flow_schedule(
    steps: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return N positive uniform flow levels plus the clean endpoint.

    The singular training endpoint s=1 is excluded. For N=5 this produces
    [5/6, 4/6, 3/6, 2/6, 1/6, 0], i.e. five model/transport steps selected
    in native SD3.5 flow time before any DPF time conversion.
    """
    if steps <= 0:
        raise ValueError("steps must be positive")
    return torch.arange(steps, -1, -1, device=device, dtype=dtype) / float(steps + 1)


class SD35CleanPredictor:
    """SD3.5 flow-to-clean adapter with a deterministic SD3 VAE mapping."""

    def __init__(
        self,
        model_path: str | Path,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        guidance_scale: float = 1.0,
        device: str | torch.device = "cuda:0",
        model_dtype: torch.dtype = torch.bfloat16,
        max_sequence_length: int = 256,
    ) -> None:
        self.model_path = str(model_path)
        self.prompt = prompt.strip()
        self.negative_prompt = (negative_prompt or "").strip()
        self.guidance_scale = float(guidance_scale)
        if self.guidance_scale < 1.0:
            raise ValueError("guidance_scale must be at least 1")
        self.device = torch.device(device)
        self.model_dtype = model_dtype

        pipe = StableDiffusion3Pipeline.from_pretrained(
            self.model_path,
            torch_dtype=model_dtype,
            local_files_only=True,
        )
        pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        pipe._guidance_scale = self.guidance_scale
        pipe._clip_skip = None
        pipe._joint_attention_kwargs = None

        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = pipe.encode_prompt(
            prompt=self.prompt,
            prompt_2=self.prompt,
            prompt_3=self.prompt,
            negative_prompt=self.negative_prompt,
            negative_prompt_2=self.negative_prompt,
            negative_prompt_3=self.negative_prompt,
            do_classifier_free_guidance=self.guidance_scale > 1.0,
            device=self.device,
            num_images_per_prompt=1,
            max_sequence_length=max_sequence_length,
        )

        self.prompt_embeds = prompt_embeds.detach().to(self.device, dtype=model_dtype)
        self.pooled_prompt_embeds = pooled_prompt_embeds.detach().to(
            self.device, dtype=model_dtype
        )
        self.negative_prompt_embeds = (
            None
            if negative_prompt_embeds is None
            else negative_prompt_embeds.detach().to(self.device, dtype=model_dtype)
        )
        self.negative_pooled_prompt_embeds = (
            None
            if negative_pooled_prompt_embeds is None
            else negative_pooled_prompt_embeds.detach().to(
                self.device, dtype=model_dtype
            )
        )
        self.transformer = pipe.transformer.eval()
        self.transformer.requires_grad_(False)
        self.vae = pipe.vae.eval().to(self.device, dtype=torch.float32)
        self.vae.requires_grad_(False)
        self.num_train_timesteps = int(pipe.scheduler.config.num_train_timesteps)
        self.scheduler_shift = float(pipe.scheduler.config.get("shift", 1.0))
        self.scheduler = copy.deepcopy(pipe.scheduler)
        self.last_schedule_shift = self.scheduler_shift
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.scaling_factor = float(self.vae.config.scaling_factor)
        self.shift_factor = float(self.vae.config.shift_factor)

        # Text is fixed and already encoded. Release all three text encoders.
        for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            module = getattr(pipe, name, None)
            if module is not None:
                module.to("cpu")
                setattr(pipe, name, None)
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @property
    def latent_channels(self) -> int:
        return int(self.transformer.config.in_channels)

    def flow_schedule(
        self,
        steps: int,
        *,
        mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return paired flow times and transformer timesteps, plus terminal zero."""
        if mode == "custom_finite":
            self.last_schedule_shift = self.scheduler_shift
            flow_times = uniform_finite_flow_schedule(steps, device=self.device)
            model_timesteps = flow_times * float(self.num_train_timesteps)
            return flow_times, model_timesteps
        if mode not in {"scheduler_finite", "flowdps_finite"}:
            raise ValueError(f"unsupported schedule mode: {mode}")

        if mode == "flowdps_finite":
            # Recent Diffusers versions cache shift outside config, so rebuild
            # the scheduler instead of mutating scheduler.config.shift in place.
            scheduler = type(self.scheduler).from_config(
                self.scheduler.config,
                shift=4.0,
            )
            self.last_schedule_shift = 4.0
        else:
            scheduler = copy.deepcopy(self.scheduler)
            self.last_schedule_shift = self.scheduler_shift
        scheduler.set_timesteps(num_inference_steps=steps + 1, device=self.device)
        paired_sigmas = scheduler.sigmas[:-1].to(self.device, dtype=torch.float32)
        paired_timesteps = scheduler.timesteps.to(self.device, dtype=torch.float32)
        if paired_sigmas.numel() != paired_timesteps.numel():
            raise RuntimeError("scheduler sigma/timestep pair count mismatch")
        valid = (paired_sigmas < 1.0 - 1.0e-7) & (paired_sigmas > 0.0)
        finite_sigmas = paired_sigmas[valid]
        finite_timesteps = paired_timesteps[valid]
        if finite_sigmas.numel() < steps:
            raise RuntimeError(
                f"scheduler produced only {finite_sigmas.numel()} finite positive levels; "
                f"need {steps}"
            )
        finite_sigmas = finite_sigmas[:steps]
        finite_timesteps = finite_timesteps[:steps]
        flow_times = torch.cat([finite_sigmas, finite_sigmas.new_zeros(1)])
        model_timesteps = torch.cat(
            [finite_timesteps, finite_timesteps.new_zeros(1)]
        )
        if not bool(torch.all(flow_times[:-1] > flow_times[1:])):
            raise RuntimeError(f"scheduler finite flow levels are not decreasing: {flow_times}")
        return flow_times, model_timesteps

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Deterministic E_SD3 using posterior mode and SD3 scale/shift."""
        image = image.to(self.device, dtype=torch.float32)
        with torch.no_grad():
            latent_vae = self.vae.encode(image).latent_dist.mode()
            latent = (latent_vae - self.shift_factor) * self.scaling_factor
        return latent.float()

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Differentiable D_SD3. Do not clamp inside the observation map."""
        latent_vae = latent.float() / self.scaling_factor + self.shift_factor
        return self.vae.decode(latent_vae, return_dict=False)[0].float()

    def clean_prediction(
        self,
        zbar_sigma: torch.Tensor,
        s: float | torch.Tensor,
        model_timestep: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map additive state z0 + sigma*eps to the SD3.5 clean endpoint.

        x_s = (1-s) zbar, v_theta ~= eps-z0, and z0_hat = x_s-s*v_theta.
        For guidance_scale > 1, conditional and negative branches are evaluated
        sequentially to keep the 768x768 peak memory within a 24 GB device.
        """
        s_value = float(torch.as_tensor(s).detach().cpu())
        if abs(s_value) < 1e-12:
            return zbar_sigma.float()
        if not 0.0 < s_value < 1.0:
            raise ValueError(f"flow time must lie in [0,1), got {s_value}")

        s_model = torch.tensor(s_value, device=self.device, dtype=self.model_dtype)
        x_s = (1.0 - s_model) * zbar_sigma.to(self.device, dtype=self.model_dtype)
        timestep_value = (
            s_value * self.num_train_timesteps
            if model_timestep is None
            else float(torch.as_tensor(model_timestep).detach().cpu())
        )
        timestep = torch.full(
            (x_s.shape[0],),
            timestep_value,
            device=self.device,
            dtype=torch.float32,
        )
        conditional_velocity = self.transformer(
            hidden_states=x_s,
            timestep=timestep,
            encoder_hidden_states=self.prompt_embeds.expand(x_s.shape[0], -1, -1),
            pooled_projections=self.pooled_prompt_embeds.expand(x_s.shape[0], -1),
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]
        if self.guidance_scale > 1.0:
            if (
                self.negative_prompt_embeds is None
                or self.negative_pooled_prompt_embeds is None
            ):
                raise RuntimeError("CFG requested without negative prompt embeddings")
            negative_velocity = self.transformer(
                hidden_states=x_s,
                timestep=timestep,
                encoder_hidden_states=self.negative_prompt_embeds.expand(
                    x_s.shape[0], -1, -1
                ),
                pooled_projections=self.negative_pooled_prompt_embeds.expand(
                    x_s.shape[0], -1
                ),
                joint_attention_kwargs=None,
                return_dict=False,
            )[0]
            velocity = negative_velocity + self.guidance_scale * (
                conditional_velocity - negative_velocity
            )
        else:
            velocity = conditional_velocity
        return (x_s - s_model * velocity).float()

    def clean_jvp(
        self,
        zbar_sigma: torch.Tensor,
        direction: torch.Tensor,
        s: float | torch.Tensor,
        model_timestep: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        base = zbar_sigma.detach().float().requires_grad_(True)
        tangent = direction.detach().float()
        # autograd.functional.jvp uses a reverse-over-reverse construction.
        # Flash SDPA has no second derivative in torch 2.5, so this diagnostic
        # branch deliberately selects the math kernel. The benchmark default
        # is central FD, which keeps memory-efficient Flash Attention enabled.
        with torch.enable_grad(), torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_math=True,
            enable_mem_efficient=False,
        ):
            _, response = torch.autograd.functional.jvp(
                lambda value: self.clean_prediction(value, s, model_timestep),
                base,
                tangent,
                create_graph=False,
                strict=False,
            )
        return response.detach().float()

    def clean_fd(
        self,
        zbar_sigma: torch.Tensor,
        direction: torch.Tensor,
        s: float | torch.Tensor,
        *,
        perturbation_rms: float,
        model_timestep: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        tangent = direction.detach().float()
        rms = tangent.square().mean().sqrt()
        if float(rms) < 1e-20:
            return torch.zeros_like(tangent)
        step = float(perturbation_rms) / float(rms)
        with torch.no_grad():
            plus = self.clean_prediction(
                zbar_sigma + step * tangent, s, model_timestep
            )
            minus = self.clean_prediction(
                zbar_sigma - step * tangent, s, model_timestep
            )
        return ((plus - minus) / (2.0 * step)).float()

    def clean_fd_xs(
        self,
        zbar_sigma: torch.Tensor,
        direction: torch.Tensor,
        s: float | torch.Tensor,
        *,
        perturbation_rms_xs: float,
        model_timestep: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Estimate d clean / d zbar with a BF16-resolvable x_s perturbation.

        SD3 receives x_s=(1-s)zbar. A fixed perturbation in additive zbar
        coordinates collapses under BF16 quantization when s is close to one.
        This routine fixes the perturbation RMS after that coordinate change,
        while its denominator remains the corresponding zbar step, so the
        returned action is still the Jacobian with respect to zbar.
        """
        tangent = direction.detach().float()
        tangent_rms = tangent.square().mean().sqrt()
        if float(tangent_rms) < 1e-20:
            return torch.zeros_like(tangent)
        s_value = float(torch.as_tensor(s).detach().cpu())
        one_minus_s = 1.0 - s_value
        if one_minus_s <= 0.0:
            raise ValueError(f"flow time must be below one, got {s_value}")
        step_zbar = float(perturbation_rms_xs) / (
            one_minus_s * float(tangent_rms)
        )
        with torch.no_grad():
            plus = self.clean_prediction(
                zbar_sigma + step_zbar * tangent, s, model_timestep
            )
            minus = self.clean_prediction(
                zbar_sigma - step_zbar * tangent, s, model_timestep
            )
        return ((plus - minus) / (2.0 * step_zbar)).float()

    def clean_map(
        self,
        s: float | torch.Tensor,
        model_timestep: float | torch.Tensor | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda value: self.clean_prediction(value, s, model_timestep)
