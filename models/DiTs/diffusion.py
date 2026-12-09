#!/usr/bin/env python3

"""
CogVideoX diffusion helpers: VAE encoding and decoding, forward noising
(Gaussian or DDIM inversion), DDIM denoising, noise-level statistics, and
Transformer conditioning inputs.

Latents that move between noising and denoising are kept in float32; only
the Transformer input is cast to the model dtype. DDIM inversion and DDIM
denoising share one timestep grid (see get_ddim_step_size), so each
inversion step is the exact mirror of a denoising step.

These functions use the pipeline's own VAE, scheduler, and text encoder, so
latents and noise levels match what the Transformer saw during training.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from PIL import Image
from diffusers import CogVideoXPipeline
from diffusers.utils.torch_utils import randn_tensor
from tqdm.auto import tqdm


def encode_video(
    pipe: CogVideoXPipeline,
    video: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Encode a preprocessed video into Transformer-ready latents.

    Args:
        video: (batch, 3, frames, H, W) tensor in [-1, 1], as returned by
            video_processing.preprocess_video.

    Returns:
        Latents of shape (batch, latent_frames, channels, H / 8, W / 8).
    """
    vae = pipe.vae
    video = video.to(device=pipe._execution_device, dtype=vae.dtype)

    #latents = vae.encode(video).latent_dist.sample(generator)
    latents = vae.encode(video).latent_dist.mode()

    if getattr(vae.config, "invert_scale_latents", False):
        latents = latents / vae.config.scaling_factor
    else:
        latents = latents * vae.config.scaling_factor

    # (batch, channels, frames, H, W) -> (batch, frames, channels, H, W)
    return latents.permute(0, 2, 1, 3, 4).contiguous()


def add_noise(
    scheduler,
    latents: torch.Tensor,
    timestep: Union[int, Sequence[int], torch.Tensor],
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample x_t ~ q(x_t | x_0) at the given diffusion timestep.

    Args:
        timestep: A single timestep shared by the whole batch, or one
            timestep per batch element. Must lie in
            [0, scheduler.config.num_train_timesteps).

    Returns:
        (noisy_latents, noise, timesteps), where noisy_latents is float32
        (the same precision as add_inverse_DDIM_noise) and timesteps has
        shape (batch,).
    """
    batch_size = latents.shape[0]
    num_train_timesteps = scheduler.config.num_train_timesteps

    timesteps = torch.as_tensor(
        timestep, dtype=torch.long, device=latents.device
    ).reshape(-1)

    if timesteps.numel() == 1:
        timesteps = timesteps.repeat(batch_size)

    if timesteps.shape != (batch_size,):
        raise ValueError(
            f"Expected one timestep or {batch_size} timesteps, "
            f"got {timesteps.numel()}."
        )

    if (timesteps < 0).any() or (timesteps >= num_train_timesteps).any():
        raise ValueError(
            f"Timesteps must lie in [0, {num_train_timesteps}), "
            f"got {timesteps.tolist()}."
        )

    noise = randn_tensor(
        latents.shape,
        generator=generator,
        device=latents.device,
        dtype=latents.dtype,
    )

    # Mix and return in float32: near t = T the signal coefficient is tiny,
    # and the result feeds a float32 denoising loop.
    noisy_latents = scheduler.add_noise(
        latents.float(), noise.float(), timesteps
    )

    return noisy_latents, noise, timesteps


def get_ddim_step_size(scheduler, full_inference_steps: int) -> int:
    """
    Timestep stride of a full DDIM run of full_inference_steps steps.

    Used by both add_inverse_DDIM_noise and denoise so the two share one
    grid (e.g. 1000 // 50 = 20: inversion visits 20, 40, ..., t and
    denoising visits t, ..., 40, 20).
    """
    return scheduler.config.num_train_timesteps // int(full_inference_steps)


def add_inverse_DDIM_noise(
    pipe: CogVideoXPipeline,
    latents: torch.Tensor,
    timestep: int,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: Optional[torch.Tensor] = None,
    guidance_scale: float = 1.0,
    step_size: int = 20,
    height: int = 480,
    width: int = 720,
    start_latents: Optional[torch.Tensor] = None,
    start_timestep: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Noise clean latents to `timestep` by inverting DDIM sampling.

    Runs DDIM steps upward (start_timestep + step_size, ..., timestep), so
    the result lies on the trajectory the model would follow to generate
    the clean latents. Each step from s to t uses the approximation
    z_t ~ z_s: the model is evaluated on z_s at the target timestep t.

    step_size should be get_ddim_step_size(scheduler, full_inference_steps)
    so the grid is the reverse of the one denoise uses.

    To resume from an earlier inversion of the same latents (e.g. reuse the
    t = 300 result to reach t = 600), pass that result as start_latents and
    its timestep as start_timestep. This runs exactly the same steps as
    inverting from scratch, so the result is the same.

    The process is deterministic, so no generator is taken. By default only
    the conditional prediction is used; classifier-free guidance is applied
    when negative_prompt_embeds is given and guidance_scale > 1.

    Args:
        latents: (batch, latent_frames, channels, H / 8, W / 8) clean latents.
        timestep: Target timestep; must be a multiple of step_size and lie
            in (0, scheduler.config.num_train_timesteps).
        prompt_embeds, negative_prompt_embeds: (batch, 226, 4096) text
            embeddings from encode_text.
        start_latents: Inverted latents at start_timestep, or None to start
            from the clean latents.
        start_timestep: Timestep of start_latents (0 for clean latents); a
            multiple of step_size below timestep.

    Returns:
        (noisy_latents, timesteps): float32 latents at `timestep` and a
        (batch,) timestep tensor.
    """
    scheduler = pipe.scheduler
    device = pipe._execution_device
    num_train_timesteps = scheduler.config.num_train_timesteps
    prediction_type = scheduler.config.prediction_type
    timestep = int(timestep)
    start_timestep = int(start_timestep)

    if not 0 < timestep < num_train_timesteps:
        raise ValueError(
            f"timestep must lie in (0, {num_train_timesteps}), got {timestep}."
        )

    if timestep % step_size != 0 or start_timestep % step_size != 0:
        raise ValueError(
            f"timestep and start_timestep must be multiples of "
            f"step_size={step_size}, got {timestep} and {start_timestep}."
        )

    if not 0 <= start_timestep < timestep:
        raise ValueError(
            f"start_timestep must lie in [0, {timestep}), got {start_timestep}."
        )

    if (start_latents is None) != (start_timestep == 0):
        raise ValueError(
            "Pass start_latents exactly when start_timestep > 0."
        )

    if prediction_type not in ("v_prediction", "epsilon"):
        raise ValueError(f"Unsupported prediction_type: {prediction_type}.")

    do_cfg = negative_prompt_embeds is not None and guidance_scale > 1.0

    if do_cfg:
        prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])

    image_rotary_emb = get_rotary_emb(
        pipe, height, width, latents.shape[1], device
    )

    # The CogVideoX scheduler's alphas include its SNR shift, so use them
    # directly rather than a generic inverse DDIM scheduler.
    alphas_cumprod = scheduler.alphas_cumprod.to(
        device=device, dtype=torch.float32
    )

    timesteps = torch.arange(
        start_timestep + step_size,
        timestep + 1,
        step_size,
        dtype=torch.long,
        device=device,
    )

    # Stay in float32: errors accumulate over the chain.
    z = latents if start_latents is None else start_latents
    z = z.to(device=device, dtype=torch.float32)

    # Clean latents sit at timestep 0, which is where the last DDIM
    # denoising step (from step_size) lands; resumed latents sit at
    # start_timestep.
    prev_t = start_timestep

    for t in tqdm(
        timesteps, desc=f"DDIM inversion t={start_timestep}->{timestep}"
    ):
        model_output = predict_noise(
            pipe,
            z.to(prompt_embeds.dtype),
            t,
            prompt_embeds,
            do_cfg,
            guidance_scale,
            image_rotary_emb,
        )

        # Read the prediction at z's own noise level, then re-noise its
        # x_0 and epsilon estimates to the next timestep.
        sqrt_alpha_prev = alphas_cumprod[prev_t].sqrt()
        sqrt_beta_prev = (1 - alphas_cumprod[prev_t]).sqrt()

        if prediction_type == "v_prediction":
            pred_x0 = sqrt_alpha_prev * z - sqrt_beta_prev * model_output
            pred_eps = sqrt_alpha_prev * model_output + sqrt_beta_prev * z
        else:
            pred_eps = model_output
            pred_x0 = (z - sqrt_beta_prev * pred_eps) / sqrt_alpha_prev

        z = (
            alphas_cumprod[t].sqrt() * pred_x0
            + (1 - alphas_cumprod[t]).sqrt() * pred_eps
        )
        prev_t = t

    noised_timesteps = torch.full(
        (latents.shape[0],), timestep, dtype=torch.long, device=device
    )

    return z, noised_timesteps


def encode_text(
    pipe: CogVideoXPipeline,
    prompt: str,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    max_sequence_length: int = 226,
) -> torch.Tensor:
    """
    Encode a prompt with the pipeline's T5 encoder.

    An empty prompt gives the unconditional embedding that CogVideoX uses
    for classifier-free guidance.

    Returns:
        Prompt embeddings of shape (batch, max_sequence_length, 4096).
    """
    prompt_embeds, _ = pipe.encode_prompt(
        prompt=prompt,
        do_classifier_free_guidance=False,
        num_videos_per_prompt=batch_size,
        max_sequence_length=max_sequence_length,
        device=device,
        dtype=dtype,
    )

    return prompt_embeds


def get_rotary_emb(
    pipe: CogVideoXPipeline,
    height: int,
    width: int,
    latent_frames: int,
    device: torch.device,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Build rotary positional embeddings when the Transformer uses them.

    CogVideoX-2B uses sinusoidal positional embeddings instead, so this
    returns None for it. CogVideoX-5B uses rotary embeddings.
    """
    if not pipe.transformer.config.use_rotary_positional_embeddings:
        return None

    return pipe._prepare_rotary_positional_embeddings(
        height, width, latent_frames, device
    )


def get_denoising_timesteps(
    scheduler,
    timestep: int,
    full_inference_steps: int,
    device: torch.device,
) -> torch.Tensor:
    """
    DDIM timesteps for denoising from `timestep` down to 0.

    The step size matches a full run of full_inference_steps over all
    training timesteps, so the number of steps scales with timestep
    (e.g. 50 steps for 1000 gives 15 steps for 300: 300, 280, ..., 20).
    """
    num_train_timesteps = scheduler.config.num_train_timesteps
    timestep = int(timestep)

    if not 0 < timestep < num_train_timesteps:
        raise ValueError(
            f"timestep must lie in (0, {num_train_timesteps}), got {timestep}."
        )

    # Sets num_inference_steps, which the DDIM step uses to find the
    # previous timestep (t - num_train_timesteps // num_inference_steps).
    scheduler.set_timesteps(full_inference_steps, device=device)

    step_ratio = get_ddim_step_size(scheduler, full_inference_steps)
    timesteps = torch.arange(
        timestep, 0, -step_ratio, dtype=torch.long, device=device
    )
    scheduler.timesteps = timesteps

    return timesteps


def predict_noise(
    pipe: CogVideoXPipeline,
    latents: torch.Tensor,
    t: torch.Tensor,
    prompt_embeds: torch.Tensor,
    do_cfg: bool,
    guidance_scale: float,
    image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """
    One Transformer prediction at timestep t, in float32.

    With do_cfg, prompt_embeds must hold the negative and positive
    embeddings concatenated along the batch (negative first).
    """
    latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
    latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

    noise_pred = pipe.transformer(
        hidden_states=latent_model_input,
        encoder_hidden_states=prompt_embeds,
        timestep=t.expand(latent_model_input.shape[0]),
        image_rotary_emb=image_rotary_emb,
        return_dict=False,
    )[0].float()

    if do_cfg:
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (
            noise_pred_text - noise_pred_uncond
        )

    return noise_pred


def denoise(
    pipe: CogVideoXPipeline,
    latents: torch.Tensor,
    timestep: int,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: Optional[torch.Tensor] = None,
    full_inference_steps: int = 50,
    guidance_scale: float = 6.0,
    height: int = 480,
    width: int = 720,
) -> torch.Tensor:
    """
    Denoise latents noised to `timestep` back to clean latents with DDIM.

    Mirrors the CogVideoXPipeline denoising loop. Classifier-free guidance
    is used when negative_prompt_embeds is given and guidance_scale > 1.

    Args:
        latents: (batch, latent_frames, channels, H / 8, W / 8) noisy latents.
        prompt_embeds, negative_prompt_embeds: (batch, 226, 4096) text
            embeddings from encode_text.

    The latents stay in float32 between steps; only the Transformer input
    is cast to the model dtype, matching add_inverse_DDIM_noise.

    Returns:
        float32 denoised latents with the same shape as the input.
    """
    scheduler = pipe.scheduler
    device = pipe._execution_device

    do_cfg = negative_prompt_embeds is not None and guidance_scale > 1.0

    if do_cfg:
        prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])

    image_rotary_emb = get_rotary_emb(
        pipe, height, width, latents.shape[1], device
    )

    timesteps = get_denoising_timesteps(
        scheduler, timestep, full_inference_steps, device
    )

    latents = latents.to(device=device, dtype=torch.float32)

    for t in tqdm(timesteps, desc=f"DDIM denoising from t={int(timestep)}"):
        noise_pred = predict_noise(
            pipe,
            latents.to(prompt_embeds.dtype),
            t,
            prompt_embeds,
            do_cfg,
            guidance_scale,
            image_rotary_emb,
        )

        latents = scheduler.step(
            noise_pred, t, latents, return_dict=False
        )[0].float()

    return latents


def decode_to_frames(
    pipe: CogVideoXPipeline,
    latents: torch.Tensor,
) -> List[List[Image.Image]]:
    """
    Decode latents with the VAE into one list of PIL frames per video.

    Accepts clean or noisy latents in any dtype; they are cast to the VAE's.
    """
    latents = latents.to(device=pipe._execution_device, dtype=pipe.vae.dtype)
    video = pipe.decode_latents(latents)
    return pipe.video_processor.postprocess_video(video=video, output_type="pil")


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    """Pearson correlation between two same-shaped tensors, over all elements."""
    x = x - x.mean()
    y = y - y.mean()
    denom = (x.pow(2).mean().sqrt() * y.pow(2).mean().sqrt()).clamp_min(1e-12)
    return ((x * y).mean() / denom).item()


def _log10(value: float) -> float:
    return math.log10(value) if value > 0 else float("nan")


def noise_statistics(
    scheduler,
    clean_latents: torch.Tensor,
    noisy_latents: torch.Tensor,
    timestep: int,
) -> Dict[str, float]:
    """
    Nominal and measured noise level of latents noised to `timestep`.

    Nominal: alpha_bar = scheduler.alphas_cumprod[timestep] and
    snr = alpha_bar / (1 - alpha_bar), identical for any noising method.

    Measured, to check whether the latents really sit at that level:
        eps_hat = (z_t - sqrt(alpha_bar) x_0) / sqrt(1 - alpha_bar), the
            noise implied by the nominal level. For Gaussian noising it is
            the injected noise (mean ~0, std ~1, no correlations).
        signal_coef = <z_t, x_0> / <x_0, x_0>, the least-squares weight of
            x_0 in z_t (~sqrt(alpha_bar) for Gaussian noising).
        effective_snr = signal_coef^2 / mean((z_t - signal_coef x_0)^2), on
            the same scale as snr.
        eps_hat_x0_corr: correlation of eps_hat with x_0.
        eps_hat_spatial_corr: lag-1 correlation of eps_hat between
            neighboring latent pixels (mean of the H and W directions).
        eps_hat_temporal_corr: lag-1 correlation between neighboring latent
            frames.

    Args:
        clean_latents, noisy_latents: (batch, latent_frames, channels,
            H / 8, W / 8) latents.
    """
    timestep = int(timestep)
    x0 = clean_latents.float()
    z = noisy_latents.to(device=x0.device, dtype=torch.float32)

    alpha_bar = scheduler.alphas_cumprod[timestep].item()
    snr = alpha_bar / (1.0 - alpha_bar)

    eps_hat = (z - alpha_bar ** 0.5 * x0) / (1.0 - alpha_bar) ** 0.5

    signal_coef = ((z * x0).sum() / x0.pow(2).sum().clamp_min(1e-12)).item()
    residual_power = (z - signal_coef * x0).pow(2).mean().item()
    effective_snr = signal_coef ** 2 / max(residual_power, 1e-12)

    spatial_corr = 0.5 * (
        _pearson(eps_hat[..., 1:, :], eps_hat[..., :-1, :])
        + _pearson(eps_hat[..., 1:], eps_hat[..., :-1])
    )

    if eps_hat.shape[1] > 1:
        temporal_corr = _pearson(eps_hat[:, 1:], eps_hat[:, :-1])
    else:
        temporal_corr = float("nan")

    return {
        "alpha_bar": alpha_bar,
        "snr": snr,
        "log10_snr": _log10(snr),
        "signal_coef": signal_coef,
        "effective_snr": effective_snr,
        "log10_effective_snr": _log10(effective_snr),
        "eps_hat_mean": eps_hat.mean().item(),
        "eps_hat_std": eps_hat.std().item(),
        "eps_hat_x0_corr": _pearson(eps_hat, x0),
        "eps_hat_spatial_corr": spatial_corr,
        "eps_hat_temporal_corr": temporal_corr,
    }


def nearest_snr_timestep(scheduler, target_snr: float) -> Tuple[int, float]:
    """
    Timestep whose Gaussian-noising SNR is closest to target_snr.

    Sweeps the schedule's SNR alpha_bar / (1 - alpha_bar) over every
    timestep in [1, num_train_timesteps) and picks the closest in log10.
    For Gaussian noising this is also the effective SNR (up to the noise of
    estimating it from one sample), so no noise needs to be drawn.
    Timesteps with zero SNR (the zero-terminal-SNR end) are skipped.

    Returns:
        (timestep, gap), where gap = log10 SNR(timestep) - log10 target_snr.
    """
    alphas_cumprod = scheduler.alphas_cumprod.double().cpu()
    snr = alphas_cumprod / (1.0 - alphas_cumprod)
    timesteps = torch.arange(len(alphas_cumprod))

    valid = (timesteps > 0) & (snr > 0) & torch.isfinite(snr)
    timesteps, log_snr = timesteps[valid], snr[valid].log10()

    if target_snr <= 0:
        # Pure noise: the noisiest timestep that still has a defined SNR.
        index = int(timesteps.argmax())
        return int(timesteps[index]), float("-inf")

    gaps = log_snr - math.log10(target_snr)
    index = int(gaps.abs().argmin())

    return int(timesteps[index]), float(gaps[index])
