#!/usr/bin/env python3

"""
Round-trip experiment for CogVideoX-2B: DDIM inversion vs Gaussian noising
matched by effective SNR.

Each video (paired with its caption by index) is VAE-encoded once. Then, for
every inversion timestep in noising_timesteps (in increasing order):

    1. Inverse DDIM: the clean latents are noised to the timestep by
       inverting DDIM sampling with stride ddim_inversion_stride. Each
       timestep resumes from the cached latents of the previous one
       (300 -> 600 -> 900), so one chain serves all. This is deterministic,
       so seeds are not used. Its noise statistics (nominal SNR, effective
       SNR, eps_hat; see diffusion.noise_statistics) are logged.
    2. Matching: the Gaussian timestep whose SNR is closest (in log10) to the
       inverted latents' effective SNR is selected by sweeping the whole
       schedule (diffusion.nearest_snr_timestep).
    3. Gaussian: the clean latents are noised to the matched timestep once
       per seed, and the same statistics are logged.

For every noised latent (one inverse-DDIM latent, one Gaussian latent per
seed), the script records the selected Transformer block activations at its
timestep, optionally saves the VAE decoding of the noisy latents
(save_noised_videos), and optionally denoises it back to a clean video with
DDIM (reconstruct_videos) and scores the reconstruction.

Both round trips denoise with the inversion stride. For inverse DDIM the
denoising grid is the exact reverse of the inversion grid (e.g. 300, 290,
..., 10). The matched Gaussian timestep is generally not a multiple of the
stride, so its grid is shifted (e.g. 187, 177, ..., 7) and the last step
lands on the clean latents. Latents stay in float32 throughout.

Videos are saved as <output_dir>/<video>/{noised,recon}_<tag>_t<timestep>.mp4
with tag inverse_DDIM or gaussian_seed<seed>, plus recon_vae_only.mp4 (the
clean latents decoded) as an upper bound on reconstruction quality.

<output_dir>/metrics.csv holds both scenarios. inverse_timestep groups each
inverse-DDIM timestep with its matched Gaussian rows; timestep is the noise
timestep actually used. row_type is one of:

    noise_stats: per noised latent; alpha_bar, snr, effective_snr, eps_hat
        statistics. Gaussian rows also give matched_log10_snr_gap =
        log10 SNR(gaussian timestep) - log10 effective SNR(inverse DDIM).
    recon: per round trip; latent_mse (reconstructed vs clean latents) and
        psnr (decoded reconstruction vs the input video, in dB). One
        noising_type='vae_only' row per video gives the ceiling.
    seed_pair: per layer and pair of Gaussian seeds; token-averaged L2 and
        cosine between the two seeds' activations (see token_similarity).
    inverse_vs_gaussian: per layer and Gaussian seed; the same metrics
        between the inverse-DDIM activations and that seed's matched
        Gaussian activations.

Model settings (including guidance_scale) come from inference_args.yaml; the
experiment settings are in the config inside main().

    python recon.py
"""

import csv
import math
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from diffusers.utils import export_to_video

from diffusion import (
    add_inverse_DDIM_noise,
    add_noise,
    denoise,
    encode_text,
    encode_video,
    nearest_snr_timestep,
    noise_statistics,
)
from get_activations import collect_latent_activations
from utils import (
    LOGGER,
    load_config_pipeline,
    load_inference_config,
    make_generator,
)
from video_processing import load_video_tensor, preprocess_video


NOISE_STAT_FIELDS = [
    "alpha_bar",
    "snr",
    "log10_snr",
    "signal_coef",
    "effective_snr",
    "log10_effective_snr",
    "eps_hat_mean",
    "eps_hat_std",
    "eps_hat_x0_corr",
    "eps_hat_spatial_corr",
    "eps_hat_temporal_corr",
]

METRIC_FIELDS = [
    "video",
    # Inverse-DDIM timestep this row belongs to (groups matched rows).
    "inverse_timestep",
    # inverse_DDIM, gaussian, vae_only, or inverse_vs_gaussian.
    "noising_type",
    # Noise timestep actually used (the matched one for Gaussian rows).
    "timestep",
    # noise_stats, recon, seed_pair, or inverse_vs_gaussian; the other row
    # types' columns stay empty.
    "row_type",
    # Gaussian seed; empty for inverse-DDIM and vae_only rows.
    "seed",
    # noise_stats rows
    *NOISE_STAT_FIELDS,
    "matched_log10_snr_gap",
    # recon rows
    "latent_mse",
    "psnr",
    # seed_pair and inverse_vs_gaussian rows
    "layer",
    "seed_a",
    "seed_b",
    "l2_mean",
    "cosine_mean",
]


def token_similarity(a, b, mu = 0.0, sigma=None):
    """
    a, b: (B, T, D) activations, same layer and timestep, different seeds.
    mu:   (D,) per-channel mean over the dataset (clips x seeds x tokens) at this layer/t.
    sigma: optional (D,) per-channel std, to stop outlier channels dominating.
    Returns per-sample (B,) L2 and cosine, averaged over tokens.
    """
    a = a.float() - mu
    b = b.float() - mu
    if sigma is not None:
        a = a / sigma.clamp_min(1e-6)
        b = b / sigma.clamp_min(1e-6)

    T = a.shape[-2]
    # RMS token norm -> typical token has unit norm, independent of T
    a_n = a / (a.norm(dim=(-2, -1), keepdim=True) / T**0.5).clamp_min(1e-12)
    b_n = b / (b.norm(dim=(-2, -1), keepdim=True) / T**0.5).clamp_min(1e-12)
    l2 = (a_n - b_n).norm(dim=-1).mean(dim=-1).item()

    cosine = F.cosine_similarity(a, b, dim=-1).mean(dim=-1).item()
    return l2, cosine



def decode_and_save(
    pipe,
    latents: torch.Tensor,
    path: Path,
    fps: int,
) -> torch.Tensor:
    """
    Decode latents (clean or noisy) with the VAE, save them as an MP4, and
    return the decoded video as a float32 CPU tensor (batch, 3, frames, H, W)
    in [-1, 1].
    """
    with torch.inference_mode():
        latents = latents.to(device=pipe._execution_device, dtype=pipe.vae.dtype)
        video = pipe.decode_latents(latents)
        frames = pipe.video_processor.postprocess_video(
            video=video, output_type="pil"
        )[0]

    export_to_video(frames, str(path), fps=fps)
    LOGGER.info("Saved video to: %s", path)

    return video.float().cpu()


def video_psnr(reconstruction: torch.Tensor, reference: torch.Tensor) -> float:
    """PSNR in dB between two (batch, 3, frames, H, W) videos in [-1, 1]."""
    frames = min(reconstruction.shape[2], reference.shape[2])
    reconstruction = ((reconstruction[:, :, :frames] + 1) / 2).clamp(0, 1)
    reference = ((reference[:, :, :frames].float().cpu() + 1) / 2).clamp(0, 1)

    mse = (reconstruction - reference).pow(2).mean().item()
    return 10 * math.log10(1.0 / max(mse, 1e-12))


def activation_rows(
    first: Dict[int, torch.Tensor],
    second: Dict[int, torch.Tensor],
    layers: List[int],
) -> List[Dict[str, Any]]:
    """token_similarity between two layer -> activation dicts, per layer."""
    rows = []

    for layer in layers:
        l2, cosine = token_similarity(first[layer], second[layer])
        rows.append({"layer": layer, "l2_mean": l2, "cosine_mean": cosine})

    return rows


def run_experiment(config: Dict[str, Any]):
    """
    For every video and inversion timestep, run the inverse-DDIM round trip
    and the SNR-matched Gaussian round trips, and save all metrics.
    """
    video_paths = config["video_paths"]
    captions = config["captions"]
    reconstruct_videos = config.get("reconstruct_videos", True)
    save_noised_videos = config.get("save_noised_videos", True)
    stride = int(config["ddim_inversion_stride"])

    if len(captions) != len(video_paths):
        raise ValueError(
            f"captions are paired with video_paths by index, but there are "
            f"{len(captions)} captions for {len(video_paths)} videos."
        )

    # Sorted ascending: the inversion cache relies on this order.
    inverse_timesteps = sorted(
        {int(timestep) for timestep in config["noising_timesteps"]}
    )
    layers = sorted(set(config["layers"]))
    seeds = sorted({int(seed) for seed in config["seeds"]})

    if len(seeds) < 2:
        LOGGER.warning(
            "Fewer than two distinct seeds; no Gaussian seed_pair metrics "
            "will be computed."
        )

    inference_config = load_inference_config(config["inference_config"])
    height = inference_config.height
    width = inference_config.width
    fps = inference_config.fps

    pipe, device, dtype = load_config_pipeline(inference_config)

    num_train_timesteps = pipe.scheduler.config.num_train_timesteps

    if stride <= 0 or num_train_timesteps % stride:
        raise ValueError(
            f"ddim_inversion_stride must divide {num_train_timesteps}, "
            f"got {stride}."
        )

    off_grid = [t for t in inverse_timesteps if t % stride]

    if off_grid:
        raise ValueError(
            f"noising_timesteps {off_grid} are not multiples of "
            f"ddim_inversion_stride={stride}."
        )

    # denoise() derives its stride as num_train_timesteps // this.
    full_inference_steps = num_train_timesteps // stride

    LOGGER.info(
        "DDIM stride %d for inversion and denoising; guidance_scale=%s",
        stride,
        inference_config.guidance_scale,
    )

    execution_device = pipe._execution_device

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"

    with open(metrics_path, "w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
        writer.writeheader()

        for video_path, caption in zip(video_paths, captions):
            video_dir = output_dir / Path(video_path).stem

            if reconstruct_videos or save_noised_videos:
                video_dir.mkdir(parents=True, exist_ok=True)

            LOGGER.info("Video: %s | caption: %s", video_path, caption)

            # Encode once so every round trip starts from the same x_0.
            with torch.inference_mode():
                video = preprocess_video(
                    load_video_tensor(
                        video_path, num_frames=inference_config.num_frames
                    ),
                    height=height,
                    width=width,
                )

                vae_generator = make_generator(device, config["vae_seed"])
                latents = encode_video(pipe, video, generator=vae_generator)
                LOGGER.info("VAE latents shape: %s", tuple(latents.shape))

                prompt_embeds = encode_text(
                    pipe,
                    caption,
                    batch_size=latents.shape[0],
                    device=execution_device,
                    dtype=pipe.transformer.dtype,
                )

                negative_prompt_embeds = None

                if reconstruct_videos:
                    negative_prompt_embeds = encode_text(
                        pipe,
                        "",
                        batch_size=latents.shape[0],
                        device=execution_device,
                        dtype=pipe.transformer.dtype,
                    )

            def write(row: Dict[str, Any]):
                writer.writerow({"video": video_path, **row})

            def round_trip(
                noisy_latents: torch.Tensor,
                noised_timesteps: torch.Tensor,
                timestep: int,
                tag: str,
                row_base: Dict[str, Any],
            ) -> Dict[int, torch.Tensor]:
                """Activations, noised video, and reconstruction for one latent."""
                with torch.inference_mode():
                    result = collect_latent_activations(
                        pipe,
                        noisy_latents,
                        noised_timesteps,
                        layers,
                        prompt_embeds,
                        height=height,
                        width=width,
                        save_dtype=dtype,
                    )

                if save_noised_videos:
                    decode_and_save(
                        pipe,
                        noisy_latents,
                        video_dir / f"noised_{tag}_t{timestep}.mp4",
                        fps,
                    )

                if reconstruct_videos:
                    with torch.inference_mode():
                        recon_latents = denoise(
                            pipe,
                            noisy_latents,
                            timestep,
                            prompt_embeds,
                            negative_prompt_embeds,
                            full_inference_steps=full_inference_steps,
                            guidance_scale=inference_config.guidance_scale,
                            height=height,
                            width=width,
                        )

                    recon_video = decode_and_save(
                        pipe,
                        recon_latents,
                        video_dir / f"recon_{tag}_t{timestep}.mp4",
                        fps,
                    )

                    latent_mse = (
                        (recon_latents.float() - latents.float().to(recon_latents.device))
                        .pow(2)
                        .mean()
                        .item()
                    )
                    psnr = video_psnr(recon_video, video)

                    write(
                        {
                            **row_base,
                            "timestep": timestep,
                            "row_type": "recon",
                            "latent_mse": latent_mse,
                            "psnr": psnr,
                        }
                    )

                    LOGGER.info(
                        "%s t=%d: latent MSE=%.5f PSNR=%.2f dB",
                        tag,
                        timestep,
                        latent_mse,
                        psnr,
                    )

                return result.activations

            if reconstruct_videos:
                # Ceiling for the round trips: the VAE alone.
                vae_video = decode_and_save(
                    pipe, latents, video_dir / "recon_vae_only.mp4", fps
                )
                write(
                    {
                        "noising_type": "vae_only",
                        "timestep": 0,
                        "row_type": "recon",
                        "latent_mse": 0.0,
                        "psnr": video_psnr(vae_video, video),
                    }
                )
                del vae_video

            # (timestep, float32 latents) of the last inversion of this video.
            inversion_cache: Optional[Tuple[int, torch.Tensor]] = None

            for inverse_timestep in inverse_timesteps:
                # ---- 1. Inverse DDIM (deterministic: no seeds)
                start_timestep, start_latents = inversion_cache or (0, None)

                LOGGER.info(
                    "Inverse DDIM to t=%d from t=%d in %d steps",
                    inverse_timestep,
                    start_timestep,
                    (inverse_timestep - start_timestep) // stride,
                )

                with torch.inference_mode():
                    inv_latents, inv_timesteps = add_inverse_DDIM_noise(
                        pipe,
                        latents,
                        inverse_timestep,
                        prompt_embeds,
                        step_size=stride,
                        height=height,
                        width=width,
                        start_latents=start_latents,
                        start_timestep=start_timestep,
                    )

                    inv_stats = noise_statistics(
                        pipe.scheduler, latents, inv_latents, inverse_timestep
                    )

                inversion_cache = (inverse_timestep, inv_latents)

                inv_base = {
                    "inverse_timestep": inverse_timestep,
                    "noising_type": "inverse_DDIM",
                }
                write(
                    {
                        **inv_base,
                        "timestep": inverse_timestep,
                        "row_type": "noise_stats",
                        **inv_stats,
                    }
                )

                inv_activations = round_trip(
                    inv_latents,
                    inv_timesteps,
                    inverse_timestep,
                    "inverse_DDIM",
                    inv_base,
                )

                # ---- 2. Match a Gaussian timestep by effective SNR
                gaussian_timestep, snr_gap = nearest_snr_timestep(
                    pipe.scheduler, inv_stats["effective_snr"]
                )

                LOGGER.info(
                    "Inverse DDIM t=%d: SNR=%.4g effective SNR=%.4g -> "
                    "Gaussian t=%d (log10 SNR gap %.4f)",
                    inverse_timestep,
                    inv_stats["snr"],
                    inv_stats["effective_snr"],
                    gaussian_timestep,
                    snr_gap,
                )

                # ---- 3. Gaussian round trips at the matched timestep
                gaussian_activations: Dict[int, Dict[int, torch.Tensor]] = {}

                for seed in seeds:
                    gauss_base = {
                        "inverse_timestep": inverse_timestep,
                        "noising_type": "gaussian",
                        "seed": seed,
                    }

                    with torch.inference_mode():
                        generator = make_generator(device, seed)

                        gauss_latents, _, gauss_timesteps = add_noise(
                            pipe.scheduler,
                            latents,
                            gaussian_timestep,
                            generator=generator,
                        )

                        gauss_stats = noise_statistics(
                            pipe.scheduler, latents, gauss_latents, gaussian_timestep
                        )

                    write(
                        {
                            **gauss_base,
                            "timestep": gaussian_timestep,
                            "row_type": "noise_stats",
                            **gauss_stats,
                            "matched_log10_snr_gap": snr_gap,
                        }
                    )

                    gaussian_activations[seed] = round_trip(
                        gauss_latents,
                        gauss_timesteps,
                        gaussian_timestep,
                        f"gaussian_seed{seed}",
                        gauss_base,
                    )

                    del gauss_latents

                # ---- 4. Activation comparisons
                for seed in seeds:
                    for row in activation_rows(
                        inv_activations, gaussian_activations[seed], layers
                    ):
                        write(
                            {
                                "inverse_timestep": inverse_timestep,
                                "noising_type": "inverse_vs_gaussian",
                                "timestep": gaussian_timestep,
                                "row_type": "inverse_vs_gaussian",
                                "seed": seed,
                                **row,
                            }
                        )

                        LOGGER.info(
                            "Inverse t=%d vs Gaussian t=%d seed=%d layer=%d: "
                            "l2=%.4f cosine=%.4f",
                            inverse_timestep,
                            gaussian_timestep,
                            seed,
                            row["layer"],
                            row["l2_mean"],
                            row["cosine_mean"],
                        )

                for seed_a, seed_b in combinations(seeds, 2):
                    for row in activation_rows(
                        gaussian_activations[seed_a],
                        gaussian_activations[seed_b],
                        layers,
                    ):
                        write(
                            {
                                "inverse_timestep": inverse_timestep,
                                "noising_type": "gaussian",
                                "timestep": gaussian_timestep,
                                "row_type": "seed_pair",
                                "seed_a": seed_a,
                                "seed_b": seed_b,
                                **row,
                            }
                        )

                # Keep partial results if a later run fails.
                metrics_file.flush()
                del inv_activations, gaussian_activations

    LOGGER.info("Saved metrics to: %s", metrics_path)


def main():
    config = dict(
        # Gaussian noising only; inverse DDIM is deterministic.
        seeds=[0],
        video_paths=["/courses/CS7170.202710/students/de.t/data/open-vid/part_108/c1ZudQPMDNw_19_164to565.mp4"],
        captions=["The video captures a delightful dessert scene. A slice of yellow cake, dusted with powdered sugar, sits on a white plate. A silver fork is inserted into the cake, ready to be used. A red strawberry, dusted with powdered sugar, is placed on top of the cake, adding a pop of color and a hint of freshness. The plate is set on a table, and the entire scene is bathed in soft, warm light, creating an inviting and appetizing atmosphere. The video is a simple yet effective portrayal of a sweet treat, with the focus on the cake and the strawberry, inviting the viewer to enjoy the dessert."],
        # Inverse-DDIM timesteps; multiples of ddim_inversion_stride. Each
        # gets an SNR-matched Gaussian timestep automatically.
        noising_timesteps=[600, 900],
        # Stride for DDIM inversion and for denoising in both round trips.
        # Must divide 1000. Inversion to t takes t / stride steps, e.g.
        # 600 / 2 = 300 (later timesteps resume from the cached latents).
        ddim_inversion_stride=2,
        output_dir="output/recon_roundtrip",
        layers=[9, 18, 27],
        # Model, resolution, frames, guidance_scale, and fps settings.
        inference_config=str(Path(__file__).with_name("inference_args.yaml")),
        # Seeds VAE latent sampling; shared by every seed and timestep.
        vae_seed=0,
        # Denoise, save MP4s, and write recon rows (the round trip).
        # False only collects noise statistics and activations.
        reconstruct_videos=True,
        # Decode the noisy latents with the VAE as-is and save them as MP4s.
        save_noised_videos=False,
    )

    run_experiment(config)

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
