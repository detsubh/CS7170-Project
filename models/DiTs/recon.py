#!/usr/bin/env python3

"""
Trajectory accuracy of DDIM inversion methods for CogVideoX.

Two modes, selected by `mode` in the `recon` section of args.yaml:

true_traj
    Builds the reference trajectory for every video (paired with its caption
    by index): naive DDIM inversion (the z_t ~ z_{t-1} approximation, as in
    diffusion.add_inverse_DDIM_noise) over every training timestep, from the
    clean latents at t = 0 to t = num_train_timesteps - 1 (999 for
    CogVideoX, its pure-noise end). That is 999 steps and 1000 states, the
    finest grid the schedule allows. The states are saved to
    <true_trajectory_save_path>/<video_id>.pt.

approx_traj
    Runs each inversion method with approx_trajectory_steps steps on a grid
    from t = 0 to t = 999 whose timesteps are all in the reference, matches
    states by timestep, and records the relative error
    ||z_t - z_t_ref|| / ||z_t_ref|| at every grid timestep after t = 0.
    Methods:
        gaussian         z_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps with one
                         fixed-seed eps for all t (0 NFE; off-trajectory by
                         construction).
        euler            Naive DDIM inversion, the reference's scheme on a
                         coarse grid (1 NFE/step).
        heun             Naive predictor; corrector at the predicted latent
                         with the next timestep label; the two eps estimates
                         are averaged and the step redone. No corrector on the
                         last step (Invisible Hand convention, 2K - 1 NFE).
        fixed_point_J    J fixed-point iterations per step solving the exact
                         inverse of the forward DDIM step, started from the
                         current latent (J NFE/step).
        ife              Iteration-Free Fixed-Point Estimator (Chen et al.,
                         arXiv 2512.08547): the network input is estimated from
                         the previous step's x_0 (1 NFE/step).
    With reconstruct_videos, every method's terminal latent is denoised with
    DDIM on the same grid reversed (CFG 1.0), decoded, and scored by PSNR
    against the input video. A `reference` row does the same from the
    reference's terminal noise, and a `vae_only` row gives the VAE ceiling.
    Results go to <approx_trajectory_save_path>/trajectory_errors_K<K>.csv.

Conventions:
    * Latents stay float32; only the Transformer input uses the model dtype.
    * a_t = sqrt(abar_t), s_t = sqrt(1 - abar_t), from the scheduler's
      alphas_cumprod (CogVideoX's include its SNR shift and zero terminal
      SNR, so a_999 = 0).
    * "Naive" steps follow add_inverse_DDIM_noise: the model sees the current
      latent with the *target* timestep label, and its output is read with
      the current level's coefficients. Fixed-point, IFE, and DDIM sampling
      use the matching label for the latent they evaluate.
    * DDIM sampling here is the scheduler's eta = 0 step written for an
      explicit grid (the approx grid is not uniformly spaced, so
      scheduler.step's prev_timestep rule cannot be used).
    * CFG is fixed at 1.0 (conditional prediction only).

    python recon.py
"""

import csv
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
import yaml
from diffusers.utils import export_to_video
from diffusers.utils.torch_utils import randn_tensor
from tqdm.auto import tqdm

from diffusion import (
    encode_text,
    encode_video,
    get_rotary_emb,
    noise_statistics,
    predict_noise,
)
from utils import (
    DEFAULT_CONFIG_PATH,
    LOGGER,
    load_config_pipeline,
    load_inference_config,
    make_generator,
)
from video_processing import load_video_tensor, preprocess_video


SAVE_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

DEFAULT_METHODS = ["gaussian", "euler", "heun", "fixed_point", "ife"]

# Below this, a noise coefficient is treated as zero.
TINY = 1e-6


# ---------------------------------------------------------------------------
# Timestep grids
# ---------------------------------------------------------------------------


def timestep_grid(num_steps: int, num_train_timesteps: int) -> List[int]:
    """
    Integer timesteps 0 = t_0 < t_1 < ... < t_K = num_train_timesteps - 1,
    as evenly spaced as integers allow. t_0 = 0 is the clean latents'
    level (where DDIM denoising lands), t_K the pure-noise end.

    At most num_train_timesteps - 1 steps are possible; that grid is every
    training timestep. Any grid is then a subset of it.
    """
    last = num_train_timesteps - 1
    num_steps = int(num_steps)

    if num_steps < 1:
        raise ValueError(f"Need at least one step, got {num_steps}.")

    if num_steps > last:
        LOGGER.warning(
            "%d steps requested, but %d timesteps allow at most %d; using %d.",
            num_steps,
            num_train_timesteps,
            last,
            last,
        )
        num_steps = last

    grid = torch.linspace(0, last, num_steps + 1).round().long().tolist()

    if len(set(grid)) != len(grid):
        raise RuntimeError(f"Grid has repeated timesteps: {grid}.")

    return grid


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------


class CogVideoXODE:
    """
    The Transformer as a function of (latent, timestep label), plus the
    schedule coefficients. Counts network calls in `nfe`.
    """

    def __init__(
        self,
        pipe,
        prompt_embeds: torch.Tensor,
        height: int,
        width: int,
        latent_frames: int,
    ):
        self.pipe = pipe
        self.device = pipe._execution_device
        self.prompt_embeds = prompt_embeds
        self.rope = get_rotary_emb(pipe, height, width, latent_frames, self.device)
        self.prediction_type = pipe.scheduler.config.prediction_type

        if self.prediction_type not in ("v_prediction", "epsilon"):
            raise ValueError(f"Unsupported prediction_type: {self.prediction_type}.")

        alphas_cumprod = pipe.scheduler.alphas_cumprod.to(
            device=self.device, dtype=torch.float32
        )
        self.a = alphas_cumprod.sqrt()
        self.s = (1 - alphas_cumprod).clamp_min(0).sqrt()
        self.nfe = 0

    def coef(self, t: int) -> Tuple[float, float]:
        return float(self.a[t]), float(self.s[t])

    def output(self, z: torch.Tensor, label: int) -> torch.Tensor:
        """Raw float32 model output for latent z told it is at `label`."""
        self.nfe += 1
        t = torch.tensor(int(label), device=self.device, dtype=torch.long)

        return predict_noise(
            self.pipe,
            z.to(self.prompt_embeds.dtype),
            t,
            self.prompt_embeds,
            False,
            1.0,
            self.rope,
        )

    def split(
        self, z: torch.Tensor, output: torch.Tensor, level: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(x_0, eps) implied by a model output, read at noise level `level`."""
        a, s = self.a[level], self.s[level]

        if self.prediction_type == "v_prediction":
            return a * z - s * output, s * z + a * output

        return (z - s * output) / a, output

    def join(self, x0: torch.Tensor, eps: torch.Tensor, level: int) -> torch.Tensor:
        """Latent at noise level `level` with the given x_0 and eps."""
        return self.a[level] * x0 + self.s[level] * eps


# ---------------------------------------------------------------------------
# Inversion methods: generators yielding the state at every grid timestep,
# starting with the clean latents at grid[0].
# ---------------------------------------------------------------------------


def naive_states(ode: CogVideoXODE, z0: torch.Tensor, grid: List[int]) -> Iterator[torch.Tensor]:
    """Naive DDIM inversion (Euler), as in diffusion.add_inverse_DDIM_noise."""
    z = z0
    yield z

    for cur, nxt in zip(grid[:-1], grid[1:]):
        x0, eps = ode.split(z, ode.output(z, nxt), cur)
        z = ode.join(x0, eps, nxt)
        yield z


def heun_states(ode: CogVideoXODE, z0: torch.Tensor, grid: List[int]) -> Iterator[torch.Tensor]:
    """
    Heun as in the Invisible Hand authors' integrators.py: naive predictor,
    corrector at the predicted latent with the next timestep label, eps
    estimates averaged (each read at its own latent and level), and the DDIM
    step redone from the current latent. The last step is plain Euler.
    """
    z = z0
    yield z
    num_steps = len(grid) - 1

    for k in range(num_steps):
        cur, nxt = grid[k], grid[k + 1]

        x0, eps1 = ode.split(z, ode.output(z, nxt), cur)
        z_next = ode.join(x0, eps1, nxt)

        if k + 1 < num_steps:
            _, eps2 = ode.split(z_next, ode.output(z_next, grid[k + 2]), nxt)
            eps = 0.5 * (eps1 + eps2)

            a_c, s_c = ode.coef(cur)
            z_next = ode.join((z - s_c * eps) / a_c, eps, nxt)

        z = z_next
        yield z


def fixed_point_states(
    ode: CogVideoXODE, z0: torch.Tensor, grid: List[int], iterations: int
) -> Iterator[torch.Tensor]:
    """
    Fixed-point inversion (AIDI / ReNoise style, no acceleration): each step
    solves forward_DDIM(z_next: nxt -> cur) = z with `iterations` updates,
    starting from z_next = z. The model is evaluated at (z_next, nxt).

    Both update forms have the same fixed point. The eps form is used while
    a_nxt >= s_nxt; past that, the x_0 form, because at zero terminal SNR
    the eps form's map is the identity and never moves.
    """
    z = z0
    yield z

    for cur, nxt in zip(grid[:-1], grid[1:]):
        a_c, s_c = ode.coef(cur)
        a_n, s_n = ode.coef(nxt)
        eps_form = a_n >= s_n or s_c < TINY

        z_next = z

        for _ in range(iterations):
            x0_n, eps_n = ode.split(z_next, ode.output(z_next, nxt), nxt)

            if eps_form:
                z_next = (a_n / a_c) * z + (s_n - a_n * s_c / a_c) * eps_n
            else:
                z_next = (s_n / s_c) * z + (a_n - s_n * a_c / s_c) * x0_n

        z = z_next
        yield z


def ife_states(
    ode: CogVideoXODE,
    z0: torch.Tensor,
    grid: List[int],
    initial_estimate: bool = True,
) -> Iterator[torch.Tensor]:
    """
    Iteration-Free Fixed-Point Estimator (Chen et al., arXiv 2512.08547).

    x_tilde is the x_0 implied by the previous update, i.e. the paper's
    z_0 + e_{t_{i-1}} (Eq. 14), computed as (z_{i-1}' - s eps) / a so nothing
    is divided by eta. Each step:
        z_hat = (s_n / s_c) z + (a_n - s_n a_c / s_c) x_tilde      (Eq. 16)
        eps   = model eps at (z_hat, t_n)
        x_tilde = (z - s_c eps) / a_c;  z = a_n x_tilde + s_n eps   (Eq. 17)
    The first step uses x_tilde = z_0, i.e. e_{t_1} = 0 (Eq. 18), unless
    initial_estimate is False, in which case it feeds z_0 itself.
    """
    z = z0
    yield z
    x_tilde = z0

    for k, (cur, nxt) in enumerate(zip(grid[:-1], grid[1:])):
        a_c, s_c = ode.coef(cur)
        a_n, s_n = ode.coef(nxt)

        if (k == 0 and not initial_estimate) or s_c < TINY:
            z_hat = z
        else:
            z_hat = (s_n / s_c) * z + (a_n - s_n * a_c / s_c) * x_tilde

        _, eps = ode.split(z_hat, ode.output(z_hat, nxt), nxt)
        x_tilde = (z - s_c * eps) / a_c
        z = ode.join(x_tilde, eps, nxt)
        yield z


def gaussian_states(
    ode: CogVideoXODE, z0: torch.Tensor, grid: List[int], generator: torch.Generator
) -> Iterator[torch.Tensor]:
    """q(x_t | x_0) with one noise draw shared by every timestep."""
    noise = randn_tensor(
        z0.shape, generator=generator, device=z0.device, dtype=torch.float32
    )
    yield z0

    for t in grid[1:]:
        yield ode.join(z0, noise, t)


def ddim_sample(ode: CogVideoXODE, z_T: torch.Tensor, grid: List[int]) -> torch.Tensor:
    """Deterministic DDIM (eta = 0) from grid[-1] down to grid[0]."""
    z = z_T
    timesteps = grid[::-1]

    for cur, prev in tqdm(
        list(zip(timesteps[:-1], timesteps[1:])), desc="DDIM sampling", leave=False
    ):
        x0, eps = ode.split(z, ode.output(z, cur), cur)
        z = ode.join(x0, eps, prev)

    return z


def build_methods(config: Dict[str, Any], device: str) -> List[Tuple[str, Callable]]:
    """(name, fn(ode, z0, grid) -> state iterator) for every enabled method."""
    enabled = config.get("methods", DEFAULT_METHODS)
    gaussian_seed = int(config.get("gaussian_seed", 0))
    ife_initial = bool(config.get("ife_initial_estimate", True))
    methods: List[Tuple[str, Callable]] = []

    for name in enabled:
        if name == "gaussian":
            methods.append(
                (
                    "gaussian",
                    lambda ode, z0, grid: gaussian_states(
                        ode, z0, grid, make_generator(device, gaussian_seed)
                    ),
                )
            )
        elif name == "euler":
            methods.append(("euler", naive_states))
        elif name == "heun":
            methods.append(("heun", heun_states))
        elif name == "fixed_point":
            for iterations in config.get("fixed_point_iterations", [2, 4]):
                iterations = int(iterations)
                methods.append(
                    (
                        f"fixed_point_{iterations}",
                        lambda ode, z0, grid, j=iterations: fixed_point_states(
                            ode, z0, grid, j
                        ),
                    )
                )
        elif name == "ife":
            methods.append(
                (
                    "ife",
                    lambda ode, z0, grid: ife_states(ode, z0, grid, ife_initial),
                )
            )
        else:
            raise ValueError(f"Unknown method {name!r}.")

    return methods


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def video_ids(video_paths: List[str]) -> List[str]:
    """Index-prefixed ids, so a path listed twice gets two entries."""
    return [f"{i:03d}_{Path(p).stem}" for i, p in enumerate(video_paths)]


def load_video(path: str, inference_config) -> torch.Tensor:
    return preprocess_video(
        load_video_tensor(path, num_frames=inference_config.num_frames),
        height=inference_config.height,
        width=inference_config.width,
    )


def decode(pipe, latents: torch.Tensor, path: Optional[Path], fps: int) -> torch.Tensor:
    """VAE-decode latents; optionally save an MP4. Returns float32 CPU video in [-1, 1]."""
    latents = latents.to(device=pipe._execution_device, dtype=pipe.vae.dtype)
    video = pipe.decode_latents(latents)

    if path is not None:
        frames = pipe.video_processor.postprocess_video(video=video, output_type="pil")[0]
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


def relative_error(z: torch.Tensor, ref: torch.Tensor) -> float:
    z, ref = z.float(), ref.float()
    return ((z - ref).norm() / ref.norm().clamp_min(1e-12)).item()


def synchronize(device: torch.device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def check_guidance(config: Dict[str, Any], inference_config):
    guidance_scale = float(config.get("guidance_scale", 1.0))

    if guidance_scale != 1.0:
        raise ValueError(
            "This comparison runs without classifier-free guidance; set "
            f"guidance_scale: 1.0 (got {guidance_scale})."
        )

    if inference_config.guidance_scale != 1.0:
        LOGGER.info(
            "Ignoring guidance_scale=%s from the inference config; using 1.0.",
            inference_config.guidance_scale,
        )


# ---------------------------------------------------------------------------
# Mode: true_traj
# ---------------------------------------------------------------------------


def run_true_trajectory(config: Dict[str, Any]):
    video_paths, captions = config["video_paths"], config["captions"]
    inference_config = load_inference_config(DEFAULT_CONFIG_PATH)
    check_guidance(config, inference_config)

    save_dir = Path(config["true_trajectory_save_path"])
    save_dir.mkdir(parents=True, exist_ok=True)
    save_dtype = SAVE_DTYPES[config.get("true_trajectory_save_dtype", "float16")]
    overwrite = bool(config.get("overwrite_true_trajectory", False))

    pipe, device, _ = load_config_pipeline(inference_config)
    num_train_timesteps = pipe.scheduler.config.num_train_timesteps
    grid = timestep_grid(config["true_trajectory_steps"], num_train_timesteps)

    LOGGER.info(
        "Reference: naive DDIM inversion, %d steps (t=%d..%d), saved as %s.",
        len(grid) - 1,
        grid[0],
        grid[-1],
        save_dtype,
    )

    for video_id, video_path, caption in zip(video_ids(video_paths), video_paths, captions):
        path = save_dir / f"{video_id}.pt"

        if path.exists() and not overwrite:
            LOGGER.info("Skipping %s: %s exists.", video_id, path)
            continue

        LOGGER.info("Video %s: %s | caption: %s", video_id, video_path, caption)

        with torch.inference_mode():
            video = load_video(video_path, inference_config)
            z0 = encode_video(pipe, video).float()

            prompt_embeds = encode_text(
                pipe,
                caption,
                batch_size=z0.shape[0],
                device=pipe._execution_device,
                dtype=pipe.transformer.dtype,
            )
            ode = CogVideoXODE(
                pipe,
                prompt_embeds,
                inference_config.height,
                inference_config.width,
                z0.shape[1],
            )

            states = torch.empty((len(grid), *z0.shape), dtype=save_dtype)

            for k, z in enumerate(
                tqdm(naive_states(ode, z0, grid), total=len(grid), desc="Reference inversion")
            ):
                states[k] = z.to(device="cpu", dtype=save_dtype)

        torch.save(
            {
                "timesteps": torch.tensor(grid, dtype=torch.long),
                "latents": states,
                "clean_latents": z0.cpu(),
                "video_path": video_path,
                "caption": caption,
                "scheme": "naive_ddim_target_label",
                "height": inference_config.height,
                "width": inference_config.width,
                "num_frames": inference_config.num_frames,
            },
            path,
        )
        LOGGER.info(
            "Saved reference trajectory (%d states, %d NFE) to: %s",
            len(grid),
            ode.nfe,
            path,
        )
        del states


# ---------------------------------------------------------------------------
# Mode: approx_traj
# ---------------------------------------------------------------------------


def load_reference(path: Path) -> Dict[str, Any]:
    """Memory-map the reference so only the matched states are read."""
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except TypeError:  # torch < 2.1
        return torch.load(path, map_location="cpu")


def run_approx_trajectory(config: Dict[str, Any]):
    video_paths, captions = config["video_paths"], config["captions"]
    reconstruct = bool(config.get("reconstruct_videos", True))
    save_recon_videos = bool(config.get("save_recon_videos", True))
    save_trajectories = bool(config.get("save_approx_trajectories", False))

    inference_config = load_inference_config(DEFAULT_CONFIG_PATH)
    check_guidance(config, inference_config)
    fps = inference_config.fps

    ref_dir = Path(config["true_trajectory_save_path"])
    out_dir = Path(config["approx_trajectory_save_path"])
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe, device, _ = load_config_pipeline(inference_config)
    execution_device = pipe._execution_device
    num_train_timesteps = pipe.scheduler.config.num_train_timesteps

    grid = timestep_grid(config["approx_trajectory_steps"], num_train_timesteps)
    num_steps = len(grid) - 1
    methods = build_methods(config, device)

    error_fields = [f"err_t{t}" for t in grid[1:]]
    fields = [
        "video_id",
        "video",
        "caption",
        "method",
        "num_steps",
        "nfe_inversion",
        "nfe_reconstruction",
        "inversion_seconds",
        "mean_traj_error",
        "terminal_traj_error",
        *error_fields,
        "psnr",
        "latent_mse",
        "terminal_eps_std",
        "terminal_eps_spatial_corr",
        "terminal_eps_temporal_corr",
    ]

    csv_path = out_dir / f"trajectory_errors_K{num_steps}.csv"
    summary: Dict[str, List[Dict[str, Any]]] = {}

    LOGGER.info(
        "Approximate grid: %d steps (%s ... %s); methods: %s",
        num_steps,
        grid[:4],
        grid[-3:],
        [name for name, _ in methods],
    )

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        for video_id, video_path, caption in zip(
            video_ids(video_paths), video_paths, captions
        ):
            ref_path = ref_dir / f"{video_id}.pt"

            if not ref_path.exists():
                raise FileNotFoundError(
                    f"No reference trajectory for {video_id} at {ref_path}; "
                    "run with mode: true_traj first."
                )

            ref = load_reference(ref_path)

            if ref["caption"] != caption or ref["video_path"] != video_path:
                raise ValueError(
                    f"{ref_path} was built for a different video or caption."
                )

            ref_index = {int(t): i for i, t in enumerate(ref["timesteps"].tolist())}
            missing = [t for t in grid if t not in ref_index]

            if missing:
                raise ValueError(
                    f"Grid timesteps {missing} are not in the reference "
                    f"{ref_path}; use more true_trajectory_steps."
                )

            def reference_state(t: int) -> torch.Tensor:
                return ref["latents"][ref_index[t]].to(
                    device=execution_device, dtype=torch.float32
                )

            # Start from the reference's own clean latents, so every method
            # begins at exactly the same x_0.
            z0 = ref["clean_latents"].to(device=execution_device, dtype=torch.float32)
            base = {"video_id": video_id, "video": video_path, "caption": caption}
            video_dir = out_dir / video_id

            if save_recon_videos or save_trajectories:
                video_dir.mkdir(parents=True, exist_ok=True)

            LOGGER.info("Video %s: %s", video_id, video_path)

            with torch.inference_mode():
                prompt_embeds = encode_text(
                    pipe,
                    caption,
                    batch_size=z0.shape[0],
                    device=execution_device,
                    dtype=pipe.transformer.dtype,
                )
                ode = CogVideoXODE(
                    pipe,
                    prompt_embeds,
                    inference_config.height,
                    inference_config.width,
                    z0.shape[1],
                )

                pixels = load_video(video_path, inference_config) if reconstruct else None

                def reconstruct_row(name: str, z_T: torch.Tensor) -> Dict[str, Any]:
                    """DDIM-sample from z_T on the grid, decode, and score."""
                    if not reconstruct:
                        return {}

                    nfe_before = ode.nfe
                    recon = ddim_sample(ode, z_T, grid)
                    recon_video = decode(
                        pipe,
                        recon,
                        video_dir / f"recon_{name}_K{num_steps}.mp4"
                        if save_recon_videos
                        else None,
                        fps,
                    )

                    return {
                        "nfe_reconstruction": ode.nfe - nfe_before,
                        "psnr": video_psnr(recon_video, pixels),
                        "latent_mse": (recon - z0).pow(2).mean().item(),
                    }

                if reconstruct:
                    vae_video = decode(
                        pipe,
                        z0,
                        video_dir / "recon_vae_only.mp4" if save_recon_videos else None,
                        fps,
                    )
                    writer.writerow(
                        {
                            **base,
                            "method": "vae_only",
                            "psnr": video_psnr(vae_video, pixels),
                            "latent_mse": 0.0,
                        }
                    )

                    # The reference's own terminal noise, sampled with K steps.
                    row = {
                        **base,
                        "method": "reference",
                        "num_steps": num_steps,
                        **reconstruct_row("reference", reference_state(grid[-1])),
                    }
                    writer.writerow(row)
                    summary.setdefault("reference", []).append(row)

                for name, states_fn in methods:
                    LOGGER.info("%s: inverting with %d steps.", name, num_steps)

                    nfe_before = ode.nfe
                    errors: Dict[str, float] = {}
                    kept: List[torch.Tensor] = []
                    z_T = None

                    synchronize(execution_device)
                    start = time.perf_counter()

                    for t, z in zip(
                        grid,
                        tqdm(states_fn(ode, z0, grid), total=len(grid), desc=name, leave=False),
                    ):
                        if t != grid[0]:
                            errors[f"err_t{t}"] = relative_error(z, reference_state(t))

                        if save_trajectories:
                            kept.append(z.to(device="cpu", dtype=torch.float16))

                        z_T = z

                    synchronize(execution_device)
                    seconds = time.perf_counter() - start
                    nfe_inversion = ode.nfe - nfe_before

                    stats = noise_statistics(
                        pipe.scheduler, z0.cpu(), z_T.cpu(), grid[-1]
                    )

                    row = {
                        **base,
                        "method": name,
                        "num_steps": num_steps,
                        "nfe_inversion": nfe_inversion,
                        "inversion_seconds": round(seconds, 2),
                        "mean_traj_error": sum(errors.values()) / len(errors),
                        "terminal_traj_error": errors[f"err_t{grid[-1]}"],
                        **errors,
                        "terminal_eps_std": stats["eps_hat_std"],
                        "terminal_eps_spatial_corr": stats["eps_hat_spatial_corr"],
                        "terminal_eps_temporal_corr": stats["eps_hat_temporal_corr"],
                        **reconstruct_row(name, z_T),
                    }

                    writer.writerow(row)
                    csv_file.flush()
                    summary.setdefault(name, []).append(row)

                    if save_trajectories:
                        torch.save(
                            {
                                "timesteps": torch.tensor(grid),
                                "latents": torch.stack(kept),
                            },
                            video_dir / f"trajectory_{name}_K{num_steps}.pt",
                        )

                    LOGGER.info(
                        "%s: NFE=%d mean err=%.4f terminal err=%.4f%s",
                        name,
                        nfe_inversion,
                        row["mean_traj_error"],
                        row["terminal_traj_error"],
                        f" PSNR={row['psnr']:.2f} dB" if reconstruct else "",
                    )

                    del kept, z_T

            del ref

    LOGGER.info("Saved results to: %s", csv_path)
    log_summary(summary, reconstruct)


def log_summary(summary: Dict[str, List[Dict[str, Any]]], reconstruct: bool):
    """Mean over videos per method."""

    def mean(rows, key):
        values = [r[key] for r in rows if r.get(key) not in (None, "")]
        return sum(values) / len(values) if values else float("nan")

    LOGGER.info("%-16s %6s %10s %10s %8s", "method", "NFE", "mean err", "term err", "PSNR")

    for name, rows in summary.items():
        LOGGER.info(
            "%-16s %6s %10.4f %10.4f %8s",
            name,
            rows[0].get("nfe_inversion", "-"),
            mean(rows, "mean_traj_error"),
            mean(rows, "terminal_traj_error"),
            f"{mean(rows, 'psnr'):.2f}" if reconstruct else "-",
        )


# ---------------------------------------------------------------------------


def main():
    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["recon"]

    if len(config["captions"]) != len(config["video_paths"]):
        raise ValueError(
            f"captions are paired with video_paths by index, but there are "
            f"{len(config['captions'])} captions for {len(config['video_paths'])} videos."
        )

    mode = config.get("mode", "true_traj")

    if mode == "true_traj":
        run_true_trajectory(config)
    elif mode == "approx_traj":
        run_approx_trajectory(config)
    else:
        raise ValueError(f"mode must be 'true_traj' or 'approx_traj', got {mode!r}.")

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
