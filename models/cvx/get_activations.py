#!/usr/bin/env python3

"""
CogVideoX-2B Transformer activations for a given input video.

The input video is encoded with the CogVideoX VAE, noised to a chosen
diffusion timestep, and passed once through the Transformer. Outputs of the
selected Transformer blocks are recorded.

Model settings and the input video path (pipeline.input.video_path) are read
from inference_args.yaml by default. Activation settings (features_dir,
layers, timestep, prompt, seed) are read from act_args.yaml by default.

Example:

    python get_activations.py
    python get_activations.py --video_path ./clip.mp4
    python get_activations.py --config inference_args.yaml --act_config act_args.yaml

From Python:

    from get_activations import collect_activations

    result = collect_activations(pipe, video, noise_timestep=500,
                                 layer_indices=[0, 15, 29])
    result.activations[15]  # (batch, tokens, 1920)
"""

import argparse
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

from diffusion import add_noise, encode_text, encode_video, get_rotary_emb
from inference import build_arg_parser as build_inference_arg_parser
from utils import (
    LOGGER,
    load_config_pipeline,
    load_inference_config,
    load_yaml,
    make_generator,
    print_transformer_structure,
)
from video_processing import load_video_tensor, preprocess_video


DEFAULT_ACT_CONFIG_PATH = Path(__file__).with_name("act_args.yaml")


@dataclass
class ActivationConfig:
    """Activation-extraction settings read from the YAML config."""

    features_dir: str = "./features"
    layers: List[int] = field(
        default_factory=lambda: [0, 5, 10, 15, 20, 25, 29]
    )
    timestep: Union[int, List[int]] = 500
    prompt: str = ""
    seed: int = 42


def load_activation_config(config_path: str) -> ActivationConfig:
    """Build an ActivationConfig from the activations section of the YAML."""
    settings = load_yaml(config_path).get("activations") or {}

    allowed = {config_field.name for config_field in fields(ActivationConfig)}
    unknown = sorted(set(settings) - allowed)

    if unknown:
        raise ValueError(
            f"Unknown keys in the 'activations' section of {config_path}: "
            f"{', '.join(unknown)}"
        )

    config = ActivationConfig(**settings)

    if not isinstance(config.layers, list) or not config.layers:
        raise ValueError(
            f"activations.layers in {config_path} must be a non-empty list "
            "of block indices."
        )

    if config.prompt is None:
        config.prompt = ""

    return config


def get_module_output(output: Any) -> Optional[torch.Tensor]:
    """
    Extract a tensor from a module output.

    Transformer blocks can return a tensor, tuple, or another structured
    output depending on the Diffusers version. CogVideoX blocks return
    (hidden_states, encoder_hidden_states), so this picks the video tokens.
    """
    if torch.is_tensor(output):
        return output

    if isinstance(output, tuple):
        for item in output:
            if torch.is_tensor(item):
                return item

    if isinstance(output, list):
        for item in output:
            if torch.is_tensor(item):
                return item

    if hasattr(output, "sample") and torch.is_tensor(output.sample):
        return output.sample

    if hasattr(output, "hidden_states") and torch.is_tensor(output.hidden_states):
        return output.hidden_states

    return None


class _StopForward(Exception):
    """Raised after the deepest requested block to skip the remaining ones."""


class ActivationRecorder:
    """
    Records outputs from selected Transformer blocks for one forward pass.

    Activations are moved to CPU immediately to avoid keeping GPU memory
    occupied. After the deepest selected block runs, _StopForward is raised
    so later blocks and the output head are skipped.

    Use as a context manager so hooks are always removed:

        with ActivationRecorder(transformer, [0, 15]) as recorder:
            ...
        recorder.activations[15]

    With stop_early=False the forward pass runs to completion, e.g. when its
    output is still needed. reduce_fn, if given, maps each (batch, tokens,
    dim) activation, still on its device, to a tensor or a dict of tensors
    (e.g. pooled features); the result is moved to CPU and stored instead of
    the full activation.
    """

    def __init__(
        self,
        transformer: torch.nn.Module,
        layer_ids: List[int],
        save_dtype: Optional[torch.dtype] = None,
        stop_early: bool = True,
        reduce_fn: Optional[
            Callable[[torch.Tensor], Union[torch.Tensor, Dict[str, torch.Tensor]]]
        ] = None,
    ):
        self.transformer = transformer
        self.layer_ids = sorted(set(layer_ids))
        self.save_dtype = save_dtype
        self.stop_early = stop_early
        self.reduce_fn = reduce_fn

        self.activations: Dict[
            int, Union[torch.Tensor, Dict[str, torch.Tensor]]
        ] = {}
        self.hooks = []

    def _make_hook(self, layer_id: int, stop_after: bool):
        def hook(
            module: torch.nn.Module,
            inputs: tuple,
            output: Any,
        ):
            activation = get_module_output(output)

            if activation is None:
                LOGGER.warning(
                    "Could not extract a tensor from layer %d output of type %s",
                    layer_id,
                    type(output),
                )
            else:
                # Detach from the computation graph and move off the GPU.
                activation = activation.detach()

                # Debug: this runs on every forward pass.
                LOGGER.debug(
                    "Captured layer=%d shape=%s",
                    layer_id,
                    tuple(activation.shape),
                )

                if self.reduce_fn is not None:
                    # Reduced on the activation's device, so only the
                    # (small) result is copied to CPU.
                    reduced = self.reduce_fn(activation)

                    if torch.is_tensor(reduced):
                        self.activations[layer_id] = self._to_cpu(reduced)
                    else:
                        self.activations[layer_id] = {
                            key: self._to_cpu(value)
                            for key, value in reduced.items()
                        }
                else:
                    self.activations[layer_id] = self._to_cpu(activation)

            if stop_after and self.stop_early:
                raise _StopForward

        return hook

    def _to_cpu(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.save_dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(self.save_dtype)

        return tensor.cpu().contiguous()

    def register(self):
        """Register hooks on selected transformer blocks."""
        if not hasattr(self.transformer, "transformer_blocks"):
            raise AttributeError(
                "The loaded transformer does not expose "
                "'transformer_blocks'. Inspect pipe.transformer.named_modules()."
            )

        blocks = self.transformer.transformer_blocks
        last_layer_id = self.layer_ids[-1]

        for layer_id in self.layer_ids:
            if layer_id < 0 or layer_id >= len(blocks):
                raise IndexError(
                    f"Layer {layer_id} is invalid. "
                    f"The transformer has {len(blocks)} blocks."
                )

        for layer_id in self.layer_ids:
            module = blocks[layer_id]

            hook = module.register_forward_hook(
                self._make_hook(layer_id, stop_after=layer_id == last_layer_id)
            )
            self.hooks.append(hook)

            LOGGER.debug(
                "Registered activation hook on transformer_blocks.%d (%s)",
                layer_id,
                type(module).__name__,
            )

    def remove(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()

        self.hooks.clear()

    def __enter__(self) -> "ActivationRecorder":
        self.register()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.remove()
        # Swallow only the early-exit signal.
        return exc_type is _StopForward


@dataclass
class ActivationResult:
    """Activations from one noised forward pass."""

    # layer index -> (batch, tokens, hidden_dim) video-token hidden states
    activations: Dict[int, torch.Tensor]
    # (latent_frames, patch_rows, patch_cols); tokens = product of these
    token_grid: Tuple[int, int, int]
    # (batch,) diffusion timestep used for each video
    timesteps: torch.Tensor


def collect_activations(
    pipe,
    raw_rgb_video: torch.Tensor,
    noise_timestep: Union[int, Sequence[int], torch.Tensor],
    layer_indices: List[int],
    prompt: str = "",
    height: int = 480,
    width: int = 720,
    generator: Optional[torch.Generator] = None,
    save_dtype: Optional[torch.dtype] = None,
) -> ActivationResult:
    """
    Collect Transformer block activations for a real video at a timestep.

    The video is encoded with the CogVideoX VAE, noised to noise_timestep
    with the pipeline's scheduler, and passed once through the Transformer.

    Args:
        pipe: A loaded CogVideoXPipeline.
        raw_rgb_video: (batch, frames, 3, H, W) tensor, uint8 in [0, 255] or
            float in [0, 1]. frames must be 4k + 1 (e.g. 49).
        noise_timestep: Diffusion timestep in [0, 1000), shared by the batch
            or given per video. 0 is clean, 999 is pure noise.
        layer_indices: Transformer block indices to record.
        prompt: Text conditioning. "" uses the unconditional embedding.
        height, width: Resolution the video is resized to before encoding.
        generator: Seeds VAE latent sampling and the injected noise.
        save_dtype: dtype for stored activations; None keeps the model dtype.
    """
    with torch.inference_mode():
        video = preprocess_video(raw_rgb_video, height=height, width=width)
        latents = encode_video(pipe, video, generator=generator)
        LOGGER.debug("VAE latents shape: %s", tuple(latents.shape))

        noisy_latents, _, timesteps = add_noise(
            pipe.scheduler, latents, noise_timestep, generator=generator
        )
        LOGGER.debug("Noised latents to timesteps %s", timesteps.tolist())

        prompt_embeds = encode_text(
            pipe,
            prompt,
            batch_size=latents.shape[0],
            device=pipe._execution_device,
            dtype=pipe.transformer.dtype,
        )

        return collect_latent_activations(
            pipe,
            noisy_latents,
            timesteps,
            layer_indices,
            prompt_embeds,
            height=height,
            width=width,
            save_dtype=save_dtype,
        )


def collect_latent_activations(
    pipe,
    noisy_latents: torch.Tensor,
    timesteps: torch.Tensor,
    layer_indices: List[int],
    prompt_embeds: torch.Tensor,
    height: int = 480,
    width: int = 720,
    save_dtype: Optional[torch.dtype] = None,
) -> ActivationResult:
    """
    Collect Transformer block activations for already-noised latents.

    Args:
        noisy_latents: (batch, latent_frames, channels, H / 8, W / 8) latents,
            e.g. from diffusion.add_noise.
        timesteps: (batch,) timesteps the latents were noised to.
        prompt_embeds: (batch, 226, 4096) text embeddings from encode_text.
        height, width: Pixel resolution the latents were encoded from.
    """
    transformer = pipe.transformer
    device = pipe._execution_device
    latent_frames = noisy_latents.shape[1]

    with torch.inference_mode():
        image_rotary_emb = get_rotary_emb(
            pipe, height, width, latent_frames, device
        )

        with ActivationRecorder(
            transformer, layer_indices, save_dtype=save_dtype
        ) as recorder:
            transformer(
                hidden_states=noisy_latents.to(device, transformer.dtype),
                encoder_hidden_states=prompt_embeds,
                timestep=timesteps.to(device),
                image_rotary_emb=image_rotary_emb,
                return_dict=False,
            )

    patch_size = transformer.config.patch_size
    patch_size_t = getattr(transformer.config, "patch_size_t", None) or 1
    token_grid = (
        latent_frames // patch_size_t,
        noisy_latents.shape[-2] // patch_size,
        noisy_latents.shape[-1] // patch_size,
    )

    return ActivationResult(
        activations=recorder.activations,
        token_grid=token_grid,
        timesteps=timesteps.cpu(),
    )


def save_activations(
    result: ActivationResult,
    features_dir: str,
    metadata: Optional[Dict[str, Any]] = None,
):
    """Save one .pt file per recorded Transformer layer."""
    features_dir = Path(features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)

    for layer_id, activation in sorted(result.activations.items()):
        output_path = features_dir / f"layer_{layer_id:02d}.pt"

        payload = {
            "layer_id": layer_id,
            "module_name": f"transformer_blocks.{layer_id}",
            "timestep": result.timesteps.tolist(),
            "token_grid": result.token_grid,
            "shape": tuple(activation.shape),
            "dtype": str(activation.dtype),
            "activation": activation,
            **(metadata or {}),
        }

        torch.save(payload, output_path)

        LOGGER.info(
            "Saved layer %d activation %s to %s",
            layer_id,
            tuple(activation.shape),
            output_path,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Extend the inference arguments with activation options."""
    parser = build_inference_arg_parser()
    parser.description = (
        "Encode a video with CogVideoX-2B, noise it to a timestep, and "
        "extract intermediate Transformer activations."
    )

    parser.add_argument(
        "--act_config",
        type=str,
        default=str(DEFAULT_ACT_CONFIG_PATH),
        help="Path to the activation-extraction YAML config.",
    )

    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="Input video. Overrides pipeline.input.video_path in --config.",
    )

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    config = load_inference_config(args.config)
    act_config = load_activation_config(args.act_config)
    LOGGER.info("Loaded inference config from: %s", args.config)
    LOGGER.info("Loaded activation config from: %s", args.act_config)

    video_path = args.video_path or config.video_path

    if not video_path:
        raise ValueError(
            "No input video. Set pipeline.input.video_path in "
            f"{args.config} or pass --video_path."
        )

    pipe, device, dtype = load_config_pipeline(config)

    if config.print_model_structure:
        print_transformer_structure(pipe)

    video = load_video_tensor(video_path, num_frames=config.num_frames)

    generator = make_generator(device, act_config.seed)

    result = collect_activations(
        pipe=pipe,
        raw_rgb_video=video,
        noise_timestep=act_config.timestep,
        layer_indices=act_config.layers,
        prompt=act_config.prompt,
        height=config.height,
        width=config.width,
        generator=generator,
        save_dtype=dtype,
    )

    save_activations(
        result,
        act_config.features_dir,
        metadata={"prompt": act_config.prompt, "video_path": video_path},
    )

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
