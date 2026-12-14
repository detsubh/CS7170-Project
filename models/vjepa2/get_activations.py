#!/usr/bin/env python3

"""
V-JEPA 2 encoder activations for a given input video.

The video is sampled to num_frames, resized and normalized, and passed once
through the encoder. Outputs of the selected encoder blocks are recorded;
the forward pass stops after the deepest one, so the predictor never runs.
Unlike the CogVideoX version there is no VAE, noise, timestep, or prompt.

Model settings, the input video path (input.video_path), and the
activation settings (features_dir, layers) are read from model_args.yaml.

    python get_activations.py
    python get_activations.py --video_path ./clip.mp4

From Python:

    from get_activations import collect_activations

    result = collect_activations(model, pixel_values, layer_indices=[8, 14])
    result.activations[14]  # (batch, tokens, hidden_size)
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from utils import (
    DEFAULT_CONFIG_PATH,
    LOGGER,
    get_encoder_blocks,
    load_activation_config,
    load_model,
    load_model_config,
)
from video_processing import load_processor, load_video_tensor, preprocess_video


def get_module_output(output: Any) -> Optional[torch.Tensor]:
    """
    Extract the hidden-states tensor from a block output. VJEPA2Layer
    returns a tuple whose first tensor is the hidden states.
    """
    if torch.is_tensor(output):
        return output

    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item

    if hasattr(output, "hidden_states") and torch.is_tensor(output.hidden_states):
        return output.hidden_states

    return None


class _StopForward(Exception):
    """Raised after the deepest requested block to skip the rest."""


class ActivationRecorder:
    """
    Records outputs of selected blocks for one forward pass. Same as
    models/DiTs/get_activations.py, but takes the block list instead of
    looking up transformer_blocks.

    Activations are moved to CPU immediately. After the deepest selected
    block runs, _StopForward is raised so later blocks, the encoder's final
    layer norm, and the predictor are skipped. Use as a context manager:

        with ActivationRecorder(blocks, [8, 14]) as recorder:
            model(pixel_values_videos=x)
        recorder.activations[14]
    """

    def __init__(
        self,
        blocks: torch.nn.ModuleList,
        layer_ids: List[int],
        save_dtype: Optional[torch.dtype] = None,
    ):
        self.blocks = blocks
        self.layer_ids = sorted(set(layer_ids))
        self.save_dtype = save_dtype

        self.activations: Dict[int, torch.Tensor] = {}
        self.hooks = []

    def _make_hook(self, layer_id: int, stop_after: bool):
        def hook(module: torch.nn.Module, inputs: tuple, output: Any):
            activation = get_module_output(output)

            if activation is None:
                LOGGER.warning(
                    "Could not extract a tensor from layer %d output of type %s",
                    layer_id,
                    type(output),
                )
            else:
                activation = activation.detach()

                if self.save_dtype is not None and activation.is_floating_point():
                    activation = activation.to(self.save_dtype)

                self.activations[layer_id] = activation.cpu().contiguous()

                LOGGER.debug(
                    "Captured layer=%d shape=%s", layer_id, tuple(activation.shape)
                )

            if stop_after:
                raise _StopForward

        return hook

    def register(self):
        """Register hooks on the selected blocks."""
        for layer_id in self.layer_ids:
            if layer_id < 0 or layer_id >= len(self.blocks):
                raise IndexError(
                    f"Layer {layer_id} is invalid. "
                    f"The encoder has {len(self.blocks)} blocks."
                )

        last_layer_id = self.layer_ids[-1]

        for layer_id in self.layer_ids:
            self.hooks.append(
                self.blocks[layer_id].register_forward_hook(
                    self._make_hook(layer_id, stop_after=layer_id == last_layer_id)
                )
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
    """Activations from one encoder forward pass."""

    # layer index -> (batch, tokens, hidden_size)
    activations: Dict[int, torch.Tensor]
    # (frames / tubelet, rows, cols); tokens = product of these
    token_grid: Tuple[int, int, int]


def token_grid_for(model, num_frames: int, height: int, width: int) -> Tuple[int, int, int]:
    """Token grid of the encoder for an input of the given shape."""
    patch_size = getattr(model.config, "patch_size", 16)
    tubelet_size = getattr(model.config, "tubelet_size", 2)

    return (num_frames // tubelet_size, height // patch_size, width // patch_size)


def collect_activations(
    model,
    pixel_values: torch.Tensor,
    layer_indices: List[int],
    save_dtype: Optional[torch.dtype] = None,
) -> ActivationResult:
    """
    Run the encoder on preprocessed video and record the selected blocks.

    Args:
        model: A loaded VJEPA2Model.
        pixel_values: (batch, frames, 3, H, W) from preprocess_video.
        layer_indices: Encoder block indices to record.
        save_dtype: dtype for stored activations; None keeps the model dtype.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    with torch.inference_mode():
        with ActivationRecorder(
            get_encoder_blocks(model), layer_indices, save_dtype=save_dtype
        ) as recorder:
            model(pixel_values_videos=pixel_values.to(device, dtype))

    _, num_frames, _, height, width = pixel_values.shape
    token_grid = token_grid_for(model, num_frames, height, width)
    num_tokens = token_grid[0] * token_grid[1] * token_grid[2]

    for layer_id, activation in recorder.activations.items():
        if activation.shape[1] != num_tokens:
            raise RuntimeError(
                f"Layer {layer_id} has {activation.shape[1]} tokens, expected "
                f"{num_tokens} for token grid {token_grid}. Check patch_size "
                "and tubelet_size in the model config."
            )

    return ActivationResult(activations=recorder.activations, token_grid=token_grid)


def save_activations(
    result: ActivationResult,
    features_dir: str,
    metadata: Optional[Dict[str, Any]] = None,
):
    """Save one .pt file per recorded encoder block."""
    features_dir = Path(features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)

    for layer_id, activation in sorted(result.activations.items()):
        output_path = features_dir / f"layer_{layer_id:02d}.pt"

        torch.save(
            {
                "layer_id": layer_id,
                "module_name": f"encoder.layer.{layer_id}",
                "token_grid": result.token_grid,
                "shape": tuple(activation.shape),
                "dtype": str(activation.dtype),
                "activation": activation,
                **(metadata or {}),
            },
            output_path,
        )

        LOGGER.info(
            "Saved layer %d activation %s to %s",
            layer_id,
            tuple(activation.shape),
            output_path,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract V-JEPA 2 encoder activations for one video."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the YAML config.",
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="Input video. Overrides input.video_path in --config.",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()

    config = load_model_config(args.config)
    act_config = load_activation_config(args.config)
    LOGGER.info("Loaded config from: %s", args.config)

    video_path = args.video_path or config.video_path

    if not video_path:
        raise ValueError(
            f"No input video. Set input.video_path in {args.config} "
            "or pass --video_path."
        )

    model, _, dtype = load_model(config)
    processor = (
        load_processor(config.model_path, config.local_files_only)
        if config.resize_mode == "processor"
        else None
    )

    pixel_values = preprocess_video(
        load_video_tensor(video_path, num_frames=config.num_frames),
        resolution=config.resolution,
        resize_mode=config.resize_mode,
        processor=processor,
    )

    result = collect_activations(
        model, pixel_values, act_config.layers, save_dtype=dtype
    )

    save_activations(
        result,
        act_config.features_dir,
        metadata={"video_path": video_path, "model_path": config.model_path},
    )

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
