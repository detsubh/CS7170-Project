#!/usr/bin/env python3

"""
Record VideoMAEv2 encoder activations for one video.

The preprocessed video goes once through the encoder; outputs of the selected
blocks are recorded and the forward pass stops after the deepest one. Saves
one layer_XX.pt per block (features_dir). Settings come from the model and
get_activations sections of args.yaml. cache_data.py uses ActivationRecorder
(via collect_activations) with a reduce_fn that pools each block output.

    python get_activations.py [--video_path ./clip.mp4]
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch

from models.videomae.utils import (
    DEFAULT_CONFIG_PATH,
    LOGGER,
    get_encoder_blocks,
    load_activation_config,
    load_model,
    load_model_config,
    resolve_layers,
)
from models.videomae.video_processing import load_and_preprocess


def get_module_output(output: Any) -> Optional[torch.Tensor]:
    """
    Extract the hidden-states tensor from a block output. The
    videomaev2_vit Block returns a plain tensor; tuples are handled too.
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


ReduceFn = Callable[[torch.Tensor], Union[torch.Tensor, Dict[str, torch.Tensor]]]


class ActivationRecorder:
    """
    Records outputs of selected blocks for one forward pass, moved to CPU.
    Stops the forward pass after the deepest selected block. Use as a
    context manager:

        with ActivationRecorder(blocks, [4, 7]) as recorder:
            model(pixel_values=x)
        recorder.activations[7]

    With stop_early=False the forward pass runs to completion. reduce_fn, if
    given, maps each (batch, tokens, dim) activation, still on its device,
    to a tensor or a dict of tensors (e.g. pooled features); the result is
    moved to CPU and stored instead of the full activation. expected_tokens,
    if given, is checked against every activation before reduce_fn.
    """

    def __init__(
        self,
        blocks: torch.nn.ModuleList,
        layer_ids: List[int],
        save_dtype: Optional[torch.dtype] = None,
        stop_early: bool = True,
        reduce_fn: Optional[ReduceFn] = None,
        expected_tokens: Optional[int] = None,
    ):
        self.blocks = blocks
        self.layer_ids = sorted(set(layer_ids))
        self.save_dtype = save_dtype
        self.stop_early = stop_early
        self.reduce_fn = reduce_fn
        self.expected_tokens = expected_tokens

        self.activations: Dict[int, Union[torch.Tensor, Dict[str, torch.Tensor]]] = {}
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

                LOGGER.debug(
                    "Captured layer=%d shape=%s", layer_id, tuple(activation.shape)
                )

                if (
                    self.expected_tokens is not None
                    and activation.shape[1] != self.expected_tokens
                ):
                    raise RuntimeError(
                        f"Layer {layer_id} has {activation.shape[1]} tokens, "
                        f"expected {self.expected_tokens}. Check patch_size and "
                        "tubelet_size of the encoder."
                    )

                if self.reduce_fn is not None:
                    # Reduced on the activation's device, so only the (small)
                    # result is copied to CPU.
                    reduced = self.reduce_fn(activation)

                    if torch.is_tensor(reduced):
                        self.activations[layer_id] = self._to_cpu(reduced)
                    else:
                        self.activations[layer_id] = {
                            key: self._to_cpu(value) for key, value in reduced.items()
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

    # layer index -> (batch, tokens, hidden_size), or reduce_fn's output
    activations: Dict[int, Union[torch.Tensor, Dict[str, torch.Tensor]]]
    # (frames / tubelet, rows, cols); tokens = product of these
    token_grid: Tuple[int, int, int]


def token_grid_for(model, num_frames: int, height: int, width: int) -> Tuple[int, int, int]:
    """Token grid of the encoder for an input of the given shape."""
    return (
        num_frames // model.tubelet_size,
        height // model.patch_size,
        width // model.patch_size,
    )


def collect_activations(
    model,
    pixel_values: torch.Tensor,
    layer_indices: List[int],
    save_dtype: Optional[torch.dtype] = None,
    reduce_fn: Optional[ReduceFn] = None,
) -> ActivationResult:
    """
    Run the encoder on preprocessed video and record the selected blocks.

    Args:
        model: A loaded videomaev2_vit.VisionTransformer (utils.load_model).
        pixel_values: (batch, frames, 3, H, W) from preprocess_video.
        layer_indices: Encoder block indices to record.
        save_dtype: dtype for stored activations; None keeps the model dtype.
        reduce_fn: Applied to each (batch, tokens, dim) block output on the
            model's device (see ActivationRecorder); None stores it whole.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    _, num_frames, _, height, width = pixel_values.shape
    token_grid = token_grid_for(model, num_frames, height, width)
    num_tokens = token_grid[0] * token_grid[1] * token_grid[2]

    with torch.inference_mode():
        with ActivationRecorder(
            get_encoder_blocks(model),
            layer_indices,
            save_dtype=save_dtype,
            reduce_fn=reduce_fn,
            expected_tokens=num_tokens,
        ) as recorder:
            # The encoder takes (batch, 3, frames, H, W).
            model(pixel_values.permute(0, 2, 1, 3, 4).to(device, dtype))

    missing = [layer for layer in layer_indices if layer not in recorder.activations]

    if missing:
        raise RuntimeError(f"No activations recorded for layers {missing}.")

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
                "module_name": f"blocks.{layer_id}",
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
        description="Extract VideoMAEv2 encoder activations for one video."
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
        help="Input video. Overrides get_activations.video_path in --config.",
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
            f"No input video. Set get_activations.video_path in {args.config} "
            "or pass --video_path."
        )

    model, _, dtype = load_model(config)

    pixel_values = load_and_preprocess(video_path, config)

    layers = resolve_layers(act_config.layers, len(get_encoder_blocks(model)))
    result = collect_activations(model, pixel_values, layers, save_dtype=dtype)

    save_activations(
        result,
        act_config.features_dir,
        metadata={
            "video_path": video_path,
            "checkpoint_path": config.checkpoint_path,
            "arch": config.arch,
        },
    )

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
