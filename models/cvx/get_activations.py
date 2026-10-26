#!/usr/bin/env python3

"""
CogVideoX-2B inference with intermediate activation extraction.

Inference settings are read from the same YAML config as run.py
(inference_args.yaml by default). Activation settings (features_dir, layers,
max_invocations) are read from act_args.yaml by default.

Example:

    python get_activations.py
    python get_activations.py --config inference_args.yaml --act_config act_args.yaml
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from run import (
    LOGGER,
    build_arg_parser as build_inference_arg_parser,
    load_inference_config,
    load_pipeline,
    load_yaml,
    print_transformer_structure,
    resolve_device_and_dtype,
    run_inference,
)


DEFAULT_ACT_CONFIG_PATH = Path(__file__).with_name("act_args.yaml")


@dataclass
class ActivationConfig:
    """Activation-extraction settings read from the YAML config."""

    features_dir: str = "./features"
    layers: List[int] = field(
        default_factory=lambda: [0, 5, 10, 15, 20, 25, 29]
    )
    max_invocations: Optional[int] = None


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

    return config


def get_module_output(output: Any) -> Optional[torch.Tensor]:
    """
    Extract a tensor from a module output.

    Transformer blocks can return a tensor, tuple, or another structured
    output depending on the Diffusers version.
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


class ActivationRecorder:
    """
    Records outputs from selected Transformer blocks.

    Activations are moved to CPU immediately after each forward pass to avoid
    keeping GPU memory occupied.

    Saved structure for each layer:

        {
            "layer_id": int,
            "module_name": str,
            "records": [
                {
                    "invocation": int,
                    "shape": tuple,
                    "dtype": str,
                    "activation": torch.Tensor,
                },
                ...
            ],
        }

    Each invocation normally corresponds to a Transformer execution during
    the diffusion denoising loop. Classifier-free guidance or implementation
    details may cause more than one invocation per denoising step.
    """

    def __init__(
        self,
        transformer: torch.nn.Module,
        layer_ids: List[int],
        features_dir: str,
        save_dtype: torch.dtype = torch.float16,
        max_invocations: Optional[int] = None,
    ):
        self.transformer = transformer
        self.layer_ids = layer_ids
        self.features_dir = Path(features_dir)
        self.features_dir.mkdir(parents=True, exist_ok=True)

        self.save_dtype = save_dtype
        self.max_invocations = max_invocations

        self.records: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        self.invocation_counts: Dict[int, int] = defaultdict(int)
        self.hooks = []

    def _make_hook(self, layer_id: int, module_name: str):
        def hook(
            module: torch.nn.Module,
            inputs: tuple,
            output: Any,
        ):
            invocation = self.invocation_counts[layer_id]
            self.invocation_counts[layer_id] += 1

            if (
                self.max_invocations is not None
                and invocation >= self.max_invocations
            ):
                return

            activation = get_module_output(output)

            if activation is None:
                LOGGER.warning(
                    "Could not extract a tensor from layer %d output of type %s",
                    layer_id,
                    type(output),
                )
                return

            # Detach from the computation graph and move off the GPU.
            activation = activation.detach()

            if self.save_dtype is not None and activation.is_floating_point():
                activation = activation.to(self.save_dtype)

            activation = activation.cpu().contiguous()

            record = {
                "invocation": invocation,
                "shape": tuple(activation.shape),
                "dtype": str(activation.dtype),
                "activation": activation,
            }

            self.records[layer_id].append(record)

            LOGGER.info(
                "Captured layer=%d invocation=%d shape=%s",
                layer_id,
                invocation,
                tuple(activation.shape),
            )

        return hook

    def register(self):
        """Register hooks on selected transformer blocks."""
        if not hasattr(self.transformer, "transformer_blocks"):
            raise AttributeError(
                "The loaded transformer does not expose "
                "'transformer_blocks'. Inspect pipe.transformer.named_modules()."
            )

        blocks = self.transformer.transformer_blocks

        for layer_id in self.layer_ids:
            if layer_id < 0 or layer_id >= len(blocks):
                raise IndexError(
                    f"Layer {layer_id} is invalid. "
                    f"The transformer has {len(blocks)} blocks."
                )

            module = blocks[layer_id]
            module_name = f"transformer_blocks.{layer_id}"

            hook = module.register_forward_hook(
                self._make_hook(layer_id, module_name)
            )
            self.hooks.append(hook)

            LOGGER.info(
                "Registered activation hook on %s (%s)",
                module_name,
                type(module).__name__,
            )

    def remove(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()

        self.hooks.clear()

    def save(self):
        """Save one .pt file per selected Transformer layer."""
        for layer_id in self.layer_ids:
            output_path = self.features_dir / f"layer_{layer_id:02d}.pt"

            payload = {
                "layer_id": layer_id,
                "module_name": f"transformer_blocks.{layer_id}",
                "num_records": len(self.records[layer_id]),
                "records": self.records[layer_id],
            }

            torch.save(payload, output_path)

            LOGGER.info(
                "Saved %d activations for layer %d to %s",
                len(self.records[layer_id]),
                layer_id,
                output_path,
            )


def build_arg_parser() -> argparse.ArgumentParser:
    """Extend the inference arguments with the activation config path."""
    parser = build_inference_arg_parser()
    parser.description = (
        "Run CogVideoX-2B inference and extract intermediate "
        "Transformer activations."
    )

    parser.add_argument(
        "--act_config",
        type=str,
        default=str(DEFAULT_ACT_CONFIG_PATH),
        help="Path to the activation-extraction YAML config.",
    )

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    config = load_inference_config(args.config)
    act_config = load_activation_config(args.act_config)
    LOGGER.info("Loaded inference config from: %s", args.config)
    LOGGER.info("Loaded activation config from: %s", args.act_config)

    device, dtype = resolve_device_and_dtype(config.dtype)

    pipe = load_pipeline(
        model_path=config.model_path,
        dtype=dtype,
        device=device,
        local_files_only=config.local_files_only,
        cpu_offload=config.cpu_offload,
    )

    if config.print_model_structure:
        print_transformer_structure(pipe)

    recorder = ActivationRecorder(
        transformer=pipe.transformer,
        layer_ids=act_config.layers,
        features_dir=act_config.features_dir,
        save_dtype=dtype,
        max_invocations=act_config.max_invocations,
    )

    recorder.register()

    try:
        run_inference(
            pipe=pipe,
            prompt=config.prompt,
            output_video=config.output_video,
            device=device,
            num_frames=config.num_frames,
            height=config.height,
            width=config.width,
            num_inference_steps=config.num_inference_steps,
            guidance_scale=config.guidance_scale,
            seed=config.seed,
            fps=config.fps,
        )
    finally:
        recorder.remove()
        recorder.save()

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
