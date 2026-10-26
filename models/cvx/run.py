#!/usr/bin/env python3

"""
CogVideoX-2B local inference.

All settings are read from a YAML config (inference_args.yaml next to this
script by default):

    python run.py
    python run.py --config inference_args.yaml

To also extract intermediate Transformer activations, use get_activations.py.

Recommended CogVideoX-2B settings:

    dtype: float16
    resolution: 720 x 480
    number of frames: 49
    number of inference steps: 50 for normal generation
"""

import argparse
import logging
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import yaml
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

LOGGER = logging.getLogger("cogvideox")

DEFAULT_CONFIG_PATH = Path(__file__).with_name("inference_args.yaml")


@dataclass
class InferenceConfig:
    """Inference settings read from the YAML config."""

    prompt: str
    output_video: str = "./output.mp4"
    model_path: str = "THUDM/CogVideoX-2b"
    dtype: str = "float16"
    num_frames: int = 49
    height: int = 480
    width: int = 720
    num_inference_steps: int = 50
    guidance_scale: float = 6.0
    seed: int = 42
    fps: int = 8
    local_files_only: bool = False
    cpu_offload: bool = True
    print_model_structure: bool = False


def load_yaml(config_path: str) -> Dict[str, Any]:
    """Read a YAML file whose top level is a mapping."""
    with open(config_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping.")

    return data


def load_inference_config(config_path: str) -> InferenceConfig:
    """
    Build an InferenceConfig from the YAML config.

    The prompt comes from pipeline.input.prompt, the output video path from
    pipeline.output.result_path, and everything else from the inference
    section. Keys missing from the inference section keep their defaults.
    """
    data = load_yaml(config_path)

    pipeline = data.get("pipeline") or {}
    inputs = pipeline.get("input") or {}
    outputs = pipeline.get("output") or {}
    settings = dict(data.get("inference") or {})

    allowed = {field.name for field in fields(InferenceConfig)}
    allowed -= {"prompt", "output_video"}
    unknown = sorted(set(settings) - allowed)

    if unknown:
        raise ValueError(
            f"Unknown keys in the 'inference' section of {config_path}: "
            f"{', '.join(unknown)}"
        )

    prompt = inputs.get("prompt")

    if not prompt:
        raise ValueError(f"pipeline.input.prompt must be set in {config_path}.")

    if outputs.get("result_path"):
        settings["output_video"] = outputs["result_path"]

    return InferenceConfig(prompt=prompt, **settings)


def parse_dtype(dtype_name: str) -> torch.dtype:
    """Convert a command-line dtype string into a PyTorch dtype."""
    dtype_name = dtype_name.lower()

    if dtype_name in {"fp16", "float16", "half"}:
        return torch.float16

    if dtype_name in {"bf16", "bfloat16"}:
        return torch.bfloat16

    if dtype_name in {"fp32", "float32"}:
        return torch.float32

    raise ValueError(
        f"Unsupported dtype '{dtype_name}'. "
        "Choose from float16, bfloat16, or float32."
    )


def get_device() -> str:
    """Select CUDA when available, otherwise CPU."""
    if torch.cuda.is_available():
        return "cuda"

    LOGGER.warning("CUDA is not available. Inference will run on CPU.")
    return "cpu"


def resolve_device_and_dtype(dtype_name: str) -> Tuple[str, torch.dtype]:
    """Select the device and a dtype that is supported on it."""
    if not torch.cuda.is_available():
        LOGGER.warning(
            "CUDA is unavailable. CogVideoX-2B inference on CPU may be "
            "extremely slow and memory intensive."
        )

    device = get_device()
    dtype = parse_dtype(dtype_name)

    # float16 is the normal CogVideoX-2B choice. CPU float16 support is
    # limited, so use float32 automatically when running without CUDA.
    if device == "cpu" and dtype != torch.float32:
        LOGGER.warning(
            "Switching dtype to float32 because CUDA is unavailable."
        )
        dtype = torch.float32

    return device, dtype


def print_transformer_structure(pipe: CogVideoXPipeline):
    """Print the Transformer block structure."""
    transformer = pipe.transformer

    LOGGER.info("Transformer type: %s", type(transformer).__name__)

    if hasattr(transformer, "transformer_blocks"):
        blocks = transformer.transformer_blocks
        LOGGER.info("Number of Transformer blocks: %d", len(blocks))

        for index, block in enumerate(blocks):
            LOGGER.info(
                "Block %d: %s",
                index,
                type(block).__name__,
            )
    else:
        LOGGER.warning(
            "pipe.transformer.transformer_blocks was not found."
        )

        for name, module in transformer.named_modules():
            LOGGER.info("%s: %s", name, type(module).__name__)


def load_pipeline(
    model_path: str,
    dtype: torch.dtype,
    device: str,
    local_files_only: bool,
    cpu_offload: bool,
) -> CogVideoXPipeline:
    """
    Load CogVideoX from a Hugging Face model ID or local directory.

    If model_path is a model ID, Hugging Face downloads it into the local
    Hugging Face cache automatically. If model_path is a local directory,
    loading occurs entirely from that directory.
    """
    LOGGER.info("Loading model from: %s", model_path)
    LOGGER.info("Using dtype: %s", dtype)
    LOGGER.info("Using device: %s", device)

    pipe = CogVideoXPipeline.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    )

    # These options reduce VAE memory usage.
    if hasattr(pipe, "vae"):
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()

    if device == "cuda":
        if cpu_offload:
            # Sequential CPU offload reduces VRAM usage but is slower.
            pipe.enable_sequential_cpu_offload()
            LOGGER.info("Enabled sequential CPU offload.")
        else:
            pipe.to(device)
            LOGGER.info("Moved pipeline to CUDA.")
    else:
        pipe.to(device)
        LOGGER.info("Moved pipeline to CPU.")

    return pipe


def run_inference(
    pipe: CogVideoXPipeline,
    prompt: str,
    output_video: str,
    device: str,
    num_frames: int,
    height: int,
    width: int,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
    fps: int,
):
    """Run CogVideoX text-to-video inference and save the output video."""
    LOGGER.info("Prompt: %s", prompt)
    LOGGER.info(
        "Generation settings: frames=%d, height=%d, width=%d, steps=%d",
        num_frames,
        height,
        width,
        num_inference_steps,
    )

    # The generator should be created on the same device as the pipeline
    # whenever CUDA is being used.
    generator_device = "cuda" if device == "cuda" else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(seed)

    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            use_dynamic_cfg=False,
            generator=generator,
        )

    frames = result.frames[0]

    output_path = Path(output_video)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    export_to_video(
        frames,
        str(output_path),
        fps=fps,
    )

    LOGGER.info("Saved generated video to: %s", output_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run CogVideoX-2B text-to-video inference."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the inference YAML config.",
    )

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    config = load_inference_config(args.config)
    LOGGER.info("Loaded inference config from: %s", args.config)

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

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
