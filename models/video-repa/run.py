#!/usr/bin/env python3

"""
Single-file VideoREPA 2B inference script.

All settings are read from a YAML config (inference_args.yaml next to this
script by default):

    python run.py
    python run.py --config path/to/other_args.yaml

VideoREPA-2B is CogVideoX-2B with a fine-tuned transformer. The released
checkpoint (https://huggingface.co/aHapBean/VideoREPA) only contains that
transformer, so the remaining components (VAE, T5 text encoder, tokenizer,
scheduler) are loaded from the base CogVideoX-2B model.

The VideoREPA alignment projector heads are used during training but are
not required for ordinary video generation. This script loads the fine-tuned
transformer weights into the standard CogVideoX transformer and performs the
same sampling as VideoREPA's inference/generate.py.
"""

import argparse
import logging
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from diffusers import (
    CogVideoXDPMScheduler,
    CogVideoXPipeline,
    CogVideoXTransformer3DModel,
)
from diffusers.utils import export_to_video


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

LOGGER = logging.getLogger("videorepa")

DEFAULT_CONFIG_PATH = Path(__file__).with_name("inference_args.yaml")

# Class name stored in the config.json of VideoREPA transformer checkpoints.
VIDEOREPA_TRANSFORMER_CLASS = "CogVideoXTransformer3DModelAlign"


@dataclass
class InferenceConfig:
    """Inference settings read from the YAML config."""

    prompt: str
    output_video: str = "./output_videorepa.mp4"
    base_model_path: str = "zai-org/CogVideoX-2b"
    transformer_path: str = "aHapBean/VideoREPA"
    transformer_subfolder: str = "VideoREPA_2B/transformer"
    dtype: str = "bfloat16"
    num_frames: int = 49
    height: int = 480
    width: int = 720
    num_inference_steps: int = 50
    guidance_scale: float = 6.0
    seed: int = 42
    fps: int = 8
    local_files_only: bool = False
    cpu_offload: bool = True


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
    """Convert a dtype string to a PyTorch dtype."""
    dtype_name = dtype_name.lower()

    if dtype_name in {"fp16", "float16", "half"}:
        return torch.float16

    if dtype_name in {"bf16", "bfloat16"}:
        return torch.bfloat16

    if dtype_name in {"fp32", "float32"}:
        return torch.float32

    raise ValueError(
        f"Unsupported dtype '{dtype_name}'. "
        "Use float16, bfloat16, or float32."
    )


def resolve_device_and_dtype(
    dtype_name: str,
) -> tuple[str, torch.dtype]:
    """Select a device and a compatible dtype."""
    if torch.cuda.is_available():
        return "cuda", parse_dtype(dtype_name)

    LOGGER.warning(
        "CUDA is unavailable. Video generation on CPU will be extremely "
        "slow and memory intensive."
    )

    return "cpu", torch.float32


def load_videorepa_pipeline(
    base_model_path: str,
    transformer_path: str,
    transformer_subfolder: str,
    device: str,
    dtype: torch.dtype,
    local_files_only: bool = False,
    cpu_offload: bool = True,
) -> CogVideoXPipeline:
    """
    Load a VideoREPA/CogVideoX pipeline.

    The fine-tuned VideoREPA transformer is loaded on its own and passed to
    the base CogVideoX-2B pipeline, so the base model directory never needs
    to be modified.

    The VideoREPA checkpoint contains additional alignment parameters
    (projectors.*, downsampler_cogvideo_output.*). They are only used for the
    training loss, so loading into CogVideoXTransformer3DModel drops them
    with a "Some weights ... were not used" warning; this is expected.
    """
    subfolder = transformer_subfolder or None

    LOGGER.info("Loading base CogVideoX-2B components from: %s", base_model_path)
    LOGGER.info(
        "Loading VideoREPA transformer from: %s (subfolder: %s)",
        transformer_path,
        subfolder,
    )
    LOGGER.info("Device: %s", device)
    LOGGER.info("Dtype: %s", dtype)

    # Guard against silently running the baseline: a plain CogVideoX-2B
    # transformer would load without errors.
    transformer_config = CogVideoXTransformer3DModel.load_config(
        transformer_path,
        subfolder=subfolder,
        local_files_only=local_files_only,
    )

    if transformer_config.get("_class_name") != VIDEOREPA_TRANSFORMER_CLASS:
        LOGGER.warning(
            "Transformer config class is '%s', not '%s'. This does not look "
            "like a VideoREPA checkpoint; check transformer_path.",
            transformer_config.get("_class_name"),
            VIDEOREPA_TRANSFORMER_CLASS,
        )

    LOGGER.info("Loading fine-tuned VideoREPA transformer...")

    transformer = CogVideoXTransformer3DModel.from_pretrained(
        transformer_path,
        subfolder=subfolder,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    )

    # Passing transformer=transformer skips loading the base transformer.
    LOGGER.info("Loading remaining CogVideoX pipeline components...")

    pipe = CogVideoXPipeline.from_pretrained(
        base_model_path,
        transformer=transformer,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    )

    # These options reduce VAE memory usage.
    if hasattr(pipe, "vae"):
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()

    # VideoREPA's released inference uses the trailing-spacing DPM scheduler.
    pipe.scheduler = CogVideoXDPMScheduler.from_config(
        pipe.scheduler.config,
        timestep_spacing="trailing",
    )

    if device == "cuda":
        if cpu_offload:
            # Reduces VRAM usage at the cost of slower inference.
            pipe.enable_sequential_cpu_offload()
            LOGGER.info("Enabled sequential CPU offload.")
        else:
            pipe.to(device)
            LOGGER.info("Moved pipeline to CUDA.")
    else:
        pipe.to(device)
        LOGGER.info("Moved pipeline to CPU.")

    return pipe


@torch.inference_mode()
def generate_video(
    pipe: CogVideoXPipeline,
    prompt: str,
    output_video: str,
    num_frames: int,
    height: int,
    width: int,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
    fps: int,
) -> None:
    """Generate and save one text-to-video sample."""
    LOGGER.info("Prompt: %s", prompt)
    LOGGER.info(
        "Generation settings: frames=%d, resolution=%dx%d, steps=%d, "
        "guidance=%.2f, seed=%d",
        num_frames,
        width,
        height,
        num_inference_steps,
        guidance_scale,
        seed,
    )

    # VideoREPA's generate.py seeds a CPU generator. Using the same device
    # reproduces its initial noise for a given seed; a CUDA generator would
    # draw different noise.
    generator = torch.Generator().manual_seed(seed)

    result = pipe(
        prompt=prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        use_dynamic_cfg=True,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run VideoREPA 2B text-to-video inference."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the inference YAML config.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config = load_inference_config(args.config)
    LOGGER.info("Loaded inference config from: %s", args.config)

    device, dtype = resolve_device_and_dtype(config.dtype)

    pipe = load_videorepa_pipeline(
        base_model_path=config.base_model_path,
        transformer_path=config.transformer_path,
        transformer_subfolder=config.transformer_subfolder,
        device=device,
        dtype=dtype,
        local_files_only=config.local_files_only,
        cpu_offload=config.cpu_offload,
    )

    generate_video(
        pipe=pipe,
        prompt=config.prompt,
        output_video=config.output_video,
        num_frames=config.num_frames,
        height=config.height,
        width=config.width,
        num_inference_steps=config.num_inference_steps,
        guidance_scale=config.guidance_scale,
        seed=config.seed,
        fps=config.fps,
    )


if __name__ == "__main__":
    main()
