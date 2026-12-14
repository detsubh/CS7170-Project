#!/usr/bin/env python3

"""
CogVideoX-2B local inference.

All settings are read from the inference section of a YAML config
(args.yaml next to this script by default):

    python inference.py
    python inference.py --config args.yaml

To also extract intermediate Transformer activations, use get_activations.py.

Recommended CogVideoX-2B settings:

    dtype: float16
    resolution: 720 x 480
    number of frames: 49
    number of inference steps: 50 for normal generation
"""

import argparse
from pathlib import Path

import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

from utils import (
    DEFAULT_CONFIG_PATH,
    LOGGER,
    load_config_pipeline,
    load_inference_config,
    make_generator,
    print_transformer_structure,
)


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

    generator = make_generator(device, seed)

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
        help="Path to the YAML config whose inference section is used.",
    )

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    config = load_inference_config(args.config)
    LOGGER.info("Loaded inference config from: %s", args.config)

    pipe, device, _ = load_config_pipeline(config)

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
