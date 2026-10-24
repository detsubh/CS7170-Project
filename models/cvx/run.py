#!/usr/bin/env python3

"""
CogVideoX-2B local inference.

Example:

    python run.py \
        --model_path THUDM/CogVideoX-2b \
        --prompt "A cinematic shot of a red fox running through a snowy forest" \
        --output_video output.mp4 \
        --num_inference_steps 10

For a previously downloaded local model:

    python run.py \
        --model_path ./models/CogVideoX-2b \
        --prompt "A robot walking through Tokyo at night" \
        --local_files_only \
        --no_cpu_offload

To also extract intermediate Transformer activations, use get_activations.py.

Recommended CogVideoX-2B settings:

    dtype: float16
    resolution: 720 x 480
    number of frames: 49
    number of inference steps: 50 for normal generation
"""

import argparse
import logging
from pathlib import Path
from typing import Tuple

import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

LOGGER = logging.getLogger("cogvideox")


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
        "--model_path",
        type=str,
        default="THUDM/CogVideoX-2b",
        help=(
            "Hugging Face model ID or local model directory. "
            "Example: THUDM/CogVideoX-2b or ./models/CogVideoX-2b"
        ),
    )

    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text prompt used to generate the video.",
    )

    parser.add_argument(
        "--output_video",
        type=str,
        default="./output.mp4",
        help="Path for the generated MP4 video.",
    )

    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32", "fp16", "bf16", "fp32"],
        help="Inference dtype.",
    )

    parser.add_argument(
        "--num_frames",
        type=int,
        default=49,
        help="Number of generated frames. 49 is recommended for CogVideoX-2B.",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Output height. 480 is recommended for CogVideoX-2B.",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=720,
        help="Output width. 720 is recommended for CogVideoX-2B.",
    )

    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
        help="Number of diffusion denoising steps.",
    )

    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=6.0,
        help="Classifier-free guidance scale.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=8,
        help="Output video frame rate.",
    )

    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Do not access the network; require a local/cached model.",
    )

    parser.add_argument(
        "--no_cpu_offload",
        action="store_true",
        help=(
            "Keep the pipeline on the GPU instead of using sequential "
            "CPU offloading. Requires more VRAM but is faster."
        ),
    )

    parser.add_argument(
        "--print_model_structure",
        action="store_true",
        help="Print the Transformer block structure before inference.",
    )

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    device, dtype = resolve_device_and_dtype(args.dtype)

    pipe = load_pipeline(
        model_path=args.model_path,
        dtype=dtype,
        device=device,
        local_files_only=args.local_files_only,
        cpu_offload=not args.no_cpu_offload,
    )

    if args.print_model_structure:
        print_transformer_structure(pipe)

    run_inference(
        pipe=pipe,
        prompt=args.prompt,
        output_video=args.output_video,
        device=device,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        fps=args.fps,
    )

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
