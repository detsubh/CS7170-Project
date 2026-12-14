#!/usr/bin/env python3

"""
Video loading and preprocessing for the V-JEPA 2 encoder.

Raw videos are handled as (batch, frames, 3, H, W) tensors, as in
models/DiTs/video_processing.py, and decoded the same way (diffusers'
load_video with uniform frame sampling), so both models see the same
frames of every IntPhys2 video. The encoder takes pixel_values_videos of
shape (batch, frames, 3, resolution, resolution), ImageNet-normalized.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from utils import LOGGER


# The encoder groups 2 frames x 16 x 16 pixels into one token.
TUBELET_SIZE = 2
PATCH_SIZE = 16

# Normalization of the released V-JEPA 2 video processor.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_video_tensor(
    video_path: str,
    num_frames: Optional[int] = None,
) -> torch.Tensor:
    """
    Read a video file into a uint8 tensor of shape (1, frames, 3, H, W).

    If num_frames is set, num_frames frames are sampled uniformly across the
    whole video, always including the first and last frames. Same sampling
    as models/DiTs/video_processing.py.
    """
    from diffusers.utils import load_video

    frames = load_video(video_path)
    total_frames = len(frames)

    if num_frames is not None:
        if total_frames < num_frames:
            raise ValueError(
                f"{video_path} has {total_frames} frames, "
                f"but {num_frames} were requested."
            )

        indices = np.linspace(0, total_frames - 1, num_frames).round().astype(int)
        frames = [frames[i] for i in indices]

    array = np.stack([np.asarray(frame.convert("RGB")) for frame in frames])

    # (frames, H, W, 3) -> (1, frames, 3, H, W)
    video = torch.from_numpy(array).permute(0, 3, 1, 2).unsqueeze(0)

    LOGGER.debug(
        "Loaded %d of %d frames from %s with shape %s",
        len(frames),
        total_frames,
        video_path,
        tuple(video.shape),
    )

    return video


def load_processor(model_path: str, local_files_only: bool = False):
    """The checkpoint's released video processor (resize_mode='processor')."""
    from transformers import AutoVideoProcessor

    return AutoVideoProcessor.from_pretrained(
        model_path, local_files_only=local_files_only
    )


def check_input_shape(num_frames: int, resolution: int):
    """Raise unless the frames and resolution tile into whole tokens."""
    if num_frames % TUBELET_SIZE != 0:
        raise ValueError(
            f"num_frames must be divisible by the tubelet size {TUBELET_SIZE}, "
            f"got {num_frames}."
        )

    if resolution % PATCH_SIZE != 0:
        raise ValueError(
            f"resolution must be divisible by the patch size {PATCH_SIZE}, "
            f"got {resolution}."
        )


def preprocess_video(
    video: torch.Tensor,
    resolution: int = 256,
    resize_mode: str = "resize",
    processor=None,
) -> torch.Tensor:
    """
    Convert a raw RGB video into V-JEPA 2 encoder input.

    Args:
        video: (batch, frames, 3, H, W) tensor. uint8 values are treated as
            [0, 255]; floating-point values are treated as [0, 1].
        resolution: Output side in pixels (square).
        resize_mode: "resize" squashes the full frame to resolution x
            resolution; "processor" runs the released video processor
            (short-side resize + center crop), which needs processor.

    Returns:
        float32 tensor of shape (batch, frames, 3, resolution, resolution),
        ImageNet-normalized.
    """
    if video.ndim != 5 or video.shape[2] != 3:
        raise ValueError(
            "Expected a video tensor of shape (batch, frames, 3, H, W), "
            f"got {tuple(video.shape)}."
        )

    check_input_shape(video.shape[1], resolution)

    if resize_mode == "processor":
        if processor is None:
            raise ValueError("resize_mode='processor' needs a processor.")

        if video.is_floating_point():
            video = (video.clamp(0.0, 1.0) * 255).round().to(torch.uint8)

        pixel_values = processor(list(video), return_tensors="pt")[
            "pixel_values_videos"
        ].float()

        if pixel_values.shape[-2:] != (resolution, resolution):
            raise ValueError(
                f"The processor outputs {tuple(pixel_values.shape[-2:])} frames "
                f"but resolution is {resolution}; set model.resolution to match."
            )

        return pixel_values

    if resize_mode != "resize":
        raise ValueError(f"Unknown resize_mode {resize_mode!r}.")

    batch_size, num_frames = video.shape[:2]

    if video.dtype == torch.uint8:
        video = video.float() / 255.0
    else:
        video = video.float()

    if video.shape[-2:] != (resolution, resolution):
        video = F.interpolate(
            video.flatten(0, 1),
            size=(resolution, resolution),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).unflatten(0, (batch_size, num_frames))

    mean = torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1)

    return ((video - mean) / std).contiguous()
