#!/usr/bin/env python3

"""
Video loading and preprocessing for the V-JEPA (v1) encoder.

Raw videos are handled as (batch, frames, 3, H, W) tensors, as in
models/DiTs/video_processing.py, and decoded the same way (diffusers'
load_video with uniform frame sampling), so all models see frames from the
same positions of every IntPhys2 video. preprocess_video returns
(batch, frames, 3, resolution, resolution), ImageNet-normalized; the jepa
encoder takes (batch, 3, frames, H, W), so get_activations.collect_activations
permutes before the forward pass.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from utils import LOGGER, PATCH_SIZE, TUBELET_SIZE


# Normalization of the jepa eval transform.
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


def _resize(video: torch.Tensor, size) -> torch.Tensor:
    """Bilinear resize of (batch, frames, 3, H, W) to size = (h, w)."""
    batch_size, num_frames = video.shape[:2]

    return F.interpolate(
        video.flatten(0, 1),
        size=size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).unflatten(0, (batch_size, num_frames))


def preprocess_video(
    video: torch.Tensor,
    resolution: int = 224,
    resize_mode: str = "resize",
) -> torch.Tensor:
    """
    Convert a raw RGB video into V-JEPA encoder input.

    Args:
        video: (batch, frames, 3, H, W) tensor. uint8 values are treated as
            [0, 255]; floating-point values are treated as [0, 1].
        resolution: Output side in pixels (square).
        resize_mode: "resize" squashes the full frame to resolution x
            resolution; "center_crop" follows the jepa eval transform:
            resize the short side to int(resolution * 256 / 224), then
            center crop resolution x resolution.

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

    if video.dtype == torch.uint8:
        video = video.float() / 255.0
    else:
        video = video.float()

    height, width = video.shape[-2:]

    if resize_mode == "resize":
        if (height, width) != (resolution, resolution):
            video = _resize(video, (resolution, resolution))

    elif resize_mode == "center_crop":
        short_side = int(resolution * 256 / 224)
        scale = short_side / min(height, width)
        new_height = max(short_side, round(height * scale))
        new_width = max(short_side, round(width * scale))

        if (new_height, new_width) != (height, width):
            video = _resize(video, (new_height, new_width))

        top = (new_height - resolution) // 2
        left = (new_width - resolution) // 2
        video = video[..., top : top + resolution, left : left + resolution]

    else:
        raise ValueError(f"Unknown resize_mode {resize_mode!r}.")

    mean = torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1)

    return ((video - mean) / std).contiguous()
