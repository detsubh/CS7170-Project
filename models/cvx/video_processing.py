#!/usr/bin/env python3

"""
Video loading and preprocessing for the CogVideoX VAE.

Raw videos are handled as (batch x frames x 3 x H x W) tensors. The VAE
expects (batch x 3 x frames x H x W) in [-1, 1], with a frame count of the
form 4k + 1 and a resolution divisible by 16.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.utils import load_video

from utils import LOGGER


# The CogVideoX VAE compresses time by 4 and space by 8, and the Transformer
# then groups latents into 2 x 2 patches.
VAE_TEMPORAL_COMPRESSION = 4
SPATIAL_MULTIPLE = 16


def load_video_tensor(
    video_path: str,
    num_frames: Optional[int] = None,
    end_frame: Optional[int] = None,
) -> torch.Tensor:
    """
    Read a video file into a uint8 tensor of shape (1, frames, 3, H, W).

    If end_frame is set, the video is first trimmed to its frames
    [0, end_frame), i.e. end_frame itself is excluded. If num_frames is set,
    num_frames frames are then sampled uniformly across the (trimmed) video,
    always including its first and last frames.
    """
    frames = load_video(video_path)
    total_frames = len(frames)

    if end_frame is not None:
        end_frame = int(end_frame)

        if end_frame > total_frames:
            LOGGER.warning(
                "%s has %d frames, fewer than end_frame=%d; using all of them.",
                video_path,
                total_frames,
                end_frame,
            )

        frames = frames[:end_frame]

    if num_frames is not None:
        if len(frames) < num_frames:
            raise ValueError(
                f"{video_path} has {len(frames)} frames"
                + (f" before frame {end_frame}" if end_frame is not None else "")
                + f", but {num_frames} were requested."
            )

        indices = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
        frames = [frames[i] for i in indices]

    array = np.stack([np.asarray(frame.convert("RGB")) for frame in frames])

    # (frames, H, W, 3) -> (1, frames, 3, H, W)
    video = torch.from_numpy(array).permute(0, 3, 1, 2).unsqueeze(0)

    # Debug: this runs once per video.
    LOGGER.debug(
        "Loaded %d of %d frames from %s with shape %s",
        len(frames),
        total_frames,
        video_path,
        tuple(video.shape),
    )

    return video


def preprocess_video(
    video: torch.Tensor,
    height: int = 480,
    width: int = 720,
) -> torch.Tensor:
    """
    Convert a raw RGB video into the CogVideoX VAE input format.

    Args:
        video: (batch, frames, 3, H, W) tensor. uint8 values are treated as
            [0, 255]; floating-point values are treated as [0, 1].
        height, width: Target resolution. Frames are resized if needed.

    Returns:
        float32 tensor of shape (batch, 3, frames, height, width) in [-1, 1].
    """
    if video.ndim != 5 or video.shape[2] != 3:
        raise ValueError(
            "Expected a video tensor of shape (batch, frames, 3, H, W), "
            f"got {tuple(video.shape)}."
        )

    batch_size, num_frames = video.shape[:2]

    if (num_frames - 1) % VAE_TEMPORAL_COMPRESSION != 0:
        raise ValueError(
            f"The CogVideoX VAE needs 4k + 1 frames (e.g. 49), "
            f"got {num_frames}."
        )

    if height % SPATIAL_MULTIPLE != 0 or width % SPATIAL_MULTIPLE != 0:
        raise ValueError(
            f"height and width must be divisible by {SPATIAL_MULTIPLE}, "
            f"got {height} x {width}."
        )

    if video.dtype == torch.uint8:
        video = video.float() / 255.0
    else:
        video = video.float()

        if video.min() < 0.0 or video.max() > 1.0:
            LOGGER.warning(
                "Floating-point video values fall outside [0, 1] "
                "(min=%.3f, max=%.3f).",
                video.min().item(),
                video.max().item(),
            )

    if video.shape[-2:] != (height, width):
        LOGGER.debug(
            "Resizing frames from %s to %s",
            tuple(video.shape[-2:]),
            (height, width),
        )

        video = F.interpolate(
            video.flatten(0, 1),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).unflatten(0, (batch_size, num_frames))

    video = video * 2.0 - 1.0

    # (batch, frames, 3, H, W) -> (batch, 3, frames, H, W)
    return video.permute(0, 2, 1, 3, 4).contiguous()
