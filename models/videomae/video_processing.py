#!/usr/bin/env python3

"""
Video loading and preprocessing for the VideoMAEv2 encoder.

Raw videos are handled as (batch, frames, 3, H, W) tensors, as in
models/DiTs/video_processing.py, and decoded the same way (diffusers'
load_video with uniform frame sampling). With the default num_frames 49 the
sampled frames are exactly the ones CogVideoX sees. Following VideoREPA's
teacher preprocessing, the first frame can be dropped (49 -> 48) and frames
are resized bicubically and ImageNet-normalized. preprocess_video returns
(batch, frames, 3, height, width); the encoder takes (batch, 3, frames,
height, width), so get_activations.collect_activations permutes.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from utils import LOGGER


# The encoder groups 2 frames x 16 x 16 pixels into one token.
TUBELET_SIZE = 2
PATCH_SIZE = 16

# Normalization VideoREPA applies before its VideoMAEv2 teacher (and the
# VideoMAEv2 training transforms).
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


def check_input_shape(frames: int, height: int, width: int):
    """Raise unless the encoder frames and size tile into whole tokens."""
    if frames % TUBELET_SIZE != 0:
        raise ValueError(
            f"The encoder input must have a multiple of the tubelet size "
            f"{TUBELET_SIZE} frames (after drop_first_frame), got {frames}."
        )

    if height % PATCH_SIZE != 0 or width % PATCH_SIZE != 0:
        raise ValueError(
            f"height and width must be divisible by the patch size "
            f"{PATCH_SIZE}, got {height} x {width}."
        )


def _resize(video: torch.Tensor, size) -> torch.Tensor:
    """Bicubic resize of (batch, frames, 3, H, W) to size = (h, w)."""
    batch_size, num_frames = video.shape[:2]

    return F.interpolate(
        video.flatten(0, 1),
        size=size,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).unflatten(0, (batch_size, num_frames))


def preprocess_video(
    video: torch.Tensor,
    height: int = 160,
    width: int = 240,
    resize_mode: str = "resize",
    drop_first_frame: bool = True,
) -> torch.Tensor:
    """
    Convert a raw RGB video into VideoMAEv2 encoder input.

    Args:
        video: (batch, frames, 3, H, W) tensor. uint8 values are treated as
            [0, 255]; floating-point values are treated as [0, 1].
        height, width: Output size in pixels.
        resize_mode: "resize" squashes the full frame to height x width;
            "center_crop" scales the frame to cover height x width and
            center crops.
        drop_first_frame: Remove the first frame, as VideoREPA does before
            its teacher (49 CogVideoX frames -> 48).

    Returns:
        float32 tensor of shape (batch, frames', 3, height, width),
        ImageNet-normalized, with frames' = frames - drop_first_frame.
    """
    if video.ndim != 5 or video.shape[2] != 3:
        raise ValueError(
            "Expected a video tensor of shape (batch, frames, 3, H, W), "
            f"got {tuple(video.shape)}."
        )

    if drop_first_frame:
        video = video[:, 1:]

    check_input_shape(video.shape[1], height, width)

    if video.dtype == torch.uint8:
        video = video.float() / 255.0
    else:
        video = video.float()

    in_height, in_width = video.shape[-2:]

    if resize_mode == "resize":
        if (in_height, in_width) != (height, width):
            video = _resize(video, (height, width))

    elif resize_mode == "center_crop":
        scale = max(height / in_height, width / in_width)
        new_size = (
            max(height, round(in_height * scale)),
            max(width, round(in_width * scale)),
        )

        if new_size != (in_height, in_width):
            video = _resize(video, new_size)

        top = (new_size[0] - height) // 2
        left = (new_size[1] - width) // 2
        video = video[..., top : top + height, left : left + width]

    else:
        raise ValueError(f"Unknown resize_mode {resize_mode!r}.")

    mean = torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1)

    return ((video - mean) / std).contiguous()


def load_and_preprocess(video_path: str, config) -> torch.Tensor:
    """Decode, sample, and preprocess one video with a ModelConfig's settings."""
    return preprocess_video(
        load_video_tensor(video_path, num_frames=config.num_frames),
        height=config.height,
        width=config.width,
        resize_mode=config.resize_mode,
        drop_first_frame=config.drop_first_frame,
    )
