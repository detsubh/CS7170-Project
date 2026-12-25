#!/usr/bin/env python3

"""
Video loading and preprocessing for the VideoMAEv2 encoder.

Frames are sampled uniformly, optionally minus the first, resized bicubically,
and ImageNet-normalized. Videos are (batch, frames, 3, H, W) tensors; the
encoder expects (batch, 3, frames, H, W), which collect_activations permutes.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from models.videomae.utils import LOGGER


# The encoder groups 2 frames x 16 x 16 pixels into one token.
TUBELET_SIZE = 2
PATCH_SIZE = 16

# ImageNet normalization.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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
    from diffusers.utils import load_video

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
        drop_first_frame: Remove the first frame.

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


def load_and_preprocess(
    video_path: str, config, end_frame: Optional[int] = None
) -> torch.Tensor:
    """
    Decode, sample, and preprocess one video with a ModelConfig's settings;
    with end_frame, only the frames before it are sampled from.
    """
    return preprocess_video(
        load_video_tensor(
            video_path, num_frames=config.num_frames, end_frame=end_frame
        ),
        height=config.height,
        width=config.width,
        resize_mode=config.resize_mode,
        drop_first_frame=config.drop_first_frame,
    )
