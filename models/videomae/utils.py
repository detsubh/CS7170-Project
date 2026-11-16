#!/usr/bin/env python3

"""
Shared helpers for the VideoMAE (v1) scripts: logging, YAML config loading,
device and dtype selection, and model loading.

Mirrors models/cvx/utils.py. LOGGER and get_device keep the same names so
probe.py can reuse models/cvx/gaussian_probe.py, whose `from utils import
LOGGER, get_device` resolves to this module when run from this directory.
"""

import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import yaml


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

LOGGER = logging.getLogger("videomae")

DEFAULT_CONFIG_PATH = Path(__file__).with_name("model_args.yaml")

# resize: squash the full frame to resolution x resolution (like the cvx
# scripts, which resize to 720 x 480 without cropping).
# center_crop: resize the short side, then center crop, as VideoMAE's
# released processor does; this can cut off the frame edges.
RESIZE_MODES = ("resize", "center_crop")


@dataclass
class ModelConfig:
    """Model and preprocessing settings, from the model section of the YAML."""

    # Hugging Face model ID or local directory, e.g. MCG-NJU/videomae-base.
    model_path: str = "MCG-NJU/videomae-base"
    dtype: str = "float32"
    # Frames sampled uniformly per video. Must equal the checkpoint's
    # num_frames (16): the position embeddings are a fixed table.
    num_frames: int = 16
    # Square input side in pixels. Must equal the checkpoint's image_size.
    resolution: int = 224
    resize_mode: str = "resize"
    local_files_only: bool = False
    print_model_structure: bool = False
    # Input video for get_activations.py (from input.video_path).
    video_path: str = ""


@dataclass
class ActivationConfig:
    """Settings for get_activations.py, from the activations section."""

    features_dir: str = "./features"
    layers: List[int] = field(default_factory=lambda: [2, 4, 7, 9, 11])


def load_yaml(config_path: str) -> Dict[str, Any]:
    """Read a YAML file whose top level is a mapping."""
    with open(config_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping.")

    return data


def _build(cls, settings: Dict[str, Any], section: str, config_path: str):
    allowed = {config_field.name for config_field in fields(cls)}
    unknown = sorted(set(settings) - allowed)

    if unknown:
        raise ValueError(
            f"Unknown keys in the '{section}' section of {config_path}: "
            f"{', '.join(unknown)}"
        )

    return cls(**settings)


def load_model_config(config_path: str) -> ModelConfig:
    """
    Build a ModelConfig from the model section of the YAML, plus
    input.video_path. Missing keys keep their defaults.
    """
    data = load_yaml(config_path)
    settings = dict(data.get("model") or {})
    video_path = (data.get("input") or {}).get("video_path")

    if "video_path" in settings:
        raise ValueError(f"Set the video path as input.video_path in {config_path}.")

    if video_path:
        settings["video_path"] = video_path

    config = _build(ModelConfig, settings, "model", config_path)

    if config.resize_mode not in RESIZE_MODES:
        raise ValueError(
            f"model.resize_mode must be one of {RESIZE_MODES}, "
            f"got {config.resize_mode!r}."
        )

    return config


def load_activation_config(config_path: str) -> ActivationConfig:
    """Build an ActivationConfig from the activations section of the YAML."""
    settings = load_yaml(config_path).get("activations") or {}
    config = _build(ActivationConfig, settings, "activations", config_path)

    if not isinstance(config.layers, list) or not config.layers:
        raise ValueError(
            f"activations.layers in {config_path} must be a non-empty list "
            "of encoder block indices."
        )

    return config


def parse_dtype(dtype_name: str) -> torch.dtype:
    """Convert a dtype string into a PyTorch dtype."""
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

    LOGGER.warning("CUDA is not available. Running on CPU.")
    return "cpu"


def resolve_device_and_dtype(dtype_name: str) -> Tuple[str, torch.dtype]:
    """Select the device and a dtype that is supported on it."""
    device = get_device()
    dtype = parse_dtype(dtype_name)

    if device == "cpu" and dtype != torch.float32:
        LOGGER.warning("Switching dtype to float32 because CUDA is unavailable.")
        dtype = torch.float32

    return device, dtype


def get_encoder_blocks(model: torch.nn.Module) -> torch.nn.ModuleList:
    """The encoder's Transformer blocks (model.encoder.layer in VideoMAEModel)."""
    try:
        return model.encoder.layer
    except AttributeError as error:
        raise AttributeError(
            "The loaded model does not expose 'encoder.layer'. Inspect "
            "model.named_modules() and update get_encoder_blocks."
        ) from error


def check_model_input(model, num_frames: int, resolution: int):
    """
    Raise unless num_frames and resolution match the checkpoint. VideoMAE's
    sinusoidal position table is built for exactly
    (num_frames / tubelet) x (image_size / patch)^2 tokens and is not
    interpolated, so any other input shape fails or is mis-embedded.
    """
    model_config = model.config

    if (num_frames, resolution) != (model_config.num_frames, model_config.image_size):
        raise ValueError(
            f"The checkpoint expects {model_config.num_frames} frames at "
            f"{model_config.image_size} px, but the config asks for "
            f"{num_frames} frames at {resolution} px. Set model.num_frames "
            "and model.resolution to match."
        )


def print_model_structure(model: torch.nn.Module):
    """Log the encoder block structure."""
    blocks = get_encoder_blocks(model)

    LOGGER.info("Model type: %s", type(model).__name__)
    LOGGER.info("Number of encoder blocks: %d", len(blocks))

    for index, block in enumerate(blocks):
        LOGGER.info("Block %d: %s", index, type(block).__name__)


def load_model(config: ModelConfig):
    """
    Load the VideoMAE encoder (VideoMAEModel) from a Hugging Face model ID or
    local directory, in eval mode on the selected device. For the
    self-supervised checkpoints (VideoMAEForPreTraining) only the encoder is
    loaded; the decoder weights are skipped. Returns (model, device, dtype).
    """
    from transformers import VideoMAEModel

    device, dtype = resolve_device_and_dtype(config.dtype)

    LOGGER.info("Loading model from: %s", config.model_path)
    LOGGER.info("Using dtype: %s", dtype)
    LOGGER.info("Using device: %s", device)

    model = VideoMAEModel.from_pretrained(
        config.model_path,
        torch_dtype=dtype,
        local_files_only=config.local_files_only,
    )
    model.to(device).eval()

    check_model_input(model, config.num_frames, config.resolution)

    model_config = model.config
    LOGGER.info(
        "Encoder: %d blocks, hidden size %d, patch %s, tubelet %s, "
        "%d frames at %d px",
        len(get_encoder_blocks(model)),
        model_config.hidden_size,
        model_config.patch_size,
        model_config.tubelet_size,
        model_config.num_frames,
        model_config.image_size,
    )

    if config.print_model_structure:
        print_model_structure(model)

    return model, device, dtype
