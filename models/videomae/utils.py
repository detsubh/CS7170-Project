#!/usr/bin/env python3

"""
Shared helpers for the VideoMAEv2 scripts: logging, YAML config loading,
device and dtype selection, and model loading.

The encoder is built from the vendored videomaev2_vit.py and loaded from a
released VideoMAEv2 .pth checkpoint (e.g. vit_b_k710_dl_from_giant.pth).
"""

import logging
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import torch
import yaml

from config import ARGS_PATH, section


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

LOGGER = logging.getLogger("videomaev2")

# Settings: the videomae section of the root args.yaml (config.py).
DEFAULT_CONFIG_PATH = ARGS_PATH
FAMILY = "videomae"

# Names the cache folder (<output_root>/<MODEL_NAME>/<split>) and the probe
# results files.
MODEL_NAME = "VideoMAEv2"

# resize: squash the full frame to height x width.
# center_crop: scale to cover height x width, then center crop.
RESIZE_MODES = ("resize", "center_crop")

# Checkpoint entries that belong to the classification head, which the
# encoder does not use.
HEAD_KEYS = re.compile(r"^(fc_norm|head)\.")


@dataclass
class ModelConfig:
    """Model and preprocessing settings, from the model section of the YAML."""

    # Released checkpoint, e.g. vit_b_k710_dl_from_giant.pth.
    checkpoint_path: str = ""
    # vit_base or vit_small.
    arch: str = "vit_base"
    dtype: str = "float32"
    # Frames sampled uniformly per video.
    num_frames: int = 49
    # Drop the first sampled frame (49 -> 48).
    drop_first_frame: bool = True
    # Encoder input size in pixels (divisible by 16).
    height: int = 160
    width: int = 240
    resize_mode: str = "resize"
    print_model_structure: bool = False
    # Input video for get_activations.py (from get_activations.video_path).
    video_path: str = ""


@dataclass
class ActivationConfig:
    """Settings for get_activations.py, from the get_activations section."""

    features_dir: str = "./features"
    # Block indices or "all" (see resolve_layers).
    layers: Union[str, List[int]] = "all"
    # Also read by load_model_config.
    video_path: str = ""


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
    get_activations.video_path. Missing keys keep their defaults.
    """
    settings = section("model", FAMILY, config_path)
    video_path = section("get_activations", FAMILY, config_path).get("video_path")

    if "video_path" in settings:
        raise ValueError(
            f"Set the video path as get_activations.video_path in {config_path}."
        )

    if video_path:
        settings["video_path"] = video_path

    config = _build(ModelConfig, settings, "model", config_path)

    if config.resize_mode not in RESIZE_MODES:
        raise ValueError(
            f"model.resize_mode must be one of {RESIZE_MODES}, "
            f"got {config.resize_mode!r}."
        )

    if not config.checkpoint_path:
        raise ValueError(f"Set model.checkpoint_path in {config_path}.")

    return config


def load_activation_config(config_path: str) -> ActivationConfig:
    """Build an ActivationConfig from the get_activations section of the YAML."""
    settings = section("get_activations", FAMILY, config_path)
    return _build(ActivationConfig, settings, "get_activations", config_path)


def resolve_layers(layers: Union[str, int, Sequence[int]], num_blocks: int) -> List[int]:
    """Block indices from "all", one int, or a list of ints."""
    if isinstance(layers, str):
        if layers.strip().lower() != "all":
            raise ValueError(f"layers must be 'all' or block indices, got {layers!r}.")

        return list(range(num_blocks))

    if isinstance(layers, int):
        layers = [layers]

    layers = sorted({int(layer) for layer in layers})

    if not layers:
        raise ValueError("layers must name at least one encoder block.")

    invalid = [layer for layer in layers if not 0 <= layer < num_blocks]

    if invalid:
        raise ValueError(
            f"Layers {invalid} are invalid; the encoder has {num_blocks} blocks."
        )

    return layers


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
    """The encoder's Transformer blocks (model.blocks in videomaev2_vit)."""
    try:
        return model.blocks
    except AttributeError as error:
        raise AttributeError(
            "The loaded model does not expose 'blocks'. Inspect "
            "model.named_modules() and update get_encoder_blocks."
        ) from error


def encoder_frames(config: ModelConfig) -> int:
    """Frames the encoder sees: num_frames, minus one if drop_first_frame."""
    return config.num_frames - int(config.drop_first_frame)


def load_encoder_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    """
    Encoder weights from a VideoMAEv2 .pth. The weights sit under 'module'
    (distilled / fine-tuned models, keys may start with 'module.') or
    'model' (ViT-g, keys may start with 'encoder.').
    """
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001 - e.g. an argparse Namespace inside
        LOGGER.warning(
            "weights_only load failed (%s); retrying with weights_only=False. "
            "Only do this for the official checkpoint.",
            type(error).__name__,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    for entry, prefix in (("module", "module."), ("model", "encoder.")):
        if entry in checkpoint:
            return {
                (key[len(prefix):] if key.startswith(prefix) else key): value
                for key, value in checkpoint[entry].items()
            }

    raise KeyError(
        f"{checkpoint_path} has neither a 'module' nor a 'model' entry; "
        f"available keys: {sorted(checkpoint)}"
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
    Build the VideoMAEv2 encoder and load the checkpoint, in eval mode on
    the selected device. The classification head (fc_norm, head) in the
    checkpoint is skipped. Returns (model, device, dtype).
    """
    from models.videomae.videomaev2_vit import build_encoder

    device, dtype = resolve_device_and_dtype(config.dtype)

    LOGGER.info("Loading %s from: %s", config.arch, config.checkpoint_path)
    LOGGER.info("Using dtype: %s", dtype)
    LOGGER.info("Using device: %s", device)

    model = build_encoder(config.arch)
    state_dict = load_encoder_state_dict(config.checkpoint_path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    unexpected = [key for key in unexpected if not HEAD_KEYS.match(key)]

    # Any encoder weight that does not load is an error.
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint does not match {config.arch}: missing {missing}, "
            f"unexpected {unexpected}."
        )

    model.to(device=device, dtype=dtype).eval()

    LOGGER.info(
        "Encoder: %d blocks, hidden size %d, patch %d, tubelet %d | input "
        "%d frames at %d x %d",
        len(get_encoder_blocks(model)),
        model.embed_dim,
        model.patch_size,
        model.tubelet_size,
        encoder_frames(config),
        config.height,
        config.width,
    )

    if config.print_model_structure:
        print_model_structure(model)

    return model, device, dtype
