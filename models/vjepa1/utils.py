#!/usr/bin/env python3

"""
Shared helpers for the V-JEPA (v1) scripts: logging, YAML config loading,
device and dtype selection, and model loading.

Mirrors models/vjepa2/utils.py. V-JEPA 1 is not in transformers, so the
encoder is built from the official facebookresearch/jepa code and the
weights are loaded from its released .pth.tar checkpoints, as in the jepa
repo's evals/video_classification_frozen/eval.py (init_model and
load_pretrained).

LOGGER and get_device keep the same names so probe.py can reuse
models/DiTs/gaussian_probe.py, whose `from utils import LOGGER, get_device`
resolves to this module when run from this directory.
"""

import logging
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import yaml


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

LOGGER = logging.getLogger("vjepa1")

DEFAULT_CONFIG_PATH = Path(__file__).with_name("model_args.yaml")

# resize: squash the full frame to resolution x resolution (like the cvx
# scripts, which resize to 720 x 480 without cropping).
# center_crop: the jepa eval transform (resize the short side to
# resolution * 256 / 224, then center crop), which can cut off the frame edges.
RESIZE_MODES = ("resize", "center_crop")

# Encoder constructors in src.models.vision_transformer of the jepa repo that
# have released V-JEPA checkpoints.
ARCHS = ("vit_large", "vit_huge")

# The released checkpoints use patch 16, tubelet 2, and the uniform_power
# 3D sin-cos positional embedding (configs/evals/vit*16_*.yaml).
PATCH_SIZE = 16
TUBELET_SIZE = 2
UNIFORM_POWER = True


@dataclass
class ModelConfig:
    """Model and preprocessing settings, from the model section of the YAML."""

    # Local clone of https://github.com/facebookresearch/jepa.
    jepa_repo: str = ""
    # Released checkpoint, e.g. vitl16.pth.tar or vith16-384.pth.tar.
    checkpoint_path: str = ""
    arch: str = "vit_large"
    checkpoint_key: str = "target_encoder"
    dtype: str = "bfloat16"
    # Frames sampled uniformly per video; must be divisible by the tubelet
    # size (2). The released checkpoints are trained with 16.
    num_frames: int = 16
    # Square input side in pixels; must be divisible by the patch size (16).
    # 224 for vitl16 / vith16, 384 for vith16-384.
    resolution: int = 224
    resize_mode: str = "resize"
    print_model_structure: bool = False
    # Input video for get_activations.py (from input.video_path).
    video_path: str = ""


@dataclass
class ActivationConfig:
    """Settings for get_activations.py, from the activations section."""

    features_dir: str = "./features"
    layers: List[int] = field(default_factory=lambda: [4, 8, 14, 20, 23])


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

    if config.arch not in ARCHS:
        raise ValueError(f"model.arch must be one of {ARCHS}, got {config.arch!r}.")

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
    """The encoder's Transformer blocks (model.blocks in the jepa ViT)."""
    try:
        return model.blocks
    except AttributeError as error:
        raise AttributeError(
            "The loaded model does not expose 'blocks'. Inspect "
            "model.named_modules() and update get_encoder_blocks."
        ) from error


def print_model_structure(model: torch.nn.Module):
    """Log the encoder block structure."""
    blocks = get_encoder_blocks(model)

    LOGGER.info("Model type: %s", type(model).__name__)
    LOGGER.info("Number of encoder blocks: %d", len(blocks))

    for index, block in enumerate(blocks):
        LOGGER.info("Block %d: %s", index, type(block).__name__)


def import_vision_transformer(jepa_repo: str):
    """
    Import src.models.vision_transformer from a jepa clone. The repo root is
    appended to sys.path so this directory's modules (utils, ...) keep
    priority; the jepa code only imports through its own `src.` package.
    """
    repo = Path(jepa_repo).expanduser().resolve()

    if not (repo / "src" / "models" / "vision_transformer.py").is_file():
        raise FileNotFoundError(
            f"model.jepa_repo={jepa_repo!r} is not a clone of "
            "https://github.com/facebookresearch/jepa "
            "(src/models/vision_transformer.py not found)."
        )

    if str(repo) not in sys.path:
        sys.path.append(str(repo))

    from src.models import vision_transformer

    return vision_transformer


def load_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    """
    torch.load a jepa checkpoint. weights_only is tried first; the full
    training checkpoints also hold optimizer state and may need the
    unrestricted loader, which is only used for this trusted file.
    """
    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001 - fall back on any unpickling error
        LOGGER.warning(
            "weights_only load failed (%s); retrying with weights_only=False. "
            "Only do this for the official checkpoints.",
            type(error).__name__,
        )
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


def load_encoder_state_dict(config: ModelConfig) -> Dict[str, torch.Tensor]:
    """
    The encoder weights from the checkpoint, with the DDP 'module.' and
    'backbone.' prefixes removed (same as the jepa load_pretrained).
    """
    checkpoint = load_checkpoint(config.checkpoint_path)

    if config.checkpoint_key not in checkpoint:
        raise KeyError(
            f"{config.checkpoint_path} has no '{config.checkpoint_key}' entry; "
            f"available keys: {sorted(checkpoint)}"
        )

    state_dict = {
        key.replace("module.", "").replace("backbone.", ""): value
        for key, value in checkpoint[config.checkpoint_key].items()
    }

    LOGGER.info(
        "Checkpoint epoch: %s | key: %s",
        checkpoint.get("epoch", "?"),
        config.checkpoint_key,
    )

    return state_dict


def load_model(config: ModelConfig):
    """
    Build the V-JEPA encoder from the jepa code and load the pretrained
    weights, in eval mode on the selected device. Only the encoder is
    loaded; the predictor is not needed. Returns (model, device, dtype).
    """
    device, dtype = resolve_device_and_dtype(config.dtype)

    LOGGER.info("Loading %s from: %s", config.arch, config.checkpoint_path)
    LOGGER.info("Using dtype: %s", dtype)
    LOGGER.info("Using device: %s", device)

    vision_transformer = import_vision_transformer(config.jepa_repo)

    # img_size and num_frames only set the shape of the stored positional
    # embedding; inputs of another shape are interpolated in forward. Use
    # the checkpoint's training shape (num_frames 16) so the stored
    # embedding loads; resolution must match the checkpoint (224 or 384).
    model = vision_transformer.__dict__[config.arch](
        img_size=config.resolution,
        patch_size=PATCH_SIZE,
        num_frames=16,
        tubelet_size=TUBELET_SIZE,
        uniform_power=UNIFORM_POWER,
        use_sdpa=True,
    )

    state_dict = load_encoder_state_dict(config)
    expected = model.state_dict()

    mismatched = [
        key
        for key, value in state_dict.items()
        if key in expected and value.shape != expected[key].shape
    ]

    if mismatched:
        raise RuntimeError(
            f"Shape mismatch for {mismatched[:5]} (e.g. pos_embed "
            f"{tuple(state_dict.get('pos_embed', torch.empty(0)).shape)} vs "
            f"{tuple(expected['pos_embed'].shape)}). Check model.arch and "
            "model.resolution against the checkpoint (224 for vitl16/vith16, "
            "384 for vith16-384)."
        )

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if missing:
        raise RuntimeError(f"Encoder weights missing from the checkpoint: {missing}")

    if unexpected:
        LOGGER.warning("Ignoring unexpected checkpoint keys: %s", unexpected)

    model.to(device=device, dtype=dtype).eval()

    LOGGER.info(
        "Encoder: %d blocks, hidden size %d, patch %d, tubelet %d",
        len(get_encoder_blocks(model)),
        model.embed_dim,
        model.patch_size,
        model.tubelet_size,
    )

    if config.print_model_structure:
        print_model_structure(model)

    return model, device, dtype
