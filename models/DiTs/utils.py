#!/usr/bin/env python3

"""
Shared helpers for the CogVideoX scripts: logging, YAML config loading, device
and dtype selection, pipeline loading and seeded random generators.
"""

import logging
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import yaml

from config import ARGS_PATH, COGVIDEOX_2B, DIT_MODELS, VIDEO_REPA_2B, section
from diffusers import (
    CogVideoXDDIMScheduler,
    CogVideoXPipeline,
    CogVideoXTransformer3DModel,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

LOGGER = logging.getLogger("cogvideox")

# Every script's settings live in the root args.yaml (config.py); the model
# and generation settings are its DiT.inference section.
DEFAULT_CONFIG_PATH = ARGS_PATH
FAMILY = "DiT"
INFERENCE_SECTION = "inference"

# Models load_config_pipeline can load (named in config.py, so scripts can
# select them without importing diffusers). VideoREPA-2b is CogVideoX-2b with
# a fine-tuned transformer (https://huggingface.co/aHapBean/VideoREPA).
MODELS = DIT_MODELS
DEFAULT_MODEL = COGVIDEOX_2B

# Class name stored in the config.json of VideoREPA transformer checkpoints.
VIDEOREPA_TRANSFORMER_CLASS = "CogVideoXTransformer3DModelAlign"


def resolve_model(name: str) -> str:
    """Canonical name of a model in MODELS, matched case-insensitively."""
    for model in MODELS:
        if str(name).strip().lower() == model.lower():
            return model

    raise ValueError(f"model must be one of {MODELS}, got {name!r}.")


@dataclass
class InferenceConfig:
    """Inference settings read from the YAML config."""

    prompt: str
    output_video: str = "./output.mp4"
    video_path: str = ""
    # CogVideoX-2b: Hugging Face model ID or local directory.
    cvx_model_path: str = "THUDM/CogVideoX-2b"
    # VideoREPA-2b: base CogVideoX-2b (VAE, T5, tokenizer, scheduler) plus
    # the fine-tuned transformer in <transformer_path>/<subfolder>.
    video_repa_base_model_path: str = "zai-org/CogVideoX-2b"
    video_repa_transformer_path: str = "aHapBean/VideoREPA"
    video_repa_transformer_subfolder: str = "VideoREPA_2B/transformer"
    dtype: str = "float16"
    num_frames: int = 49
    height: int = 480
    width: int = 720
    num_inference_steps: int = 50
    guidance_scale: float = 6.0
    seed: int = 42
    fps: int = 8
    local_files_only: bool = False
    cpu_offload: bool = True
    print_model_structure: bool = False


def load_yaml(config_path: str) -> Dict[str, Any]:
    """Read a YAML file whose top level is a mapping."""
    with open(config_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping.")

    return data


def load_inference_config(
    config_path: str = str(DEFAULT_CONFIG_PATH),
) -> InferenceConfig:
    """
    Build an InferenceConfig from the inference section of the YAML config
    (args.yaml by default).

    The section holds prompt, video_path (input video), result_path (output
    video) and the InferenceConfig settings. Keys missing from it keep their
    defaults.
    """
    settings = section(INFERENCE_SECTION, FAMILY, config_path)

    prompt = settings.pop("prompt", None)
    result_path = settings.pop("result_path", None)
    video_path = settings.pop("video_path", None)

    allowed = {field.name for field in fields(InferenceConfig)}
    allowed -= {"prompt", "output_video", "video_path"}
    unknown = sorted(set(settings) - allowed)

    if unknown:
        raise ValueError(
            f"Unknown keys in the '{INFERENCE_SECTION}' section of "
            f"{config_path}: {', '.join(unknown)}"
        )

    if not prompt:
        raise ValueError(
            f"{INFERENCE_SECTION}.prompt must be set in {config_path}."
        )

    if result_path:
        settings["output_video"] = result_path

    if video_path:
        settings["video_path"] = video_path

    return InferenceConfig(prompt=prompt, **settings)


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


def make_generator(device: str, seed: int) -> torch.Generator:
    """
    Create a seeded generator. It lives on CUDA whenever the pipeline does,
    otherwise on CPU.
    """
    generator_device = "cuda" if device == "cuda" else "cpu"
    return torch.Generator(device=generator_device).manual_seed(seed)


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
    skip_components: Sequence[str] = (),
    transformer: Optional[torch.nn.Module] = None,
) -> CogVideoXPipeline:
    """
    Load CogVideoX from a Hugging Face model ID or local directory.

    If model_path is a model ID, Hugging Face downloads it into the local
    Hugging Face cache automatically. If model_path is a local directory,
    loading occurs entirely from that directory.

    Components named in skip_components (e.g. text_encoder, tokenizer) are
    not loaded and stay None on the pipeline. A given transformer replaces
    the one in model_path, which is then not loaded.
    """
    LOGGER.info("Loading model from: %s", model_path)
    LOGGER.info("Using dtype: %s", dtype)
    LOGGER.info("Using device: %s", device)

    if skip_components:
        LOGGER.info("Not loading: %s", ", ".join(skip_components))

    components: Dict[str, Any] = {name: None for name in skip_components}

    if transformer is not None:
        components["transformer"] = transformer

    pipe = CogVideoXPipeline.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=local_files_only,
        **components,
    )

    # These options reduce VAE memory usage.
    if getattr(pipe, "vae", None) is not None:
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()

    if device == "cuda":
        if cpu_offload:
            # Sequential CPU offload reduces VRAM usage but is slower.
            pipe.enable_sequential_cpu_offload(gpu_id=torch.cuda.current_device())
            LOGGER.info("Enabled sequential CPU offload.")
        else:
            pipe.to(device)
            LOGGER.info("Moved pipeline to CUDA.")
    else:
        pipe.to(device)
        LOGGER.info("Moved pipeline to CPU.")

    return pipe


def model_identity(config: InferenceConfig, model: str = DEFAULT_MODEL) -> Dict[str, str]:
    """The settings that define a model's weights, e.g. for cache configs."""
    model = resolve_model(model)

    if model == VIDEO_REPA_2B:
        return {
            "model": model,
            "model_path": config.video_repa_base_model_path,
            "transformer_path": config.video_repa_transformer_path,
            "transformer_subfolder": config.video_repa_transformer_subfolder,
        }

    return {"model": model, "model_path": config.cvx_model_path}


def model_dimensions(
    config: InferenceConfig, model: str = DEFAULT_MODEL
) -> Tuple[int, int]:
    """
    (number of Transformer blocks, num_train_timesteps) of a model, read from
    its config files without loading any weights.
    """
    model = resolve_model(model)
    identity = model_identity(config, model)

    if model == VIDEO_REPA_2B:
        transformer_config = CogVideoXTransformer3DModel.load_config(
            identity["transformer_path"],
            subfolder=identity["transformer_subfolder"] or None,
            local_files_only=config.local_files_only,
        )
    else:
        transformer_config = CogVideoXTransformer3DModel.load_config(
            identity["model_path"],
            subfolder="transformer",
            local_files_only=config.local_files_only,
        )

    scheduler_config = CogVideoXDDIMScheduler.load_config(
        identity["model_path"],
        subfolder="scheduler",
        local_files_only=config.local_files_only,
    )

    return int(transformer_config["num_layers"]), int(
        scheduler_config["num_train_timesteps"]
    )


def text_encoder_path(config: InferenceConfig, model: str = DEFAULT_MODEL) -> str:
    """Model ID or directory the model's T5 text encoder is loaded from."""
    return model_identity(config, model)["model_path"]


def load_videorepa_transformer(
    transformer_path: str,
    transformer_subfolder: str,
    dtype: torch.dtype,
    local_files_only: bool,
) -> torch.nn.Module:
    """
    Load the fine-tuned VideoREPA transformer into the standard CogVideoX
    transformer class (as models/video-repa/run.py does).

    The checkpoint also holds alignment parameters (projectors.*,
    downsampler_cogvideo_output.*) used only by the training loss; they are
    dropped with a "Some weights ... were not used" warning, as expected.
    """
    subfolder = transformer_subfolder or None

    LOGGER.info(
        "Loading VideoREPA transformer from: %s (subfolder: %s)",
        transformer_path,
        subfolder,
    )

    # Guard against silently running the baseline: a plain CogVideoX-2B
    # transformer would load without errors.
    transformer_config = CogVideoXTransformer3DModel.load_config(
        transformer_path,
        subfolder=subfolder,
        local_files_only=local_files_only,
    )

    if transformer_config.get("_class_name") != VIDEOREPA_TRANSFORMER_CLASS:
        LOGGER.warning(
            "Transformer config class is '%s', not '%s'. This does not look "
            "like a VideoREPA checkpoint; check video_repa_transformer_path.",
            transformer_config.get("_class_name"),
            VIDEOREPA_TRANSFORMER_CLASS,
        )

    return CogVideoXTransformer3DModel.from_pretrained(
        transformer_path,
        subfolder=subfolder,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    )


def load_config_pipeline(
    config: InferenceConfig,
    skip_components: Sequence[str] = (),
    model: str = DEFAULT_MODEL,
) -> Tuple[CogVideoXPipeline, str, torch.dtype]:
    """
    Resolve the device and dtype from an InferenceConfig and load the
    pipeline of model (one of MODELS), without skip_components. Returns
    (pipe, device, dtype).

    Video-repa-2b loads the base CogVideoX-2b pipeline with the fine-tuned
    VideoREPA transformer in place of the base one (unless "transformer" is
    skipped). The base DDIM scheduler is kept: VideoREPA's DPM sampling
    scheduler has the same noise schedule (alphas_cumprod).
    """
    model = resolve_model(model)
    device, dtype = resolve_device_and_dtype(config.dtype)
    identity = model_identity(config, model)
    transformer = None

    LOGGER.info("Model: %s", identity)

    if model == VIDEO_REPA_2B and "transformer" not in skip_components:
        transformer = load_videorepa_transformer(
            config.video_repa_transformer_path,
            config.video_repa_transformer_subfolder,
            dtype=dtype,
            local_files_only=config.local_files_only,
        )

    pipe = load_pipeline(
        model_path=identity["model_path"],
        dtype=dtype,
        device=device,
        local_files_only=config.local_files_only,
        cpu_offload=config.cpu_offload,
        skip_components=skip_components,
        transformer=transformer,
    )

    return pipe, device, dtype
