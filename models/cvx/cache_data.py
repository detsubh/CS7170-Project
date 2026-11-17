#!/usr/bin/env python3

"""
Cache IntPhys2 features for linear probing. Two modes, selected by mode in
the cache_data section of args.yaml. The cache format is defined in data.py
(codebase root), which reads it back.

fw_noised
    Encode every video once with the CogVideoX VAE and cache the fp16
    latents with their label, condition, and scene. With store_activations,
    each video's latents are also noised to every timesteps value with every
    seeds value (forward Gaussian noising, q(x_t | x_0)) and passed through
    the Transformer, and the outputs of layers are pooled (pooling) and
    cached: one activation per (timestep, layer, seed), i.e. #timesteps x
    #layers x #seeds per video. The noise generator is reset per video,
    timestep, and seed, so all videos share the same draw for a seed
    regardless of batch size or order.

inv_noised
    Encode every video, invert its latents with DDIM inversion (method:
    ife, the Iteration-Free Fixed-Point Estimator of recon.py) on an
    inversion_steps grid from t = 0 to t = 999, and cache only the pooled
    Transformer activations (no latents). Activations of noise level step k
    are tapped from IFE's own k-th network call, on (z_hat_k, label
    grid[k + 1]); the inversion stops after the last requested step. layers
    may be "all" (every Transformer block). Each tapped block output is
    pooled on the GPU with every activation_pooling: mean -> (1920,);
    spatial_mean drops the first of the 13 latent frames and averages each
    chunk of spatial_pooling_stride frames over frames and space -> (3,
    1920) for a stride of 4. One activation per (step, layer, pooling),
    i.e. #noise_level_steps x #layers x #activation_pooling per video.

With an empty prompt (both modes), the T5 embedding of "" is read from
null_text_embedding_path (default <output_root or cache_root>/
null_text_embedding.pt). If that file is missing, only the text encoder is
loaded, the embedding is encoded once and saved there, and the encoder is
freed. The pipeline that runs the Transformer is loaded without the T5
encoder and tokenizer. A non-empty prompt is encoded with T5 as before.

Raw metadata columns used: SceneIndex (scene; 0_1 and 0_2 are generations
of scene 0), file_name (video path relative to the split directory),
condition, and type ({1,2}_Possible -> 1, {1,2}_Impossible -> 0).

Already-cached videos are skipped, so an interrupted run can resume. Each
cache file is written under a .tmp name and renamed when complete, so a
save cut off mid-write is redone on resume. The settings are written to
cache_config.json up front and must match on a resume (set overwrite to
rebuild). metadata.csv is written last.

Settings are in args.yaml (cache_data.<mode>); model settings (model_path,
num_frames, height, width) come from inference_args.yaml. split defaults to
Main.

    python cache_data.py
"""

import gc
import json
import os
import sys
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
import yaml

from diffusion import add_noise, encode_text, encode_video
from get_activations import ActivationRecorder, collect_latent_activations
from recon import CogVideoXODE, ife_states, timestep_grid
from utils import (
    LOGGER,
    load_config_pipeline,
    load_inference_config,
    make_generator,
)
from video_processing import load_video_tensor, preprocess_video

# data.py lives at the codebase root. Appended so this directory's modules
# (utils, ...) keep priority.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from data import (  # noqa: E402
    CACHE_ROOT,
    CONFIG_FILE,
    INVERSE_POOLINGS,
    METADATA_COLUMNS,
    METADATA_FILE,
    POOLINGS,
    VIDEOS_DIR,
    activation_key,
    cache_dir_for,
    inverse_activation_key,
    video_cache_file,
)



RAW_COLUMNS = ["name", "SceneIndex", "file_name", "condition", "type"]

LABELS = {"possible": 1, "impossible": 0}

# Files are written as <name>.tmp and renamed when complete.
TMP_SUFFIX = ".tmp"

DEFAULT_SPLIT = "Main"

# Files under a split directory that count as videos.
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

INVERSION_METHODS = ("ife",)

# Null-text embedding cache: encode_text's sequence length, the default file
# name, and the pipeline components skipped with and without text.
NULL_TEXT_SEQ_LEN = 226
NULL_TEXT_FILE = "null_text_embedding.pt"
TEXT_COMPONENTS = ("text_encoder", "tokenizer")
TEXT_ONLY_SKIP = ("transformer", "vae")


def split_of(config: Dict[str, Any]) -> str:
    return config.get("split") or DEFAULT_SPLIT


def type_to_label(video_type: str) -> int:
    """Map a type value such as 1_Possible or 2_Impossible to 1 or 0."""
    outcome = video_type.split("_", 1)[-1].strip().lower()

    if outcome not in LABELS:
        raise ValueError(f"Unknown video type: {video_type!r}")

    return LABELS[outcome]


def load_raw_metadata(
    data_root: Union[str, Path] = None,
    split: str = DEFAULT_SPLIT,
) -> pd.DataFrame:
    """
    Read <data_root>/<split>/metadata.csv and add the label, base scene,
    full video path, and cache file of every row.

    Every video file under <data_root>/<split> (any depth, VIDEO_EXTENSIONS)
    must be listed in metadata.csv. Rows whose video is not on disk are
    dropped (logged), so only the videos present are cached.
    """
    split_dir = Path(data_root) / split
    metadata_path = split_dir / "metadata.csv"
    df = pd.read_csv(metadata_path, dtype=str)[RAW_COLUMNS]

    df["label"] = df["type"].map(type_to_label)
    # 0_1, 0_2 are regenerations of scene 0.
    df["scene"] = df["SceneIndex"].str.split("_").str[0]
    df["video_path"] = [str(split_dir / name) for name in df["file_name"]]
    df["cache_file"] = df["name"].map(video_cache_file)

    # Normalized so "a/./b.mp4" and "a/b.mp4" compare equal.
    listed = {os.path.normpath(path) for path in df["video_path"]}
    on_disk = {
        os.path.normpath(str(path))
        for path in split_dir.rglob("*")
        if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file()
    }

    unlisted = sorted(on_disk - listed)

    if unlisted:
        raise ValueError(
            f"{len(unlisted)} videos in {split_dir} are not listed in "
            f"{metadata_path}, e.g. {unlisted[0]}"
        )

    is_present = df["video_path"].map(lambda path: os.path.normpath(path) in on_disk)
    num_missing = int((~is_present).sum())

    if num_missing:
        LOGGER.info(
            "%d of %d videos listed in %s are not in %s; skipping them, "
            "e.g. %s",
            num_missing,
            len(df),
            metadata_path,
            split_dir,
            df.loc[~is_present, "video_path"].iloc[0],
        )
        df = df[is_present].reset_index(drop=True)

    if df.empty:
        raise FileNotFoundError(
            f"None of the videos listed in {metadata_path} are in {split_dir}."
        )

    return df


class RawVideoDataset(Dataset):
    """
    (video, index) pairs, decoded and preprocessed in DataLoader workers.
    video is a float32 (3, frames, height, width) tensor in [-1, 1].
    """

    def __init__(self, video_paths, num_frames: int, height: int, width: int):
        self.video_paths = list(video_paths)
        self.num_frames = num_frames
        self.height = height
        self.width = width

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        video = preprocess_video(
            load_video_tensor(self.video_paths[index], num_frames=self.num_frames),
            height=self.height,
            width=self.width,
        )[0]

        return video, index


def make_video_loader(
    todo: pd.DataFrame,
    cache_config: Dict[str, Any],
    config: Dict[str, Any],
) -> DataLoader:
    return DataLoader(
        RawVideoDataset(
            todo["video_path"],
            num_frames=cache_config["num_frames"],
            height=cache_config["height"],
            width=cache_config["width"],
        ),
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        shuffle=False,
    )


def save_cache_file(path: Path, row: pd.Series, payload: Dict[str, Any]):
    """
    Save one video's payload with its label and metadata. Written under a
    temporary name and renamed once complete, so an interrupted save never
    leaves a .pt that a resume would skip.
    """
    tmp_path = path.with_name(path.name + TMP_SUFFIX)

    torch.save(
        {
            **payload,
            "label": int(row["label"]),
            "condition": row["condition"],
            "scene": row["scene"],
            "SceneIndex": row["SceneIndex"],
            "file_name": row["file_name"],
        },
        tmp_path,
    )
    tmp_path.replace(path)


def token_grid_for(transformer, latents: torch.Tensor) -> Tuple[int, int, int]:
    """(latent_frames, patch_rows, patch_cols) of the Transformer's video tokens."""
    patch_size = transformer.config.patch_size
    patch_size_t = getattr(transformer.config, "patch_size_t", None) or 1

    return (
        latents.shape[1] // patch_size_t,
        latents.shape[-2] // patch_size,
        latents.shape[-1] // patch_size,
    )


# ---------------------------------------------------------------------------
# Text conditioning: an empty prompt uses a cached null-text embedding, so
# the T5 encoder is never part of the pipeline that runs the Transformer.
# ---------------------------------------------------------------------------


def load_null_prompt_embeds(path: Union[str, Path], inference_config) -> torch.Tensor:
    """
    The (1, 226, 4096) T5 embedding of the empty prompt, on the CPU. Read
    from path; if the file is missing, the text encoder alone is loaded
    once to encode it, the result is saved to path, and the encoder freed.
    """
    path = Path(path)
    expected = {
        "prompt": "",
        "model_path": inference_config.model_path,
        "max_sequence_length": NULL_TEXT_SEQ_LEN,
    }

    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        mismatched = {
            key: (saved.get(key), value)
            for key, value in expected.items()
            if saved.get(key) != value
        }

        if mismatched:
            raise ValueError(
                f"{path} holds a different null text embedding (saved, "
                f"expected): {mismatched}. Delete it or set another "
                "null_text_embedding_path."
            )

        prompt_embeds = saved["prompt_embeds"]
        LOGGER.info(
            "Loaded null text embedding %s from: %s",
            tuple(prompt_embeds.shape),
            path,
        )
        return prompt_embeds

    LOGGER.info("No null text embedding at %s; encoding it once with T5.", path)

    # Only the tokenizer and T5 encoder (and the scheduler) are loaded.
    pipe, _, _ = load_config_pipeline(
        inference_config, skip_components=TEXT_ONLY_SKIP
    )

    with torch.inference_mode():
        prompt_embeds = encode_text(
            pipe,
            "",
            batch_size=1,
            device=pipe._execution_device,
            dtype=pipe.text_encoder.dtype,
            max_sequence_length=NULL_TEXT_SEQ_LEN,
        ).cpu()

    # A normal (non-inference) tensor, usable outside inference_mode.
    prompt_embeds = prompt_embeds.clone()

    del pipe
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + TMP_SUFFIX)
    torch.save(
        {
            **expected,
            "prompt_embeds": prompt_embeds,
            "dtype": str(prompt_embeds.dtype),
        },
        tmp_path,
    )
    tmp_path.replace(path)
    LOGGER.info(
        "Saved null text embedding %s to: %s; T5 encoder freed.",
        tuple(prompt_embeds.shape),
        path,
    )

    return prompt_embeds


def prepare_prompt_embeds(
    config: Dict[str, Any],
    inference_config,
    batch_size: int,
    needs_text: bool = True,
) -> Tuple[Optional[torch.Tensor], Tuple[str, ...]]:
    """
    Text conditioning to use before the main pipeline is loaded:
    (prompt_embeds, skip_components) for load_config_pipeline.

    Without text (needs_text False), or with an empty prompt, the T5
    encoder is skipped; an empty prompt gives the cached null-text
    embedding (null_text_embedding_path, by default
    <output_root or cache_root>/null_text_embedding.pt) repeated to
    (batch_size, 226, 4096). A non-empty prompt returns (None, ()): the
    pipeline keeps T5 and encodes it (see resolve_prompt_embeds).
    """
    if not needs_text:
        return None, TEXT_COMPONENTS

    if config.get("prompt"):
        return None, ()

    path = config.get("null_text_embedding_path") or (
        Path(config.get("output_root") or config["cache_root"]) / NULL_TEXT_FILE
    )
    prompt_embeds = load_null_prompt_embeds(path, inference_config)

    return prompt_embeds.repeat(batch_size, 1, 1), TEXT_COMPONENTS


def resolve_prompt_embeds(
    pipe,
    prompt: str,
    prompt_embeds: Optional[torch.Tensor],
    batch_size: int,
) -> torch.Tensor:
    """
    prompt_embeds from prepare_prompt_embeds on the Transformer's device and
    dtype, or, if None, prompt encoded with the pipeline's T5 encoder.
    """
    if prompt_embeds is None:
        return encode_text(
            pipe,
            prompt,
            batch_size=batch_size,
            device=pipe._execution_device,
            dtype=pipe.transformer.dtype,
        )

    return prompt_embeds.to(
        device=pipe._execution_device, dtype=pipe.transformer.dtype
    )


# ---------------------------------------------------------------------------
# Mode: fw_noised
# ---------------------------------------------------------------------------


def pool_activation(
    activation: torch.Tensor,
    token_grid: Tuple[int, int, int],
    pooling: str,
) -> torch.Tensor:
    """
    Pool (batch, tokens, dim) block outputs: mean -> (batch, dim), time ->
    (batch, latent_frames, dim), none -> unchanged. Tokens are ordered
    (frames, rows, cols) as in token_grid.
    """
    if pooling == "none":
        return activation

    # Average in float32, store in fp16.
    activation = activation.float()

    if pooling == "mean":
        pooled = activation.mean(dim=1)
    else:
        pooled = activation.unflatten(1, (token_grid[0], -1)).mean(dim=2)

    return pooled.half()


def batch_activations(
    pipe,
    latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    cache_config: Dict[str, Any],
    device: str,
) -> Dict[str, torch.Tensor]:
    """
    Pooled activations of one batch of clean latents at every configured
    (timestep, layer, seed), keyed by activation_key with a leading batch
    dim. One Transformer pass per (timestep, seed) records all layers.
    """
    activations = {}
    batch_size = latents.shape[0]

    for timestep in cache_config["timesteps"]:
        timesteps = torch.full(
            (batch_size,), timestep, dtype=torch.long, device=latents.device
        )

        for seed in cache_config["seeds"]:
            # One generator per video so its noise doesn't depend on batching.
            noisy_latents = torch.cat(
                [
                    add_noise(
                        pipe.scheduler,
                        latents[i : i + 1],
                        timestep,
                        generator=make_generator(device, seed),
                    )[0]
                    for i in range(batch_size)
                ]
            )

            result = collect_latent_activations(
                pipe,
                noisy_latents,
                timesteps,
                cache_config["layers"],
                prompt_embeds[:batch_size],
                height=cache_config["height"],
                width=cache_config["width"],
                save_dtype=torch.float16,
            )

            for layer in cache_config["layers"]:
                activations[activation_key(timestep, layer, seed)] = pool_activation(
                    result.activations[layer],
                    result.token_grid,
                    cache_config["pooling"],
                )

    return activations


def build_cache_config(
    config: Dict[str, Any],
    inference_config,
) -> Dict[str, Any]:
    """Settings that define the cache contents; written to cache_config.json."""
    cache_config = {
        "split": split_of(config),
        "num_frames": inference_config.num_frames,
        "height": inference_config.height,
        "width": inference_config.width,
        "model_path": inference_config.model_path,
        "dtype": "float16",
        "store_activations": bool(config["store_activations"]),
        "timesteps": [],
        "layers": [],
        "seeds": [],
        "prompt": None,
        "pooling": None,
    }

    if config["store_activations"]:
        if not all(config.get(key) for key in ("timesteps", "layers", "seeds")):
            raise ValueError("store_activations needs timesteps, layers, and seeds.")

        if config["pooling"] not in POOLINGS:
            raise ValueError(
                f"pooling must be one of {POOLINGS}, got {config['pooling']!r}."
            )

        cache_config.update(
            timesteps=sorted({int(timestep) for timestep in config["timesteps"]}),
            layers=sorted({int(layer) for layer in config["layers"]}),
            seeds=sorted({int(seed) for seed in config["seeds"]}),
            prompt=config["prompt"] or "",
            pooling=config["pooling"],
        )

    return cache_config


def prepare_cache_dir(
    split_dir: Path,
    cache_config: Dict[str, Any],
    overwrite: bool,
):
    """
    Create the cache directory and write cache_config.json, refusing to mix
    settings with an existing cache unless overwrite is set.
    """
    config_path = split_dir / CONFIG_FILE

    if config_path.is_file() and not overwrite:
        with open(config_path, "r", encoding="utf-8") as file:
            existing = json.load(file)

        if existing != cache_config:
            raise ValueError(
                f"{config_path} was built with different settings:\n"
                f"  cached:  {existing}\n  current: {cache_config}\n"
                "Use another cache_root/output_root or set overwrite=True to "
                "rebuild."
            )

    (split_dir / VIDEOS_DIR).mkdir(parents=True, exist_ok=True)

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(cache_config, file, indent=2)


def encode_videos(
    todo: pd.DataFrame,
    split_dir: Path,
    cache_config: Dict[str, Any],
    inference_config,
    config: Dict[str, Any],
):
    """Encode every video in todo and save one cache file per video."""
    # Before the main pipeline, so it can be loaded without T5.
    prompt_embeds, skip_components = prepare_prompt_embeds(
        config,
        inference_config,
        config["batch_size"],
        needs_text=cache_config["store_activations"],
    )
    pipe, device, _ = load_config_pipeline(
        inference_config, skip_components=skip_components
    )

    if cache_config["store_activations"]:
        # Logged once here; the per-pass hook logs are at debug level.
        blocks = pipe.transformer.transformer_blocks
        LOGGER.info(
            "Tapping %d of %d Transformer blocks: %s | timesteps %s | "
            "seeds %s | %s pooling",
            len(cache_config["layers"]),
            len(blocks),
            ", ".join(
                f"transformer_blocks.{layer} ({type(blocks[layer]).__name__})"
                for layer in cache_config["layers"]
            ),
            cache_config["timesteps"],
            cache_config["seeds"],
            cache_config["pooling"],
        )

        with torch.inference_mode():
            prompt_embeds = resolve_prompt_embeds(
                pipe, cache_config["prompt"], prompt_embeds, config["batch_size"]
            )

    loader = make_video_loader(todo, cache_config, config)

    for video, indices in tqdm(loader, desc=f"Caching {cache_config['split']}"):
        with torch.inference_mode():
            latents = encode_video(pipe, video)

            activations = {}

            if cache_config["store_activations"]:
                activations = batch_activations(
                    pipe, latents, prompt_embeds, cache_config, device
                )

        latents = latents.half().cpu()

        for i, index in enumerate(indices.tolist()):
            row = todo.iloc[index]

            # clone() so each file stores only its own slice of the batch.
            save_cache_file(
                split_dir / row["cache_file"],
                row,
                {
                    "latents": latents[i].clone(),
                    "activations": {
                        key: value[i].clone() for key, value in activations.items()
                    },
                },
            )


def run_split(
    config: Dict[str, Any],
    split_dir: Path,
    cache_config: Dict[str, Any],
    encode_fn: Callable[[pd.DataFrame], None],
):
    """
    Write cache_config.json, cache every not-yet-cached video of the split
    with encode_fn(todo), then write the index.
    """
    split = split_of(config)
    prepare_cache_dir(split_dir, cache_config, config["overwrite"])

    # Leftovers of saves interrupted in an earlier run; their videos have no
    # .pt yet, so they are encoded again below.
    for tmp_path in (split_dir / VIDEOS_DIR).glob(f"*{TMP_SUFFIX}"):
        tmp_path.unlink()

    df = load_raw_metadata(config["data_root"], split)
    is_cached = df["cache_file"].map(lambda path: (split_dir / path).is_file())
    todo = df if config["overwrite"] else df[~is_cached].reset_index(drop=True)

    num_cached = int(is_cached.sum())

    LOGGER.info(
        "%s: %d videos | %d already cached, skipped | %d left to encode | "
        "cache at %s",
        split,
        len(df),
        len(df) - len(todo),
        len(todo),
        split_dir,
    )

    if config["overwrite"] and num_cached:
        LOGGER.info("overwrite=True: re-encoding %d cached videos.", num_cached)

    if len(todo):
        encode_fn(todo)

    # Written last: data.py treats a split without it as incomplete.
    metadata_path = split_dir / METADATA_FILE
    tmp_path = metadata_path.with_name(metadata_path.name + TMP_SUFFIX)
    df[METADATA_COLUMNS].to_csv(tmp_path, index=False)
    tmp_path.replace(metadata_path)
    LOGGER.info("Saved metadata to: %s", split_dir / METADATA_FILE)


def cache_split(config: Dict[str, Any]):
    """fw_noised: cache latents (and forward-noised activations) of one split."""
    inference_config = load_inference_config(config["inference_config"])
    cache_config = build_cache_config(config, inference_config)
    split_dir = cache_dir_for(config["cache_root"], cache_config["split"])

    run_split(
        config,
        split_dir,
        cache_config,
        lambda todo: encode_videos(
            todo, split_dir, cache_config, inference_config, config
        ),
    )


# ---------------------------------------------------------------------------
# Mode: inv_noised
# ---------------------------------------------------------------------------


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
        raise ValueError("layers must name at least one Transformer block.")

    invalid = [layer for layer in layers if not 0 <= layer < num_blocks]

    if invalid:
        raise ValueError(
            f"Layers {invalid} are invalid; the Transformer has {num_blocks} blocks."
        )

    return layers


def build_inverse_cache_config(
    config: Dict[str, Any],
    inference_config,
    num_blocks: int,
    num_train_timesteps: int,
) -> Dict[str, Any]:
    """
    Settings that define an inverse-noising cache; written to
    cache_config.json. step_timesteps[i] is the timestep label of the
    network call tapped for noise_level_steps[i].
    """
    method = config.get("method", "ife")

    if method not in INVERSION_METHODS:
        raise ValueError(
            f"method must be one of {INVERSION_METHODS}, got {method!r}."
        )

    grid = timestep_grid(config["inversion_steps"], num_train_timesteps)
    num_steps = len(grid) - 1

    steps = sorted({int(step) for step in config["noise_level_steps"]})

    if not steps or steps[0] < 0 or steps[-1] >= num_steps:
        raise ValueError(
            f"noise_level_steps must lie in [0, {num_steps}) for "
            f"{num_steps} inversion steps, got {config['noise_level_steps']}."
        )

    poolings = config["activation_pooling"]

    if isinstance(poolings, str):
        poolings = [poolings]

    # Deduplicated, in the given order.
    poolings = list(dict.fromkeys(poolings))
    unknown = [pooling for pooling in poolings if pooling not in INVERSE_POOLINGS]

    if not poolings or unknown:
        raise ValueError(
            f"activation_pooling must be a non-empty subset of "
            f"{INVERSE_POOLINGS}, got {config['activation_pooling']!r}."
        )

    stride = int(config.get("spatial_pooling_stride", 4))

    if stride < 1:
        raise ValueError(f"spatial_pooling_stride must be >= 1, got {stride}.")

    return {
        "split": split_of(config),
        "num_frames": inference_config.num_frames,
        "height": inference_config.height,
        "width": inference_config.width,
        "model_path": inference_config.model_path,
        "dtype": "float16",
        "noising": "inverse",
        "method": method,
        "inversion_steps": num_steps,
        "ife_initial_estimate": bool(config.get("ife_initial_estimate", True)),
        "grid": grid,
        "noise_level_steps": steps,
        "step_timesteps": [grid[step + 1] for step in steps],
        "layers": resolve_layers(config["layers"], num_blocks),
        "prompt": config.get("prompt") or "",
        "activation_pooling": poolings,
        "spatial_pooling_stride": stride,
    }


def pool_inverse(
    activation: torch.Tensor,
    token_grid: Tuple[int, int, int],
    poolings: Sequence[str],
    stride: int,
) -> Dict[str, torch.Tensor]:
    """
    Pool (batch, tokens, dim) block outputs, tokens ordered (frames, rows,
    cols) as in token_grid, with every pooling in poolings (float32; the
    recorder stores fp16):
        mean          -> (batch, dim)
        spatial_mean  -> (batch, (frames - 1) / stride, dim): the first latent
                         frame is dropped and each chunk of stride frames is
                         averaged over its frames and tokens.
    """
    frames = token_grid[0]

    if activation.shape[1] != frames * token_grid[1] * token_grid[2]:
        raise ValueError(
            f"Expected {token_grid} = {frames * token_grid[1] * token_grid[2]} "
            f"video tokens, got activation shape {tuple(activation.shape)}."
        )

    activation = activation.float()
    pooled = {}

    for pooling in poolings:
        if pooling == "mean":
            pooled[pooling] = activation.mean(dim=1)
        elif pooling == "spatial_mean":
            if (frames - 1) % stride:
                raise ValueError(
                    f"spatial_mean needs latent_frames - 1 = {frames - 1} to "
                    f"be divisible by spatial_pooling_stride = {stride}."
                )

            # (batch, frames - 1, rows * cols, dim) without the first frame,
            # then (batch, chunks, stride, rows * cols, dim).
            per_frame = activation.unflatten(1, (frames, -1))[:, 1:]
            pooled[pooling] = per_frame.unflatten(1, (-1, stride)).mean(dim=(2, 3))
        else:
            raise ValueError(f"Unknown pooling {pooling!r}.")

    return pooled


def inverse_batch_activations(
    pipe,
    latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    cache_config: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    """
    Invert one batch of clean latents with IFE and return the pooled
    activations of every configured (step, layer, pooling), keyed by
    inverse_activation_key with a leading batch dim. Step k's activations
    come from IFE's k-th network call (on z_hat_k with label grid[k + 1]);
    the inversion stops after the last configured step.
    """
    transformer = pipe.transformer
    batch_size, latent_frames = latents.shape[:2]
    layers = cache_config["layers"]
    steps = set(cache_config["noise_level_steps"])

    ode = CogVideoXODE(
        pipe,
        prompt_embeds[:batch_size],
        cache_config["height"],
        cache_config["width"],
        latent_frames,
    )
    reduce_fn = partial(
        pool_inverse,
        token_grid=token_grid_for(transformer, latents),
        poolings=cache_config["activation_pooling"],
        stride=cache_config["spatial_pooling_stride"],
    )

    states = ife_states(
        ode, latents.float(), cache_config["grid"], cache_config["ife_initial_estimate"]
    )
    # The clean latents at grid[0]; no network call.
    next(states)

    activations = {}

    for step in range(max(steps) + 1):
        if step not in steps:
            next(states)
            continue

        nfe_before = ode.nfe

        # The full forward pass is needed to continue the inversion.
        with ActivationRecorder(
            transformer,
            layers,
            save_dtype=torch.float16,
            stop_early=False,
            reduce_fn=reduce_fn,
        ) as recorder:
            next(states)

        if ode.nfe - nfe_before != 1:
            raise RuntimeError(
                f"Expected one network call for step {step}, got "
                f"{ode.nfe - nfe_before}."
            )

        missing = [layer for layer in layers if layer not in recorder.activations]

        if missing:
            raise RuntimeError(f"No activations recorded for layers {missing}.")

        for layer in layers:
            for pooling, value in recorder.activations[layer].items():
                activations[inverse_activation_key(step, layer, pooling)] = value

    return activations


def encode_videos_inverse(
    todo: pd.DataFrame,
    split_dir: Path,
    cache_config: Dict[str, Any],
    pipe,
    config: Dict[str, Any],
    prompt_embeds: Optional[torch.Tensor] = None,
):
    """
    Invert every video in todo and save its activations, one file per video.
    prompt_embeds come from prepare_prompt_embeds; None encodes the prompt
    with the pipeline's T5 encoder.
    """
    blocks = pipe.transformer.transformer_blocks
    LOGGER.info(
        "%s inversion, %d steps | tapping %d of %d Transformer blocks (%s) | "
        "steps %s at timestep labels %s | pooling %s (stride %d)",
        cache_config["method"],
        cache_config["inversion_steps"],
        len(cache_config["layers"]),
        len(blocks),
        type(blocks[0]).__name__,
        cache_config["noise_level_steps"],
        cache_config["step_timesteps"],
        cache_config["activation_pooling"],
        cache_config["spatial_pooling_stride"],
    )

    with torch.inference_mode():
        prompt_embeds = resolve_prompt_embeds(
            pipe, cache_config["prompt"], prompt_embeds, config["batch_size"]
        )

    loader = make_video_loader(todo, cache_config, config)

    for video, indices in tqdm(
        loader, desc=f"Caching inverse activations {cache_config['split']}"
    ):
        with torch.inference_mode():
            latents = encode_video(pipe, video)
            activations = inverse_batch_activations(
                pipe, latents, prompt_embeds, cache_config
            )

        for i, index in enumerate(indices.tolist()):
            row = todo.iloc[index]

            # clone() so each file stores only its own slice of the batch.
            save_cache_file(
                split_dir / row["cache_file"],
                row,
                {
                    "activations": {
                        key: value[i].clone() for key, value in activations.items()
                    },
                },
            )


def cache_inverse_split(config: Dict[str, Any]):
    """inv_noised: cache IFE-inversion activations of one split."""
    inference_config = load_inference_config(config["inference_config"])

    # With an empty prompt, the cached null-text embedding (encoded once if
    # missing) replaces T5, which the main pipeline then never loads.
    prompt_embeds, skip_components = prepare_prompt_embeds(
        config, inference_config, config["batch_size"]
    )

    # Loaded up front: layers: all needs the number of Transformer blocks.
    pipe, _, _ = load_config_pipeline(
        inference_config, skip_components=skip_components
    )

    cache_config = build_inverse_cache_config(
        config,
        inference_config,
        num_blocks=len(pipe.transformer.transformer_blocks),
        num_train_timesteps=pipe.scheduler.config.num_train_timesteps,
    )
    split_dir = cache_dir_for(config["output_root"], cache_config["split"])

    run_split(
        config,
        split_dir,
        cache_config,
        lambda todo: encode_videos_inverse(
            todo, split_dir, cache_config, pipe, config, prompt_embeds
        ),
    )


# ---------------------------------------------------------------------------


MODES = {
    "fw_noised": cache_split,
    "inv_noised": cache_inverse_split,
}


def main():
    with open("args.yaml", "r") as f:
        config_all = yaml.safe_load(f)["cache_data"]
        mode = config_all["mode"]

    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}, got {mode!r}.")

    MODES[mode](config_all[mode])

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
