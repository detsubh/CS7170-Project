#!/usr/bin/env python3

"""
Encode IntPhys2 videos once with the CogVideoX VAE and cache the fp16
latents with their label, condition, and scene, for linear probing. The
cache format is defined in data.py (codebase root), which reads it back.

With store_activations, each video's latents are also noised to every
timesteps value with every seeds value and passed through the Transformer,
and the outputs of layers are pooled (pooling) and cached: one activation
per (timestep, layer, seed), i.e. #timesteps x #layers x #seeds per video.
The noise generator is reset per video, timestep, and seed, so all videos
share the same draw for a seed regardless of batch size or order.

Raw metadata columns used: SceneIndex (scene; 0_1 and 0_2 are generations
of scene 0), file_name (video path relative to the split directory),
condition, and type ({1,2}_Possible -> 1, {1,2}_Impossible -> 0).

Already-cached videos are skipped, so an interrupted run can resume. Each
cache file is written under a .tmp name and renamed when complete, so a
save cut off mid-write is redone on resume. The settings are written to
cache_config.json up front and must match on a resume (set overwrite to
rebuild). metadata.csv is written last.

Settings are in the config inside main(); model settings (model_path,
num_frames, height, width) come from inference_args.yaml.

    python cache_latents.py
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from diffusion import add_noise, encode_text, encode_video
from get_activations import collect_latent_activations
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
    METADATA_COLUMNS,
    METADATA_FILE,
    POOLINGS,
    VIDEOS_DIR,
    activation_key,
    cache_dir_for,
    video_cache_file,
)



RAW_COLUMNS = ["name", "SceneIndex", "file_name", "condition", "type"]

LABELS = {"possible": 1, "impossible": 0}

# Files are written as <name>.tmp and renamed when complete.
TMP_SUFFIX = ".tmp"


def type_to_label(video_type: str) -> int:
    """Map a type value such as 1_Possible or 2_Impossible to 1 or 0."""
    outcome = video_type.split("_", 1)[-1].strip().lower()

    if outcome not in LABELS:
        raise ValueError(f"Unknown video type: {video_type!r}")

    return LABELS[outcome]


def load_raw_metadata(
    data_root: Union[str, Path] = None,
    split: str = "Main",
) -> pd.DataFrame:
    """
    Read <data_root>/<split>/metadata.csv and add the label, base scene,
    full video path, and cache file of every row.
    """
    split_dir = Path(data_root) / split
    df = pd.read_csv(split_dir / "metadata.csv", dtype=str)[RAW_COLUMNS]

    df["label"] = df["type"].map(type_to_label)
    # 0_1, 0_2 are regenerations of scene 0.
    df["scene"] = df["SceneIndex"].str.split("_").str[0]
    df["video_path"] = [str(split_dir / name) for name in df["file_name"]]
    df["cache_file"] = df["name"].map(video_cache_file)

    missing = [path for path in df["video_path"] if not Path(path).is_file()]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} videos listed in {split_dir / 'metadata.csv'} "
            f"are missing, e.g. {missing[0]}"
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
        "split": config["split"],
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
                "Use another cache_root or set overwrite=True to rebuild."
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
    pipe, device, _ = load_config_pipeline(inference_config)

    prompt_embeds: Optional[torch.Tensor] = None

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
            prompt_embeds = encode_text(
                pipe,
                cache_config["prompt"],
                batch_size=config["batch_size"],
                device=pipe._execution_device,
                dtype=pipe.transformer.dtype,
            )

    loader = DataLoader(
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

    for video, indices in tqdm(loader, desc=f"Caching {config['split']}"):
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
            path = split_dir / row["cache_file"]
            # Written under a temporary name and renamed once complete, so an
            # interrupted save never leaves a .pt that a resume would skip.
            tmp_path = path.with_name(path.name + TMP_SUFFIX)

            # clone() so each file stores only its own slice of the batch.
            torch.save(
                {
                    "latents": latents[i].clone(),
                    "activations": {
                        key: value[i].clone() for key, value in activations.items()
                    },
                    "label": int(row["label"]),
                    "condition": row["condition"],
                    "scene": row["scene"],
                    "SceneIndex": row["SceneIndex"],
                    "file_name": row["file_name"],
                },
                tmp_path,
            )
            tmp_path.replace(path)


def cache_split(config: Dict[str, Any]):
    """Cache every not-yet-cached video of one split, then write the index."""
    inference_config = load_inference_config(config["inference_config"])
    cache_config = build_cache_config(config, inference_config)

    split_dir = cache_dir_for(config["cache_root"], config["split"])
    prepare_cache_dir(split_dir, cache_config, config["overwrite"])

    # Leftovers of saves interrupted in an earlier run; their videos have no
    # .pt yet, so they are encoded again below.
    for tmp_path in (split_dir / VIDEOS_DIR).glob(f"*{TMP_SUFFIX}"):
        tmp_path.unlink()

    df = load_raw_metadata(config["data_root"], config["split"])
    is_cached = df["cache_file"].map(lambda path: (split_dir / path).is_file())
    todo = df if config["overwrite"] else df[~is_cached].reset_index(drop=True)

    num_cached = int(is_cached.sum())

    LOGGER.info(
        "%s: %d videos | %d already cached, skipped | %d left to encode | "
        "cache at %s",
        config["split"],
        len(df),
        len(df) - len(todo),
        len(todo),
        split_dir,
    )

    if config["overwrite"] and num_cached:
        LOGGER.info("overwrite=True: re-encoding %d cached videos.", num_cached)

    if len(todo):
        encode_videos(todo, split_dir, cache_config, inference_config, config)

    # Written last: data.py treats a split without it as incomplete.
    metadata_path = split_dir / METADATA_FILE
    tmp_path = metadata_path.with_name(metadata_path.name + TMP_SUFFIX)
    df[METADATA_COLUMNS].to_csv(tmp_path, index=False)
    tmp_path.replace(metadata_path)
    LOGGER.info("Saved metadata to: %s", split_dir / METADATA_FILE)


def main():
    config = dict(
        # IntPhys2 directory holding Main/ and Debug/.
        data_root=r"/scratch/de.t/7170/phys2/",
        # Main or Debug (HeldOut has no labels).
        split="Main",
        # Cache written to <cache_root>/<split>; data.py reads it.
        cache_root=r"/scratch/de.t/7170/cached_data/",
        # Model, num_frames, height, and width settings.
        inference_config=str(Path(__file__).with_name("inference_args.yaml")),
        batch_size=2,
        # DataLoader workers that decode and preprocess videos.
        num_workers=1,
        # Re-encode every video and replace cache_config.json.
        overwrite=False,
        # Also cache pooled Transformer activations. The settings below are
        # used only when this is True.
        store_activations=True,
        # Noise timesteps in [0, 1000).
        timesteps=[300, 800],
        # Transformer block indices.
        layers=[10, 18],
        # Seeds the added noise; every video gets multiple seeds.
        seeds=[0, 1, 2, 3],
        # Text conditioning; "" uses the unconditional embedding.
        prompt="",
        # mean: (1920,), time: (latent_frames, 1920), none: (tokens, 1920).
        pooling="mean",
    )

    cache_split(config)

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
