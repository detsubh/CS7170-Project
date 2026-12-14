#!/usr/bin/env python3

"""
Encode IntPhys2 videos once with the V-JEPA (v1) encoder and cache the pooled
outputs of the chosen blocks with each video's label, condition, and scene,
for linear probing. V-JEPA counterpart of models/DiTs/cache_data.py (fw_noised);
the cache format is defined in data.py (codebase root), which reads it back.

V-JEPA has no diffusion timestep or noise seed, so every activation is
stored on a single placeholder timestep and seed (both 0), keyed
activation_key(0, layer, 0). That keeps the (timesteps, layers, seeds) layout
data.py and gaussian_probe.py expect, so both run unchanged (see probe.py).
No VAE latents are stored, so data.py's feature="latents" is unavailable.

Raw metadata handling, the label mapping, resume, .tmp-then-rename saves,
cache_config.json checks, and metadata.csv-written-last all match
cache_data.py.

Settings are in the config inside main(); model settings (jepa_repo,
checkpoint_path, arch, num_frames, resolution, resize_mode, dtype) come
from model_args.yaml. Same as models/vjepa2/cache_features.py apart from
the model loading and the cache_config fields.

    python cache_features.py
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from get_activations import collect_activations
from utils import LOGGER, get_encoder_blocks, load_model, load_model_config
from video_processing import check_input_shape, load_video_tensor, preprocess_video

# data.py lives at the codebase root. Appended so this directory's modules
# (utils, ...) keep priority.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from data import (  # noqa: E402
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

# Placeholder timestep and seed: the encoder has neither.
NO_TIMESTEP = 0
NO_SEED = 0


def type_to_label(video_type: str) -> int:
    """Map a type value such as 1_Possible or 2_Impossible to 1 or 0."""
    outcome = video_type.split("_", 1)[-1].strip().lower()

    if outcome not in LABELS:
        raise ValueError(f"Unknown video type: {video_type!r}")

    return LABELS[outcome]


def load_raw_metadata(
    data_root: Union[str, Path],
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
    video is a float32 (frames, 3, resolution, resolution) tensor,
    ImageNet-normalized.
    """

    def __init__(
        self,
        video_paths,
        num_frames: int,
        resolution: int,
        resize_mode: str,
    ):
        self.video_paths = list(video_paths)
        self.num_frames = num_frames
        self.resolution = resolution
        self.resize_mode = resize_mode

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        video = preprocess_video(
            load_video_tensor(self.video_paths[index], num_frames=self.num_frames),
            resolution=self.resolution,
            resize_mode=self.resize_mode,
        )[0]

        return video, index


def pool_activation(
    activation: torch.Tensor,
    token_grid: Tuple[int, int, int],
    pooling: str,
) -> torch.Tensor:
    """
    Pool (batch, tokens, dim) block outputs: mean -> (batch, dim), time ->
    (batch, frames / tubelet, dim), none -> unchanged. Tokens are ordered
    (frames, rows, cols) as in token_grid. Same as pool_activation in cache_data.py.
    """
    if pooling == "none":
        return activation.half()

    # Average in float32, store in fp16.
    activation = activation.float()

    if pooling == "mean":
        pooled = activation.mean(dim=1)
    else:
        pooled = activation.unflatten(1, (token_grid[0], -1)).mean(dim=2)

    return pooled.half()


def build_cache_config(config: Dict[str, Any], model_config) -> Dict[str, Any]:
    """Settings that define the cache contents; written to cache_config.json."""
    if not config.get("layers"):
        raise ValueError("layers must list at least one encoder block.")

    if config["pooling"] not in POOLINGS:
        raise ValueError(
            f"pooling must be one of {POOLINGS}, got {config['pooling']!r}."
        )

    check_input_shape(model_config.num_frames, model_config.resolution)

    return {
        "split": config["split"],
        "model": "vjepa1",
        "checkpoint_path": model_config.checkpoint_path,
        "arch": model_config.arch,
        "checkpoint_key": model_config.checkpoint_key,
        "num_frames": model_config.num_frames,
        "height": model_config.resolution,
        "width": model_config.resolution,
        "resize_mode": model_config.resize_mode,
        "model_dtype": model_config.dtype,
        "dtype": "float16",
        # data.py reads activations only from caches with this set.
        "store_activations": True,
        "timesteps": [NO_TIMESTEP],
        "layers": sorted({int(layer) for layer in config["layers"]}),
        "seeds": [NO_SEED],
        "prompt": None,
        "pooling": config["pooling"],
    }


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
    model_config,
    config: Dict[str, Any],
):
    """Encode every video in todo and save one cache file per video."""
    model, _, _ = load_model(model_config)
    blocks = get_encoder_blocks(model)

    LOGGER.info(
        "Tapping %d of %d encoder blocks: %s | %s pooling",
        len(cache_config["layers"]),
        len(blocks),
        ", ".join(f"blocks.{layer}" for layer in cache_config["layers"]),
        cache_config["pooling"],
    )

    loader = DataLoader(
        RawVideoDataset(
            todo["video_path"],
            num_frames=cache_config["num_frames"],
            resolution=cache_config["height"],
            resize_mode=cache_config["resize_mode"],
        ),
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        shuffle=False,
    )

    for video, indices in tqdm(loader, desc=f"Caching {config['split']}"):
        result = collect_activations(model, video, cache_config["layers"])

        activations = {
            activation_key(NO_TIMESTEP, layer, NO_SEED): pool_activation(
                result.activations[layer], result.token_grid, cache_config["pooling"]
            )
            for layer in cache_config["layers"]
        }

        for i, index in enumerate(indices.tolist()):
            row = todo.iloc[index]
            path = split_dir / row["cache_file"]
            # Written under a temporary name and renamed once complete, so an
            # interrupted save never leaves a .pt that a resume would skip.
            tmp_path = path.with_name(path.name + TMP_SUFFIX)

            # clone() so each file stores only its own slice of the batch.
            torch.save(
                {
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
    model_config = load_model_config(config["model_config"])
    cache_config = build_cache_config(config, model_config)

    split_dir = cache_dir_for(config["cache_root"], config["split"])
    prepare_cache_dir(split_dir, cache_config, config["overwrite"])

    # Leftovers of saves interrupted in an earlier run; their videos have no
    # .pt yet, so they are encoded again below.
    for tmp_path in (split_dir / VIDEOS_DIR).glob(f"*{TMP_SUFFIX}"):
        tmp_path.unlink()

    df = load_raw_metadata(config["data_root"], config["split"])
    is_cached = df["cache_file"].map(lambda path: (split_dir / path).is_file())
    todo = df if config["overwrite"] else df[~is_cached].reset_index(drop=True)

    LOGGER.info(
        "%s: %d videos | %d already cached, skipped | %d left to encode | "
        "cache at %s",
        config["split"],
        len(df),
        len(df) - len(todo),
        len(todo),
        split_dir,
    )

    if len(todo):
        encode_videos(todo, split_dir, cache_config, model_config, config)

    # Written last: data.py treats a split without it as incomplete.
    metadata_path = split_dir / METADATA_FILE
    tmp_path = metadata_path.with_name(metadata_path.name + TMP_SUFFIX)
    df[METADATA_COLUMNS].to_csv(tmp_path, index=False)
    tmp_path.replace(metadata_path)
    LOGGER.info("Saved metadata to: %s", metadata_path)


def main():
    config = dict(
        # IntPhys2 directory holding Main/ and Debug/.
        data_root=r"/scratch/de.t/7170/phys2/",
        # Main or Debug (HeldOut has no labels).
        split="Main",
        # Cache written to <cache_root>/<split>; data.py reads it. Keep it
        # separate from the CogVideoX and V-JEPA 2 caches.
        cache_root=r"/scratch/de.t/7170/cached_data_vjepa1/",
        # jepa_repo, checkpoint_path, arch, num_frames, resolution,
        # resize_mode, and dtype.
        model_config=str(Path(__file__).with_name("model_args.yaml")),
        batch_size=2,
        # DataLoader workers that decode and preprocess videos.
        num_workers=2,
        # Re-encode every video and replace cache_config.json.
        overwrite=False,
        # Encoder block indices. ViT-L has 24 (0-23), ViT-H 32 (0-31).
        # 8 and 14 sit at the same relative depth as CogVideoX's 10 and 18
        # of 30. One pass records all of them, so a sweep is cheap.
        layers=list(range(24)),
        # mean: (hidden,), time: (frames / 2, hidden), none: (tokens, hidden).
        # time (8 temporal slices at 16 frames) serves both report pooling
        # variants: gaussian_probe.py averages the slices (feature_pooling
        # "mean", identical to mean pooling) or chunks them ("chunks").
        pooling="time",
    )

    cache_split(config)

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
