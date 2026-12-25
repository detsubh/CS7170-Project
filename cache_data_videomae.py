#!/usr/bin/env python3

"""
Cache pooled VideoMAEv2 encoder activations of videos for linear probing
(read back by probe.py; cache layout as in data.py, codebase root). Adapted
from models/DiTs/cache_data.py without noising: each clean video goes once
through the encoder. Settings: cache_data section of args.yaml; model,
frames, resolution, and resize_mode from its model section.

Every selected block's output (layers may be "all") is pooled on the GPU
with every activation_pooling:
    mean          -> (768,): mean over all tokens.
    spatial_mean  -> (temporal tokens / stride, 768): each chunk of
                     spatial_pooling_stride temporal tokens averaged over its
                     tokens and space; (3, 768) for the default 24 x 10 x 15
                     grid and stride 8. The first video frame is already
                     dropped (model.drop_first_frame) and the 24 temporal
                     tokens map 2:1 onto CogVideoX latent frames 1-12, so the
                     chunks cover the same frames as the DiT spatial_mean.
Keys: layer<l>_<pooling>. Output: <output_root>/VideoMAEv2/<split>.

cache_data.dataset selects the videos:
    phys2       IntPhys2, <data_root>/<split>/metadata.csv (split defaults
                to Main) -> <output dir>/<split>. Metadata columns used:
                SceneIndex, file_name, condition, type ({1,2}_Possible -> 1,
                {1,2}_Impossible -> 0).
    physion_pp  Physion++ from preprocess_physion.py:
                <data_root>/{readout_data,test_data}/<category>/videos/*.mp4.
                Each video is trimmed to the frames before
                start_frame_for_prediction, then num_frames are sampled
                uniformly. Both splits are cached in one pass into
                <output dir>/readout_data and <output dir>/test_data, with a
                metadata.csv mapping onto the IntPhys2 columns.

Interrupted runs resume, skipping videos already cached.

    python cache_data.py
"""

import json
import os
import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from models.videomae.get_activations import collect_activations
from models.videomae.utils import (
    DEFAULT_CONFIG_PATH,
    LOGGER,
    MODEL_NAME,
    encoder_frames,
    get_encoder_blocks,
    load_model,
    load_model_config,
    load_yaml,
    resolve_layers,
)
from models.videomae.video_processing import (
    PATCH_SIZE,
    TUBELET_SIZE,
    check_input_shape,
    load_and_preprocess,
)

# data.py lives at the codebase root. Appended so this directory's modules
# (utils, ...) keep priority.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from data import (  # noqa: E402
    CONFIG_FILE,
    METADATA_COLUMNS,
    METADATA_FILE,
    VIDEOS_DIR,
    cache_dir_for,
    video_cache_file,
)


RAW_COLUMNS = ["name", "SceneIndex", "file_name", "condition", "type"]

LABELS = {"possible": 1, "impossible": 0}

# Files are written as <name>.tmp and renamed when complete.
TMP_SUFFIX = ".tmp"

DEFAULT_SPLIT = "Main"

# Datasets (cache_data.dataset in args.yaml). Physion++ is cached from both
# preprocessed splits jointly, each into its own split directory.
PHYS2 = "phys2"
PHYSION_PP = "physion_pp"
DATASETS = (PHYS2, PHYSION_PP)
DEFAULT_DATASET = PHYS2
PHYSION_SPLITS = ("readout_data", "test_data")

# metadata.csv columns written after METADATA_COLUMNS (data.py ignores them).
EXTRA_COLUMNS = {
    PHYS2: [],
    PHYSION_PP: ["start_frame_for_prediction", "scenario_subfolder", "copy", "pair_id"],
}

# cache_config.json frame_sampling: frames the num_frames are sampled from.
FRAME_SAMPLING = {
    PHYS2: "whole_video",
    PHYSION_PP: "until_start_frame_for_prediction",
}

# Files under a split directory that count as videos.
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

ACTIVATION_POOLINGS = ("mean", "spatial_mean")
DEFAULT_SPATIAL_POOLING_STRIDE = 8


def activation_key(layer: int, pooling: str) -> str:
    """Key of one (layer, pooling) activation in a cached video's dict."""
    return f"layer{int(layer)}_{pooling}"


def split_of(config: Dict[str, Any]) -> str:
    return config.get("split") or DEFAULT_SPLIT


def type_to_label(video_type: str) -> int:
    """Map a type value such as 1_Possible or 2_Impossible to 1 or 0."""
    outcome = video_type.split("_", 1)[-1].strip().lower()

    if outcome not in LABELS:
        raise ValueError(f"Unknown video type: {video_type!r}")

    return LABELS[outcome]


def dataset_of(config: Dict[str, Any]) -> str:
    """The dataset to cache (cache_data.dataset in args.yaml)."""
    dataset = str(config.get("dataset") or DEFAULT_DATASET).strip().lower()

    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}.")

    return dataset


# ---------------------------------------------------------------------------
# Dataset metadata
# ---------------------------------------------------------------------------


def check_videos_listed(
    df: pd.DataFrame,
    search_dir: Path,
    metadata_path: Path,
) -> pd.DataFrame:
    """
    Every video file under search_dir (any depth, VIDEO_EXTENSIONS) must be
    listed in df (by video_path), else ValueError. Rows whose video is not
    on disk are dropped (logged), so only the videos present are cached.
    """
    # Normalized so "a/./b.mp4" and "a/b.mp4" compare equal.
    listed = {os.path.normpath(path) for path in df["video_path"]}
    on_disk = {
        os.path.normpath(str(path))
        for path in search_dir.rglob("*")
        if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file()
    }

    unlisted = sorted(on_disk - listed)

    if unlisted:
        raise ValueError(
            f"{len(unlisted)} videos in {search_dir} are not listed in "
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
            search_dir,
            df.loc[~is_present, "video_path"].iloc[0],
        )
        df = df[is_present].reset_index(drop=True)

    if df.empty:
        raise FileNotFoundError(
            f"None of the videos listed in {metadata_path} are in {search_dir}."
        )

    return df


def load_raw_metadata(
    data_root: Union[str, Path],
    split: str = DEFAULT_SPLIT,
) -> pd.DataFrame:
    """
    IntPhys2: read <data_root>/<split>/metadata.csv and add the label, base
    scene, full video path, cache file, and end_frame (None: whole video) of
    every row. Videos are checked with check_videos_listed.
    """
    split_dir = Path(data_root) / split
    metadata_path = split_dir / "metadata.csv"
    df = pd.read_csv(metadata_path, dtype=str)[RAW_COLUMNS]

    df["label"] = df["type"].map(type_to_label)
    # 0_1, 0_2 are regenerations of scene 0.
    df["scene"] = df["SceneIndex"].str.split("_").str[0]
    df["video_path"] = [str(split_dir / name) for name in df["file_name"]]
    df["cache_file"] = df["name"].map(video_cache_file)
    df["end_frame"] = None

    return check_videos_listed(df, split_dir, metadata_path)


def load_physion_metadata(
    data_root: Union[str, Path],
    split: str,
) -> pd.DataFrame:
    """
    Physion++ (output of preprocess_physion.py): read every
    <data_root>/<split>/<category>/metadata.csv and map it onto
    METADATA_COLUMNS (name = video_name, file_name =
    <category>/videos/<video_name>.mp4, condition = category, SceneIndex =
    scene = scenario_subfolder, type = readout/test, label), plus the
    physion_pp EXTRA_COLUMNS, video_path, cache_file, and end_frame =
    start_frame_for_prediction (frames before it are observable; empty, for
    a scenario without a curtain, means the whole video).

    A category folder without metadata.csv is incomplete (preprocess_physion
    writes it last) and skipped with a warning. Videos are checked per
    category with check_videos_listed.
    """
    split_dir = Path(data_root) / split
    category_dirs = sorted(path for path in split_dir.iterdir() if path.is_dir())
    frames = []

    for category_dir in category_dirs:
        metadata_path = category_dir / "metadata.csv"

        if not metadata_path.is_file():
            LOGGER.warning(
                "Skipping %s: no metadata.csv (incomplete preprocessing).",
                category_dir,
            )
            continue

        raw = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
        category = category_dir.name

        df = pd.DataFrame(
            {
                "name": raw["video_name"],
                "SceneIndex": raw["scenario_subfolder"],
                "scene": raw["scenario_subfolder"],
                "file_name": [
                    f"{category}/{VIDEOS_DIR}/{name}.mp4" for name in raw["video_name"]
                ],
                "condition": category,
                "type": split.split("_", 1)[0],
                "label": raw["label"].astype(int),
                "start_frame_for_prediction": raw["start_frame_for_prediction"],
                "scenario_subfolder": raw["scenario_subfolder"],
                "copy": raw["copy"] if "copy" in raw else "",
                "pair_id": raw["pair_id"] if "pair_id" in raw else "",
            }
        )
        df["video_path"] = [str(split_dir / name) for name in df["file_name"]]
        df["cache_file"] = df["name"].map(video_cache_file)
        df["end_frame"] = [
            int(value) if str(value).strip() else None
            for value in df["start_frame_for_prediction"]
        ]

        frames.append(
            check_videos_listed(df, category_dir / VIDEOS_DIR, metadata_path)
        )

    if not frames:
        raise FileNotFoundError(f"No preprocessed Physion++ categories in {split_dir}.")

    df = pd.concat(frames, ignore_index=True)
    duplicated = df["name"][df["name"].duplicated()].unique()

    if len(duplicated):
        raise ValueError(
            f"{len(duplicated)} video names repeat in {split_dir}, e.g. "
            f"{duplicated[0]}; cache files are named after them."
        )

    whole = int(df["end_frame"].isna().sum())

    if whole:
        LOGGER.warning(
            "%s: %d videos have no start_frame_for_prediction; using the whole "
            "video for them.",
            split,
            whole,
        )

    return df


def load_dataset_splits(config: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """
    {split name: videos to cache} for the configured dataset. Every frame has
    METADATA_COLUMNS, the dataset's EXTRA_COLUMNS, video_path, cache_file,
    and end_frame (None: whole video).
    """
    dataset = dataset_of(config)

    if dataset == PHYSION_PP:
        return {
            split: load_physion_metadata(config["data_root"], split)
            for split in PHYSION_SPLITS
        }

    split = split_of(config)
    return {split: load_raw_metadata(config["data_root"], split)}


class RawVideoDataset(Dataset):
    """
    (video, index) pairs, decoded and preprocessed in DataLoader workers.
    video is a float32 (encoder frames, 3, height, width) tensor,
    ImageNet-normalized, preprocessed with model_config's settings. With an
    end_frame, only the frames before it are sampled from.
    """

    def __init__(
        self,
        video_paths,
        model_config,
        end_frames: Optional[Sequence[Optional[int]]] = None,
    ):
        self.video_paths = list(video_paths)
        self.end_frames = (
            list(end_frames) if end_frames is not None else [None] * len(self.video_paths)
        )
        self.model_config = model_config

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        end_frame = self.end_frames[index]

        video = load_and_preprocess(
            self.video_paths[index],
            self.model_config,
            end_frame=None if pd.isna(end_frame) else int(end_frame),
        )[0]

        return video, index


# ---------------------------------------------------------------------------
# Cache settings and pooling
# ---------------------------------------------------------------------------


def expected_token_grid(model_config) -> Tuple[int, int, int]:
    """The encoder's token grid for model_config's input shape."""
    return (
        encoder_frames(model_config) // TUBELET_SIZE,
        model_config.height // PATCH_SIZE,
        model_config.width // PATCH_SIZE,
    )


def build_cache_config(
    config: Dict[str, Any], model_config, num_blocks: int
) -> Dict[str, Any]:
    """Settings that define the cache; written to cache_config.json (plus split)."""
    check_input_shape(
        encoder_frames(model_config), model_config.height, model_config.width
    )

    poolings = config.get("activation_pooling") or list(ACTIVATION_POOLINGS)

    if isinstance(poolings, str):
        poolings = [poolings]

    # Deduplicated, in the given order.
    poolings = list(dict.fromkeys(poolings))
    unknown = [pooling for pooling in poolings if pooling not in ACTIVATION_POOLINGS]

    if not poolings or unknown:
        raise ValueError(
            f"activation_pooling must be a non-empty subset of "
            f"{ACTIVATION_POOLINGS}, got {config.get('activation_pooling')!r}."
        )

    stride = int(config.get("spatial_pooling_stride", DEFAULT_SPATIAL_POOLING_STRIDE))
    token_grid = expected_token_grid(model_config)

    if stride < 1:
        raise ValueError(f"spatial_pooling_stride must be >= 1, got {stride}.")

    if "spatial_mean" in poolings and token_grid[0] % stride:
        raise ValueError(
            f"spatial_mean needs the {token_grid[0]} temporal tokens to be "
            f"divisible by spatial_pooling_stride = {stride}."
        )

    dataset = dataset_of(config)

    return {
        "dataset": dataset,
        "frame_sampling": FRAME_SAMPLING[dataset],
        "model": MODEL_NAME,
        "checkpoint_path": model_config.checkpoint_path,
        "arch": model_config.arch,
        # Frames sampled per video; the encoder sees encoder_frames of them.
        "num_frames": model_config.num_frames,
        "drop_first_frame": model_config.drop_first_frame,
        "encoder_frames": encoder_frames(model_config),
        "height": model_config.height,
        "width": model_config.width,
        "resize_mode": model_config.resize_mode,
        "model_dtype": model_config.dtype,
        "dtype": "float16",
        "token_grid": list(token_grid),
        "layers": resolve_layers(config.get("layers", "all"), num_blocks),
        "activation_pooling": poolings,
        "spatial_pooling_stride": stride,
    }


def pool_activation(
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
        spatial_mean  -> (batch, frames / stride, dim): each chunk of stride
                         temporal tokens averaged over its tokens and space.
    """
    frames = token_grid[0]

    if activation.shape[1] != frames * token_grid[1] * token_grid[2]:
        raise ValueError(
            f"Expected {token_grid} = {frames * token_grid[1] * token_grid[2]} "
            f"tokens, got activation shape {tuple(activation.shape)}."
        )

    activation = activation.float()
    pooled = {}

    for pooling in poolings:
        if pooling == "mean":
            pooled[pooling] = activation.mean(dim=1)
        elif pooling == "spatial_mean":
            if frames % stride:
                raise ValueError(
                    f"spatial_mean needs the {frames} temporal tokens to be "
                    f"divisible by spatial_pooling_stride = {stride}."
                )

            # (batch, frames, rows * cols, dim), then
            # (batch, chunks, stride, rows * cols, dim).
            per_frame = activation.unflatten(1, (frames, -1))
            pooled[pooling] = per_frame.unflatten(1, (-1, stride)).mean(dim=(2, 3))
        else:
            raise ValueError(f"Unknown pooling {pooling!r}.")

    return pooled


# ---------------------------------------------------------------------------
# Cache directories and the caching loop
# ---------------------------------------------------------------------------


def output_dir_for(config: Dict[str, Any]) -> Path:
    """<output_root>/VideoMAEv2: the cache root holding one folder per split."""
    return Path(config["output_root"]) / MODEL_NAME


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
                "Use another output_root or set overwrite=True to rebuild."
            )

    (split_dir / VIDEOS_DIR).mkdir(parents=True, exist_ok=True)

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(cache_config, file, indent=2)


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


def pending_videos(
    config: Dict[str, Any],
    cache_config: Dict[str, Any],
    splits: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Prepare every split directory <output_dir>/<split> (cache_config.json
    with the split added, videos/) and return the videos still to encode
    over all splits, with a split column and cache_path (absolute .pt path).
    """
    output_dir = output_dir_for(config)
    todos = []

    for split, df in splits.items():
        split_dir = cache_dir_for(output_dir, split)
        prepare_cache_dir(split_dir, {**cache_config, "split": split}, config["overwrite"])

        # Leftovers of saves interrupted in an earlier run; their videos have
        # no .pt yet, so they are encoded again below.
        for tmp_path in (split_dir / VIDEOS_DIR).glob(f"*{TMP_SUFFIX}"):
            tmp_path.unlink()

        cache_paths = [str(split_dir / cache_file) for cache_file in df["cache_file"]]
        is_cached = pd.Series([Path(path).is_file() for path in cache_paths], index=df.index)
        todo = df.assign(split=split, cache_path=cache_paths)

        if not config["overwrite"]:
            todo = todo[~is_cached]

        LOGGER.info(
            "%s %s: %d videos | %d already cached, skipped | %d left to encode "
            "| cache at %s",
            cache_config["dataset"],
            split,
            len(df),
            len(df) - len(todo),
            len(todo),
            split_dir,
        )

        if config["overwrite"] and is_cached.any():
            LOGGER.info(
                "overwrite=True: re-encoding %d cached %s videos in %s.",
                int(is_cached.sum()),
                split,
                split_dir,
            )

        todos.append(todo)

    return pd.concat(todos, ignore_index=True)


def encode_videos(
    todo: pd.DataFrame,
    model,
    cache_config: Dict[str, Any],
    model_config,
    config: Dict[str, Any],
):
    """
    Encode every video in todo (of any split) once, pool the outputs of all
    configured blocks with every pooling, and save one cache file per video.
    """
    blocks = get_encoder_blocks(model)
    layers = cache_config["layers"]

    LOGGER.info(
        "%s | tapping %d of %d encoder blocks (%s) | pooling %s (stride %d) | "
        "token grid %s",
        MODEL_NAME,
        len(layers),
        len(blocks),
        type(blocks[0]).__name__,
        cache_config["activation_pooling"],
        cache_config["spatial_pooling_stride"],
        tuple(cache_config["token_grid"]),
    )

    loader = DataLoader(
        RawVideoDataset(todo["video_path"], model_config, end_frames=todo["end_frame"]),
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        shuffle=False,
    )
    reduce_fn = partial(
        pool_activation,
        token_grid=tuple(cache_config["token_grid"]),
        poolings=cache_config["activation_pooling"],
        stride=cache_config["spatial_pooling_stride"],
    )
    splits = "+".join(todo["split"].unique())

    for video, indices in tqdm(
        loader, desc=f"{MODEL_NAME} {cache_config['dataset']} {splits}"
    ):
        result = collect_activations(
            model, video, layers, save_dtype=torch.float16, reduce_fn=reduce_fn
        )

        if result.token_grid != tuple(cache_config["token_grid"]):
            raise RuntimeError(
                f"Encoder token grid {result.token_grid} differs from the "
                f"cache's {tuple(cache_config['token_grid'])}."
            )

        activations = {
            activation_key(layer, pooling): value
            for layer in layers
            for pooling, value in result.activations[layer].items()
        }

        for i, index in enumerate(indices.tolist()):
            row = todo.iloc[index]
            # clone() so each file stores only its own slice of the batch.
            save_cache_file(
                Path(row["cache_path"]),
                row,
                {"activations": {key: value[i].clone() for key, value in activations.items()}},
            )


def write_metadata(
    config: Dict[str, Any], dataset: str, splits: Dict[str, pd.DataFrame]
):
    """Write every split's metadata.csv (last: data.py treats a split without it as incomplete)."""
    columns = METADATA_COLUMNS + EXTRA_COLUMNS[dataset]

    for split, df in splits.items():
        metadata_path = cache_dir_for(output_dir_for(config), split) / METADATA_FILE
        tmp_path = metadata_path.with_name(metadata_path.name + TMP_SUFFIX)
        df[columns].to_csv(tmp_path, index=False)
        tmp_path.replace(metadata_path)
        LOGGER.info("Saved metadata to: %s", metadata_path)


def cache_dataset(config: Dict[str, Any], config_path: Union[str, Path] = DEFAULT_CONFIG_PATH):
    """
    Cache the pooled activations of the dataset's splits (IntPhys2: one
    split; Physion++: readout_data and test_data, jointly).
    """
    model_config = load_model_config(str(config_path))

    # Read (and checked) before the model is loaded, so data errors show up
    # early.
    splits = load_dataset_splits(config)

    model, _, _ = load_model(model_config)
    cache_config = build_cache_config(
        config, model_config, len(get_encoder_blocks(model))
    )

    todo = pending_videos(config, cache_config, splits)

    if len(todo):
        encode_videos(todo, model, cache_config, model_config, config)

    write_metadata(config, cache_config["dataset"], splits)


def main():
    config = dict(load_yaml(str(DEFAULT_CONFIG_PATH))["cache_data"])
    config["dataset"] = dataset_of(config)
    config.setdefault("batch_size", 1)
    config.setdefault("num_workers", 0)
    config["overwrite"] = bool(config.get("overwrite", False))

    LOGGER.info(
        "Caching %s with %s into %s.",
        config["dataset"],
        MODEL_NAME,
        output_dir_for(config),
    )

    cache_dataset(config)

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
