#!/usr/bin/env python3

"""
IntPhys2 data loading for linear probes, from the cache written by
cache_latents.py. Raw videos are never read here.

Cache layout (this module owns the format; cache_latents.py imports it):

    <cache_root>/<split>/
        cache_config.json   encoding settings: num_frames, height, width,
                            model (CogVideoX-2b or Video-repa-2b), model_path
                            (+ transformer_path, transformer_subfolder for
                            Video-repa-2b), dtype, store_activations,
                            timesteps, layers, seeds, prompt, pooling
        metadata.csv        one row per cached video: name, SceneIndex,
                            scene, file_name, condition, type, label,
                            cache_file
        videos/<name>.pt    dict with
                                latents: fp16 (13, 16, 60, 90) VAE latents
                                activations: {activation_key(t, layer, seed):
                                              fp16}, one per combination of
                                              timesteps x layers x seeds
                                label, condition, scene, SceneIndex, file_name

Activation shapes depend on pooling: mean -> (1920,), time -> (latent
frames, 1920), none -> (tokens, 1920).

Activations are read with any combination of timesteps, layers, and seeds
(see CachedIntPhys2Dataset), stacked as (timesteps, layers, seeds, *shape).
Like indexing, None selects every cached value, a list selects those values
in order, and a single int selects one value and drops that dimension.

Activation caches of cache_data.py (modes fw_noised and inv_noised) use the
same layout under <output_root>/<model>_<mode>/<split>/ (e.g.
CogVideoX-2b_fw_noised/Main). cache_config.json has split, num_frames,
height, width, model, model_path (+ transformer_path,
transformer_subfolder), dtype, layers, prompt, activation_pooling,
spatial_pooling_stride, and noising:
    "forward"   gaussian_seed, noise_timesteps
    "inverse"   method, inversion_steps, ife_initial_estimate, grid,
                noise_level_steps, step_timesteps
Their videos/<name>.pt hold no latents, only
    activations: {forward_activation_key(t, layer, pooling) or
                  inverse_activation_key(step, layer, pooling): fp16}, one
                 per combination of noise levels x layers x
                 activation_pooling
    label, condition, scene, SceneIndex, file_name
cache_config.json also records dataset (phys2 or physion_pp) and
frame_sampling (whole_video, or until_start_frame_for_prediction).
Physion++ caches have two split dirs, readout_data and test_data (train
the probe on readout, evaluate on test, instead of split_by_scene); their
metadata.csv uses the same columns (name = video_name, condition =
category, SceneIndex = scene = scenario_subfolder, type = readout/test)
followed by start_frame_for_prediction, scenario_subfolder, copy, and
pair_id, which load_cache_metadata ignores.
For inverse noising, step k is the k-th network call of the inversion, made
at timestep label step_timesteps[k] (= grid[k + 1]). Shapes: mean ->
(1920,), spatial_mean -> ((latent_frames - 1) / spatial_pooling_stride,
1920), e.g. (3, 1920). One combination is read with
CachedNoisedActivationDataset.

metadata.csv is written last, so a cache without it is incomplete. label is
1 for possible and 0 for impossible. scene is the base SceneIndex (0, 0_1
and 0_2 are generations of scene 0) and drives the train/test split.

    python data.py --cache_root <cache dir> --feature latents
    python data.py --cache_root <cache dir> --feature activations \
        --timesteps 300 --layers 10 18 --seeds 0 1
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


CACHE_ROOT = Path(__file__).resolve().parent / "cache" / "intphys2"

CONFIG_FILE = "cache_config.json"
METADATA_FILE = "metadata.csv"
VIDEOS_DIR = "videos"

METADATA_COLUMNS = [
    "name",
    "SceneIndex",
    "scene",
    "file_name",
    "condition",
    "type",
    "label",
    "cache_file",
]

POOLINGS = ("mean", "time", "none")

# Poolings of cache_data.py's activation caches (fw_noised and inv_noised).
ACTIVATION_POOLINGS = ("mean", "spatial_mean")
INVERSE_POOLINGS = ACTIVATION_POOLINGS

FEATURES = ("latents", "activations")

# One int (drops the dimension), a list of ints, or None (all cached values).
Selection = Optional[Union[int, Sequence[int]]]


def activation_key(timestep: int, layer: int, seed: int) -> str:
    """Key of one (timestep, layer, seed) activation in a cached video's dict."""
    return f"t{int(timestep)}_layer{int(layer)}_seed{int(seed)}"


def inverse_activation_key(step: int, layer: int, pooling: str) -> str:
    """Key of one (noise level step, layer, pooling) inverse-noising activation."""
    return f"step{int(step)}_layer{int(layer)}_{pooling}"


def forward_activation_key(timestep: int, layer: int, pooling: str) -> str:
    """Key of one (noise timestep, layer, pooling) forward-noising activation."""
    return f"t{int(timestep)}_layer{int(layer)}_{pooling}"


# cache_config.json noising -> (its noise-level list, its key function).
NOISINGS = {
    "forward": ("noise_timesteps", forward_activation_key),
    "inverse": ("noise_level_steps", inverse_activation_key),
}


def cache_dir_for(cache_root: Union[str, Path], split: str) -> Path:
    return Path(cache_root) / split


def video_cache_file(name: str) -> str:
    """Path of a video's cache file relative to its split directory."""
    return f"{VIDEOS_DIR}/{name}.pt"


def load_cache_metadata(
    cache_root: Union[str, Path] = CACHE_ROOT,
    split: str = "Main",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Read a split's metadata.csv and cache_config.json. Adds a cache_path
    column with the absolute path of every video's cache file.
    """
    split_dir = cache_dir_for(cache_root, split)
    metadata_path = split_dir / METADATA_FILE

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"{metadata_path} not found; run cache_latents.py for split "
            f"{split} first (it writes this file last)."
        )

    with open(split_dir / CONFIG_FILE, "r", encoding="utf-8") as file:
        config = json.load(file)

    df = pd.read_csv(metadata_path, dtype=str)[METADATA_COLUMNS]
    df["label"] = df["label"].astype(int)
    df["cache_path"] = [str(split_dir / path) for path in df["cache_file"]]

    missing = [path for path in df["cache_path"] if not Path(path).is_file()]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} cache files listed in {metadata_path} are "
            f"missing, e.g. {missing[0]}"
        )

    return df, config


def split_by_scene(
    df: pd.DataFrame,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split videos into train and test by scene, so all videos of a scene land
    on the same side. Scenes are split per condition so every condition
    appears in both sets.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}.")

    rng = np.random.default_rng(seed)
    test_scenes = set()

    for _, group in df.groupby("condition", sort=True):
        scenes = sorted(group["scene"].unique())
        rng.shuffle(scenes)
        num_test = max(1, round(len(scenes) * test_fraction))
        test_scenes.update(scenes[:num_test])

    is_test = df["scene"].isin(test_scenes)
    train_df = df[~is_test].reset_index(drop=True)
    test_df = df[is_test].reset_index(drop=True)

    overlap = set(train_df["scene"]) & set(test_df["scene"])
    assert not overlap, f"Scenes in both train and test: {sorted(overlap)}"

    return train_df, test_df


def kfold_by_scene(
    df: pd.DataFrame,
    num_folds: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """
    Fold index (0 .. num_folds - 1) of every row of df, positionally, for
    k-fold cross-validation grouped by scene: all videos of a scene share a
    fold. Per condition, its scenes are shuffled with seed and dealt to the
    folds in turn, continuing from the fold the previous condition stopped
    at, so every condition is spread over the folds and folds stay balanced.
    A scene listed under several conditions keeps the fold it got first.
    """
    if num_folds < 2:
        raise ValueError(f"num_folds must be at least 2, got {num_folds}.")

    rng = np.random.default_rng(seed)
    scene_fold: Dict[str, int] = {}
    next_fold = 0

    for _, group in df.groupby("condition", sort=True):
        scenes = [s for s in sorted(group["scene"].unique()) if s not in scene_fold]
        rng.shuffle(scenes)

        for scene in scenes:
            scene_fold[scene] = next_fold
            next_fold = (next_fold + 1) % num_folds

    folds = df["scene"].map(scene_fold).to_numpy(dtype=int)
    empty = [fold for fold in range(num_folds) if not (folds == fold).any()]

    if empty:
        raise ValueError(
            f"Only {len(scene_fold)} scenes for {num_folds} folds: folds "
            f"{empty} are empty."
        )

    return folds


def resolve_selection(
    name: str,
    selection: Selection,
    cached: List[int],
) -> Tuple[List[int], bool]:
    """
    Turn a timesteps/layers/seeds selection into (values, keep_dim). None
    selects every cached value; a single int selects one and drops the dim.
    """
    if selection is None:
        return list(cached), True

    keep_dim = not isinstance(selection, (int, np.integer))
    values = [int(value) for value in (selection if keep_dim else [selection])]

    if not values:
        raise ValueError(f"Select at least one of {name}, or pass None for all.")

    missing = [value for value in values if value not in cached]

    if missing:
        raise ValueError(
            f"{name} {missing} are not in this cache. Cached {name}: {cached}"
        )

    return values, keep_dim


class CachedIntPhys2Dataset(Dataset):
    """
    (feature, label) pairs from the cache; tensors stay fp16. label is 1 for
    possible and 0 for impossible.

    feature="latents" returns the (13, 16, 60, 90) VAE latents.
    feature="activations" stacks the selected activations as (timesteps,
    layers, seeds, *shape), in the order given. Each of timesteps, layers,
    and seeds is None (every cached value), a list (those values), or one
    int (that value, with its dimension dropped). E.g. timesteps=300,
    layers=18, seeds=None gives (num_seeds, 1920) with mean pooling.

    metadata keeps the rows (including condition) in index order, e.g. for
    per-condition probe accuracy.
    """

    def __init__(
        self,
        metadata: pd.DataFrame,
        config: Dict[str, Any],
        feature: str = "latents",
        timesteps: Selection = None,
        layers: Selection = None,
        seeds: Selection = None,
    ):
        if feature not in FEATURES:
            raise ValueError(f"feature must be one of {FEATURES}, got {feature!r}.")

        self.metadata = metadata.reset_index(drop=True)
        self.config = config
        self.feature = feature

        if feature == "latents":
            if (timesteps, layers, seeds) != (None, None, None):
                raise ValueError(
                    "timesteps, layers, and seeds select activations; "
                    "leave them None for latents."
                )
            return

        if not config.get("store_activations"):
            raise ValueError("This cache was built without activations.")

        self.timesteps, keep_timesteps = resolve_selection(
            "timesteps", timesteps, config["timesteps"]
        )
        self.layers, keep_layers = resolve_selection(
            "layers", layers, config["layers"]
        )
        self.seeds, keep_seeds = resolve_selection("seeds", seeds, config["seeds"])

        # Dimensions of the (timesteps, layers, seeds, ...) stack to drop.
        self.dropped_dims = [
            dim
            for dim, keep in enumerate([keep_timesteps, keep_layers, keep_seeds])
            if not keep
        ]

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.metadata.iloc[index]
        cached = torch.load(row["cache_path"], map_location="cpu", weights_only=True)

        if self.feature == "latents":
            feature = cached["latents"]
        else:
            activations = cached["activations"]

            feature = torch.stack(
                [
                    torch.stack(
                        [
                            torch.stack(
                                [
                                    activations[activation_key(timestep, layer, seed)]
                                    for seed in self.seeds
                                ]
                            )
                            for layer in self.layers
                        ]
                    )
                    for timestep in self.timesteps
                ]
            )

            # Highest first, so earlier dims keep their positions.
            for dim in reversed(self.dropped_dims):
                feature = feature.select(dim, 0)

        return feature, torch.tensor(row["label"], dtype=torch.long)


class CachedNoisedActivationDataset(Dataset):
    """
    (activation, label) pairs of one (level, layer, pooling) combination of
    a cache_data.py activation cache; tensors stay fp16. label is 1 for
    possible and 0 for impossible.

    level is the noise level: a noise_timesteps value for a forward-noising
    cache (noising: "forward"), or a noise_level_steps value for an
    inverse-noising one (noising: "inverse"; its timestep label is
    config["step_timesteps"]). layer is a cached block index and pooling
    one of config["activation_pooling"].
    """

    def __init__(
        self,
        metadata: pd.DataFrame,
        config: Dict[str, Any],
        level: int,
        layer: int,
        pooling: str,
    ):
        noising = config.get("noising")

        if noising not in NOISINGS:
            raise ValueError(
                f"Not an activation cache of cache_data.py (noising: {noising!r})."
            )

        levels_key, key_fn = NOISINGS[noising]

        for name, value, cached in [
            (levels_key, int(level), config[levels_key]),
            ("layer", int(layer), config["layers"]),
            ("pooling", pooling, config["activation_pooling"]),
        ]:
            if value not in cached:
                raise ValueError(
                    f"{name} {value!r} is not in this cache. Cached: {cached}"
                )

        self.metadata = metadata.reset_index(drop=True)
        self.config = config
        self.level = int(level)
        self.layer = int(layer)
        self.pooling = pooling
        self.key = key_fn(level, layer, pooling)

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.metadata.iloc[index]
        cached = torch.load(row["cache_path"], map_location="cpu", weights_only=True)

        return (
            cached["activations"][self.key],
            torch.tensor(row["label"], dtype=torch.long),
        )


# Earlier name; level is then a noise_level_steps value.
CachedInverseActivationDataset = CachedNoisedActivationDataset


def make_dataloaders(
    cache_root: Union[str, Path] = CACHE_ROOT,
    split: str = "Main",
    feature: str = "latents",
    timesteps: Selection = None,
    layers: Selection = None,
    seeds: Selection = None,
    test_fraction: float = 0.2,
    seed: int = 0,
    batch_size: int = 32,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """
    Train and test DataLoaders over one cached split, split by scene. seed
    drives the split; seeds selects noise seeds of the activations (see
    CachedIntPhys2Dataset).
    """
    df, config = load_cache_metadata(cache_root, split)
    train_df, test_df = split_by_scene(df, test_fraction=test_fraction, seed=seed)
    selection = dict(timesteps=timesteps, layers=layers, seeds=seeds)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    train_loader = DataLoader(
        CachedIntPhys2Dataset(train_df, config, feature, **selection),
        shuffle=True,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        CachedIntPhys2Dataset(test_df, config, feature, **selection),
        shuffle=False,
        **loader_kwargs,
    )

    return train_loader, test_loader


def main():
    parser = argparse.ArgumentParser(description="Cached IntPhys2 loader smoke test.")
    parser.add_argument("--cache_root", default=str(CACHE_ROOT))
    parser.add_argument("--split", default="Main")
    parser.add_argument("--feature", choices=FEATURES, default="latents")
    # Omitted selects every cached value.
    parser.add_argument("--timesteps", type=int, nargs="+", default=None)
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--test_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    train_loader, test_loader = make_dataloaders(
        cache_root=args.cache_root,
        split=args.split,
        feature=args.feature,
        timesteps=args.timesteps,
        layers=args.layers,
        seeds=args.seeds,
        test_fraction=args.test_fraction,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    dataset = train_loader.dataset
    print(f"cache config: {dataset.config}")

    if args.feature == "activations":
        print(
            f"selected timesteps {dataset.timesteps}, layers {dataset.layers}, "
            f"seeds {dataset.seeds}"
        )

    for name, loader in [("train", train_loader), ("test", test_loader)]:
        df = loader.dataset.metadata
        print(
            f"{name}: {len(df)} videos, {df['scene'].nunique()} scenes, "
            f"labels {df['label'].value_counts().sort_index().to_dict()}, "
            f"conditions {df['condition'].value_counts().sort_index().to_dict()}"
        )

    feature, label = next(iter(train_loader))
    print(
        f"batch {args.feature} {tuple(feature.shape)} {feature.dtype}, "
        f"labels {label.tolist()}"
    )


if __name__ == "__main__":
    main()
