#!/usr/bin/env python3

"""
Cache pooled activations of videos for linear probing, for the model(s)
selected in args.yaml (selected_model: DiT, CogVideoX-2b, Video-repa-2b,
videomae, vjepa1, or a list, cached in turn); read back by probe.py (cache
layout in data.py). Settings: the cache_data section of args.yaml,
deep-merged with the selected model's own cache_data section (config.py).

Every model shares the dataset handling below, the resume logic (videos
whose .pt exists are skipped; files are written under a temporary name),
and the pooling of each tapped block's (batch, tokens, dim) output on the
GPU with every activation_pooling:
    mean          -> (dim,): mean over all tokens.
    spatial_mean  -> (chunks, dim): each chunk of spatial_pooling_stride
                     temporal tokens averaged over its tokens and space.

DiT (CogVideoX-2b, VideoREPA-2b; the DiT models of selected_model x
DiT.cache_data.noise_modes)
    The videos' clean VAE latents are noised, and each noised latent goes
    once through the Transformer. spatial_mean drops the first of the 13
    latent frames: (3, 1920) for stride 4.
    fw_noised
        Forward noising q(x_t | x_0): z_t = sqrt(abar_t) z_0 + sqrt(1 -
        abar_t) eps for every noise_timesteps value t, each z_t passed once
        through the Transformer with label t. eps is one draw per video
        (generator seeded with gaussian_seed, reset per video), shared by all
        timesteps. Keys: t<t>_layer<l>_<pooling>. gaussian_seed may be a
        list: one complete cache per seed,
        <output_root>/<model>_fw_noised/<seed>/<split>, with each video
        VAE-encoded once.
    inv_noised
        DDIM inversion (reconstruct_DiT.py's ife method) on an
        inversion_steps grid from t = 0 to 999. Step k's activations are
        tapped from IFE's own k-th network call, on (z_hat_k, label
        grid[k + 1]); inversion stops after the last requested step. Keys:
        step<k>_layer<l>_<pooling>.
    Output: <output_root>/<model>_<mode>/<split>. With an empty prompt, the
    T5 embedding of "" is read from null_text_embedding_path (default
    <output_root>/null_text_embedding.pt); if missing, it is encoded once and
    saved there, and the Transformer pipeline is loaded without T5. With
    several GPUs (num_gpus, default all visible), one process per GPU loads
    its own model copy and encodes a disjoint round-robin shard.

videomae (VideoMAEv2), vjepa1 (V-JEPA)
    Each clean video goes once through the frozen encoder (settings: the
    model's model section); every tapped block is pooled. No first token is
    dropped: VideoMAEv2's 24 x 10 x 15 grid gives (3, 768) for stride 8
    (its first video frame is dropped before encoding), V-JEPA's 8 x 14 x
    14 grid (2, 1024) for stride 4. Keys: layer<l>_<pooling>. Output:
    <output_root>/VideoMAEv2/<split> or <output_root>/VJEPA1/<split>.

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

    python cache_data.py
"""

import gc
import importlib
import json
import logging
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from config import ARGS_PATH, COGVIDEOX_2B, noise_modes, selected_runs, section
from data import (
    ACTIVATION_POOLINGS,
    CONFIG_FILE,
    METADATA_COLUMNS,
    METADATA_FILE,
    VIDEOS_DIR,
    cache_dir_for,
    encoder_activation_key,
    forward_activation_key,
    inverse_activation_key,
    video_cache_file,
)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

LOGGER = logging.getLogger("cache_data")


class LazyModule:
    """
    A module imported on first attribute access, so the DiT dependencies
    (diffusers, the CogVideoX pipeline) are only needed when a DiT runs.
    """

    def __init__(self, name: str):
        self._name = name
        self._module = None

    def __getattr__(self, attribute: str):
        if self._module is None:
            self._module = importlib.import_module(self._name)

        return getattr(self._module, attribute)


dit_diffusion = LazyModule("models.DiTs.diffusion")
dit_activations = LazyModule("models.DiTs.get_activations")
dit_recon = LazyModule("models.DiTs.reconstruct_DiT")
dit_utils = LazyModule("models.DiTs.utils")
dit_video = LazyModule("models.DiTs.video_processing")
diffusers_torch_utils = LazyModule("diffusers.utils.torch_utils")

# DiT model names come from config.py, without importing the DiT stack.
DEFAULT_DIT_MODEL = COGVIDEOX_2B

DIT = "DiT"

# Encoder families: the package holding their utils, get_activations, and
# video_processing modules.
ENCODER_PACKAGES = {"videomae": "models.videomae", "vjepa1": "models.vjepa1"}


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

INVERSION_METHODS = ("ife",)

# Null-text embedding cache: encode_text's sequence length, the default file
# name, and the pipeline components skipped with and without text.
NULL_TEXT_SEQ_LEN = 226
NULL_TEXT_FILE = "null_text_embedding.pt"
TEXT_COMPONENTS = ("text_encoder", "tokenizer")
TEXT_ONLY_SKIP = ("transformer", "vae")


def split_of(config: Dict[str, Any]) -> str:
    return config.get("split") or DEFAULT_SPLIT


def model_of(config: Dict[str, Any]) -> str:
    """The DiT to cache with (DiT.cache_data.model in args.yaml)."""
    return dit_utils.resolve_model(config.get("model") or DEFAULT_DIT_MODEL)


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
    data_root: Union[str, Path] = None,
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
    scene = scenario_subfolder, type = readout/test, label), plus
    PHYSION_EXTRA_COLUMNS, video_path, cache_file, and end_frame =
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


def load_dit_video(
    video_path: str, end_frame: Optional[int], num_frames: int, height: int, width: int
) -> torch.Tensor:
    """A DiT input video: float32 (3, frames, height, width) in [-1, 1]."""
    return dit_video.preprocess_video(
        dit_video.load_video_tensor(video_path, num_frames=num_frames, end_frame=end_frame),
        height=height,
        width=width,
    )[0]


def load_encoder_video(
    video_path: str, end_frame: Optional[int], load_and_preprocess: Callable, model_config
) -> torch.Tensor:
    """
    An encoder input video: float32 (frames, 3, H, W), ImageNet-normalized,
    preprocessed by the encoder package's load_and_preprocess.
    """
    return load_and_preprocess(video_path, model_config, end_frame=end_frame)[0]


class RawVideoDataset(Dataset):
    """
    (video, index) pairs, decoded and preprocessed in DataLoader workers by
    load_fn(video_path, end_frame) (load_dit_video or load_encoder_video,
    bound with partial). With an end_frame, only the frames before it are
    sampled from.
    """

    def __init__(
        self,
        video_paths,
        load_fn: Callable[[str, Optional[int]], torch.Tensor],
        end_frames: Optional[Sequence[Optional[int]]] = None,
    ):
        self.video_paths = list(video_paths)
        self.end_frames = (
            list(end_frames) if end_frames is not None else [None] * len(self.video_paths)
        )
        self.load_fn = load_fn

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        end_frame = self.end_frames[index]
        video = self.load_fn(
            self.video_paths[index], None if pd.isna(end_frame) else int(end_frame)
        )

        return video, index


def make_video_loader(
    todo: pd.DataFrame,
    load_fn: Callable[[str, Optional[int]], torch.Tensor],
    config: Dict[str, Any],
) -> DataLoader:
    return DataLoader(
        RawVideoDataset(todo["video_path"], load_fn, end_frames=todo["end_frame"]),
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


def load_null_prompt_embeds(
    path: Union[str, Path],
    inference_config,
    model: str = DEFAULT_DIT_MODEL,
) -> torch.Tensor:
    """
    The (1, 226, 4096) T5 embedding of the empty prompt, on the CPU. Read
    from path; if the file is missing, the model's text encoder alone is
    loaded once to encode it, the result is saved to path, and the encoder
    freed. Both models share the CogVideoX-2b T5 encoder.
    """
    path = Path(path)
    expected = {
        "prompt": "",
        "model_path": dit_utils.text_encoder_path(inference_config, model),
        "max_sequence_length": NULL_TEXT_SEQ_LEN,
    }

    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        mismatched = {
            key: (saved.get(key), value)
            for key, value in expected.items()
            if saved.get(key) != value
        }

        # Only the source differs, e.g. THUDM/CogVideoX-2b vs
        # zai-org/CogVideoX-2b (the same T5): use it, but say so.
        source = mismatched.pop("model_path", None)

        if source is not None:
            LOGGER.warning(
                "%s was encoded with the T5 of %s, not %s; using it "
                "(CogVideoX-2b and VideoREPA-2b share one T5 encoder).",
                path,
                *source,
            )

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
    pipe, _, _ = dit_utils.load_config_pipeline(
        inference_config, skip_components=TEXT_ONLY_SKIP, model=model
    )

    with torch.inference_mode():
        prompt_embeds = dit_diffusion.encode_text(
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
) -> Tuple[Optional[torch.Tensor], Tuple[str, ...]]:
    """
    Text conditioning to use before the main pipeline is loaded:
    (prompt_embeds, skip_components) for load_config_pipeline.

    An empty prompt skips the T5 encoder and gives the cached null-text
    embedding (null_text_embedding_path, by default
    <output_root>/null_text_embedding.pt, shared by all models and modes)
    repeated to (batch_size, 226, 4096). A non-empty prompt returns
    (None, ()): the pipeline keeps T5 and encodes it (see
    resolve_prompt_embeds).
    """
    if config.get("prompt"):
        return None, ()

    path = config.get("null_text_embedding_path") or (
        Path(config["output_root"]) / NULL_TEXT_FILE
    )
    prompt_embeds = load_null_prompt_embeds(
        path, inference_config, model=model_of(config)
    )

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
        return dit_diffusion.encode_text(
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
# Cache directory and split runner (both modes)
# ---------------------------------------------------------------------------


# One cache a run writes: its <model>_<mode> directory and the settings that
# go to cache_config.json. fw_noised with a list of seeds writes one per seed.
CacheVariant = Tuple[Path, Dict[str, Any]]


def output_dir_for(config: Dict[str, Any], seed: Optional[int] = None) -> Path:
    """
    <output_root>/<model>_<mode>: one model's cache root for one mode, or
    <output_root>/<model>_<mode>/<seed> for one seed of a multi-seed fw_noised
    run.
    """
    root = Path(config["output_root"]) / f"{model_of(config)}_{config['mode']}"

    if seed is not None:
        root = root / str(int(seed))

    return root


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

        # Caches written before model / dataset selection existed are
        # CogVideoX-2b IntPhys2 caches of whole videos.
        existing.setdefault("model", COGVIDEOX_2B)
        existing.setdefault("dataset", PHYS2)
        existing.setdefault("frame_sampling", FRAME_SAMPLING[PHYS2])

        if existing != cache_config:
            raise ValueError(
                f"{config_path} was built with different settings:\n"
                f"  cached:  {existing}\n  current: {cache_config}\n"
                "Use another output_root or set overwrite=True to rebuild."
            )

    (split_dir / VIDEOS_DIR).mkdir(parents=True, exist_ok=True)

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(cache_config, file, indent=2)


def run_splits(
    config: Dict[str, Any],
    variants: Sequence[CacheVariant],
    splits: Dict[str, pd.DataFrame],
    encode_fn: Callable[[pd.DataFrame], None],
):
    """
    Cache several splits into one or more caches (variants) jointly: each
    (variant, split) gets its own directory <output_dir>/<split> with its own
    cache_config.json (the variant's settings plus split), videos/, and
    metadata.csv, but every video still missing from at least one variant
    goes through encode_fn(todo) once, in one pass over all splits. todo has
    a split column and a pending column: {variant index: absolute cache
    file} of the variants that still need the video. Each index is written
    last.
    """
    dataset = variants[0][1]["dataset"]
    columns = METADATA_COLUMNS + EXTRA_COLUMNS[dataset]
    todos = []

    for split, df in splits.items():
        pending = [{} for _ in range(len(df))]

        for index, (output_dir, cache_config) in enumerate(variants):
            split_dir = cache_dir_for(output_dir, split)
            prepare_cache_dir(
                split_dir, {**cache_config, "split": split}, config["overwrite"]
            )

            # Leftovers of saves interrupted in an earlier run; their videos
            # have no .pt yet, so they are encoded again below.
            for tmp_path in (split_dir / VIDEOS_DIR).glob(f"*{TMP_SUFFIX}"):
                tmp_path.unlink()

            num_cached = 0

            for row, cache_file in enumerate(df["cache_file"]):
                cache_path = split_dir / cache_file
                is_cached = cache_path.is_file()
                num_cached += is_cached

                if config["overwrite"] or not is_cached:
                    pending[row][index] = str(cache_path)

            num_left = len(df) if config["overwrite"] else len(df) - num_cached

            LOGGER.info(
                "%s %s: %d videos | %d already cached, skipped | %d left to "
                "encode | cache at %s",
                dataset,
                split,
                len(df),
                len(df) - num_left,
                num_left,
                split_dir,
            )

            if config["overwrite"] and num_cached:
                LOGGER.info(
                    "overwrite=True: re-encoding %d cached %s videos in %s.",
                    num_cached,
                    split,
                    split_dir,
                )

        todo = df.assign(
            split=split, pending=pd.Series(pending, index=df.index, dtype=object)
        )
        todos.append(todo[todo["pending"].map(bool)])

    todo = pd.concat(todos, ignore_index=True)

    if len(todo):
        if len(variants) > 1:
            LOGGER.info(
                "%d videos to encode once each for %d caches.",
                len(todo),
                len(variants),
            )

        encode_fn(todo)

    # Written last: data.py treats a split without it as incomplete.
    for output_dir, _ in variants:
        for split, df in splits.items():
            metadata_path = cache_dir_for(output_dir, split) / METADATA_FILE
            tmp_path = metadata_path.with_name(metadata_path.name + TMP_SUFFIX)
            df[columns].to_csv(tmp_path, index=False)
            tmp_path.replace(metadata_path)
            LOGGER.info("Saved metadata to: %s", metadata_path)


# ---------------------------------------------------------------------------
# Activation settings and pooling (both modes)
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


def build_activation_cache_config(
    config: Dict[str, Any],
    inference_config,
    num_blocks: int,
) -> Dict[str, Any]:
    """Settings shared by both modes' cache_config.json."""
    poolings = config["activation_pooling"]

    if isinstance(poolings, str):
        poolings = [poolings]

    # Deduplicated, in the given order.
    poolings = list(dict.fromkeys(poolings))
    unknown = [pooling for pooling in poolings if pooling not in ACTIVATION_POOLINGS]

    if not poolings or unknown:
        raise ValueError(
            f"activation_pooling must be a non-empty subset of "
            f"{ACTIVATION_POOLINGS}, got {config['activation_pooling']!r}."
        )

    stride = int(config.get("spatial_pooling_stride", 4))

    if stride < 1:
        raise ValueError(f"spatial_pooling_stride must be >= 1, got {stride}.")

    dataset = dataset_of(config)

    # split is added per split directory by run_splits.
    return {
        "dataset": dataset,
        "frame_sampling": FRAME_SAMPLING[dataset],
        "num_frames": inference_config.num_frames,
        "height": inference_config.height,
        "width": inference_config.width,
        **dit_utils.model_identity(inference_config, model_of(config)),
        "dtype": "float16",
        "layers": resolve_layers(config["layers"], num_blocks),
        "prompt": config.get("prompt") or "",
        "activation_pooling": poolings,
        "spatial_pooling_stride": stride,
    }


def pool_activation(
    activation: torch.Tensor,
    token_grid: Tuple[int, int, int],
    poolings: Sequence[str],
    stride: int,
    drop_first_frame: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Pool (batch, tokens, dim) block outputs, tokens ordered (frames, rows,
    cols) as in token_grid, with every pooling in poolings (float32; the
    recorder stores fp16):
        mean          -> (batch, dim)
        spatial_mean  -> (batch, (frames - drop_first_frame) / stride, dim):
                         with drop_first_frame (DiT latents) the first frame
                         is dropped; each chunk of stride frames is averaged
                         over its frames and tokens.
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
            kept = frames - int(drop_first_frame)

            if kept % stride:
                raise ValueError(
                    f"spatial_mean needs {kept} temporal tokens"
                    + (" (after dropping the first)" if drop_first_frame else "")
                    + f" to be divisible by spatial_pooling_stride = {stride}."
                )

            # (batch, frames, rows * cols, dim), optionally without the first
            # frame, then (batch, chunks, stride, rows * cols, dim).
            per_frame = activation.unflatten(1, (frames, -1))[:, int(drop_first_frame):]
            pooled[pooling] = per_frame.unflatten(1, (-1, stride)).mean(dim=(2, 3))
        else:
            raise ValueError(f"Unknown pooling {pooling!r}.")

    return pooled


def make_reduce_fn(transformer, latents: torch.Tensor, cache_config: Dict[str, Any]):
    """
    The ActivationRecorder reduce_fn pooling with the configured poolings
    (the first latent frame is dropped for spatial_mean).
    """
    return partial(
        pool_activation,
        token_grid=token_grid_for(transformer, latents),
        poolings=cache_config["activation_pooling"],
        stride=cache_config["spatial_pooling_stride"],
        drop_first_frame=True,
    )


def collect_pooled(
    recorder: "models.DiTs.get_activations.ActivationRecorder",
    layers: Sequence[int],
    key_fn: Callable[[int, int, str], str],
    level: int,
    activations: Dict[str, torch.Tensor],
):
    """Add one pass's pooled activations to activations, keyed key_fn(level, layer, pooling)."""
    missing = [layer for layer in layers if layer not in recorder.activations]

    if missing:
        raise RuntimeError(f"No activations recorded for layers {missing}.")

    for layer in layers:
        for pooling, value in recorder.activations[layer].items():
            activations[key_fn(level, layer, pooling)] = value


# ---------------------------------------------------------------------------
# Mode: fw_noised
# ---------------------------------------------------------------------------


def resolve_gaussian_seeds(value: Any) -> Tuple[List[int], bool]:
    """
    (seeds, one_cache_per_seed) from fw_noised.gaussian_seed: a list gives
    its seeds (deduplicated, in the given order) with one cache per seed;
    one int gives [seed] in the single-cache layout.
    """
    if isinstance(value, (list, tuple)):
        seeds = list(dict.fromkeys(int(seed) for seed in value))

        if not seeds:
            raise ValueError("gaussian_seed must name at least one seed.")

        return seeds, True

    return [int(value)], False


def build_forward_cache_config(
    config: Dict[str, Any],
    inference_config,
    num_blocks: int,
    num_train_timesteps: int,
    gaussian_seed: int,
) -> Dict[str, Any]:
    """
    Settings that define the forward-noising cache of one gaussian_seed;
    written to cache_config.json.
    """
    timesteps = sorted({int(timestep) for timestep in config["noise_timesteps"]})

    if not timesteps or timesteps[0] < 0 or timesteps[-1] >= num_train_timesteps:
        raise ValueError(
            f"noise_timesteps must lie in [0, {num_train_timesteps}), got "
            f"{config['noise_timesteps']}."
        )

    return {
        **build_activation_cache_config(config, inference_config, num_blocks),
        "noising": "forward",
        "gaussian_seed": int(gaussian_seed),
        "noise_timesteps": timesteps,
    }


def build_forward_variants(
    config: Dict[str, Any],
    inference_config,
    num_blocks: int,
    num_train_timesteps: int,
) -> List[CacheVariant]:
    """
    The forward-noising caches of a run: one per seed of a gaussian_seed
    list (under <model>_fw_noised/<seed>/), or the single cache of one int
    seed.
    """
    seeds, per_seed = resolve_gaussian_seeds(config.get("gaussian_seed", 0))

    return [
        (
            output_dir_for(config, seed if per_seed else None),
            build_forward_cache_config(
                config, inference_config, num_blocks, num_train_timesteps, seed
            ),
        )
        for seed in seeds
    ]


def forward_batch_activations(
    pipe,
    latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    cache_config: Dict[str, Any],
    device: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """
    Noise one batch of clean latents to every configured timestep t,
    z_t = sqrt(abar_t) z_0 + sqrt(1 - abar_t) eps, pass each z_t (label t)
    through the Transformer once, and return the pooled activations of every
    (timestep, layer, pooling), keyed by forward_activation_key with a
    leading batch dim.

    eps is one draw per video from a generator seeded with gaussian_seed and
    reset per video, so a video's noise doesn't depend on batching; it is
    shared by every timestep (as reconstruct_DiT.py's gaussian method).
    """
    transformer = pipe.transformer
    batch_size, latent_frames = latents.shape[:2]
    layers = cache_config["layers"]
    device = device or pipe._execution_device.type

    ode = dit_recon.CogVideoXODE(
        pipe,
        prompt_embeds[:batch_size],
        cache_config["height"],
        cache_config["width"],
        latent_frames,
    )
    reduce_fn = make_reduce_fn(transformer, latents, cache_config)

    z0 = latents.float()
    noise = torch.cat(
        [
            diffusers_torch_utils.randn_tensor(
                z0[i : i + 1].shape,
                generator=dit_utils.make_generator(device, cache_config["gaussian_seed"]),
                device=z0.device,
                dtype=torch.float32,
            )
            for i in range(batch_size)
        ]
    )

    activations = {}

    for timestep in cache_config["noise_timesteps"]:
        noisy_latents = ode.join(z0, noise, timestep)

        # Only the activations are needed, so the blocks after the deepest
        # tapped one are skipped (stop_early).
        with dit_activations.ActivationRecorder(
            transformer,
            layers,
            save_dtype=torch.float16,
            reduce_fn=reduce_fn,
        ) as recorder:
            ode.output(noisy_latents, timestep)

        collect_pooled(recorder, layers, forward_activation_key, timestep, activations)

    return activations


# ---------------------------------------------------------------------------
# Mode: inv_noised
# ---------------------------------------------------------------------------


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

    grid = dit_recon.timestep_grid(config["inversion_steps"], num_train_timesteps)
    num_steps = len(grid) - 1

    steps = sorted({int(step) for step in config["noise_level_steps"]})

    if not steps or steps[0] < 0 or steps[-1] >= num_steps:
        raise ValueError(
            f"noise_level_steps must lie in [0, {num_steps}) for "
            f"{num_steps} inversion steps, got {config['noise_level_steps']}."
        )

    return {
        **build_activation_cache_config(config, inference_config, num_blocks),
        "noising": "inverse",
        "method": method,
        "inversion_steps": num_steps,
        "ife_initial_estimate": bool(config.get("ife_initial_estimate", True)),
        "grid": grid,
        "noise_level_steps": steps,
        "step_timesteps": [grid[step + 1] for step in steps],
    }


def build_inverse_variants(
    config: Dict[str, Any],
    inference_config,
    num_blocks: int,
    num_train_timesteps: int,
) -> List[CacheVariant]:
    """The single inverse-noising cache of a run."""
    return [
        (
            output_dir_for(config),
            build_inverse_cache_config(
                config, inference_config, num_blocks, num_train_timesteps
            ),
        )
    ]


def inverse_batch_activations(
    pipe,
    latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    cache_config: Dict[str, Any],
    device: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """
    Invert one batch of clean latents with IFE and return the pooled
    activations of every configured (step, layer, pooling), keyed by
    inverse_activation_key with a leading batch dim. Step k's activations
    come from IFE's k-th network call (on z_hat_k with label grid[k + 1]);
    the inversion stops after the last configured step. device is unused
    (the inversion is deterministic).
    """
    transformer = pipe.transformer
    batch_size, latent_frames = latents.shape[:2]
    layers = cache_config["layers"]
    steps = set(cache_config["noise_level_steps"])

    ode = dit_recon.CogVideoXODE(
        pipe,
        prompt_embeds[:batch_size],
        cache_config["height"],
        cache_config["width"],
        latent_frames,
    )
    reduce_fn = make_reduce_fn(transformer, latents, cache_config)

    states = dit_recon.ife_states(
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
        with dit_activations.ActivationRecorder(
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

        collect_pooled(recorder, layers, inverse_activation_key, step, activations)

    return activations


# ---------------------------------------------------------------------------
# Caching loop (both modes)
# ---------------------------------------------------------------------------


BatchFn = Callable[..., Dict[str, torch.Tensor]]


def log_activation_settings(variants: Sequence[CacheVariant], pipe):
    blocks = pipe.transformer.transformer_blocks
    cache_config = variants[0][1]

    if cache_config["noising"] == "inverse":
        noising = (
            f"{cache_config['method']} inversion, "
            f"{cache_config['inversion_steps']} steps | steps "
            f"{cache_config['noise_level_steps']} at timestep labels "
            f"{cache_config['step_timesteps']}"
        )
    else:
        seeds = [variant_config["gaussian_seed"] for _, variant_config in variants]
        noising = (
            f"forward Gaussian noise (gaussian_seed "
            f"{seeds[0] if len(seeds) == 1 else seeds}) | timesteps "
            f"{cache_config['noise_timesteps']}"
        )

    LOGGER.info(
        "%s | %s | tapping %d of %d Transformer blocks (%s) | pooling %s "
        "(stride %d)",
        cache_config["model"],
        noising,
        len(cache_config["layers"]),
        len(blocks),
        type(blocks[0]).__name__,
        cache_config["activation_pooling"],
        cache_config["spatial_pooling_stride"],
    )


def encode_activation_videos(
    todo: pd.DataFrame,
    variants: Sequence[CacheVariant],
    pipe,
    device: str,
    config: Dict[str, Any],
    prompt_embeds: Optional[torch.Tensor],
    batch_fn: BatchFn,
    rank: int = 0,
    world_size: int = 1,
):
    """
    VAE-encode every video in todo (of any split) once and, for each variant
    still pending for it (todo's pending column, from run_splits), compute
    its pooled activations with batch_fn under that variant's settings (e.g.
    its gaussian_seed) and save them to the variant's cache file, one file
    per video. The variants differ only in their noising, so they share the
    video settings and prompt. prompt_embeds come from
    prepare_prompt_embeds; None encodes the prompt with the pipeline's T5.
    """
    if rank == 0:
        log_activation_settings(variants, pipe)

    cache_config = variants[0][1]

    with torch.inference_mode():
        prompt_embeds = resolve_prompt_embeds(
            pipe, cache_config["prompt"], prompt_embeds, config["batch_size"]
        )

    load_fn = partial(
        load_dit_video,
        num_frames=cache_config["num_frames"],
        height=cache_config["height"],
        width=cache_config["width"],
    )
    loader = make_video_loader(todo, load_fn, config)
    splits = "+".join(todo["split"].unique())
    gpu = f"[gpu {rank}] " if world_size > 1 else ""

    for video, indices in tqdm(
        loader,
        desc=(
            f"{gpu}{cache_config['model']} {config['mode']} "
            f"{cache_config['dataset']} {splits}"
        ),
        position=rank,
    ):
        rows = [todo.iloc[index] for index in indices.tolist()]

        with torch.inference_mode():
            latents = dit_diffusion.encode_video(pipe, video)

        for variant, (_, variant_config) in enumerate(variants):
            # Videos of the batch that this variant still needs. The noise is
            # drawn per video, so running the whole batch doesn't change it.
            needed = [i for i, row in enumerate(rows) if variant in row["pending"]]

            if not needed:
                continue

            with torch.inference_mode():
                activations = batch_fn(
                    pipe, latents, prompt_embeds, variant_config, device
                )

            for i in needed:
                # clone() so each file stores only its own slice of the batch.
                save_cache_file(
                    Path(rows[i]["pending"][variant]),
                    rows[i],
                    {
                        "activations": {
                            key: value[i].clone()
                            for key, value in activations.items()
                        },
                    },
                )


def shard_todo(todo: pd.DataFrame, world_size: int, rank: int) -> pd.DataFrame:
    """Round-robin shard of todo for one worker; shards never overlap."""
    return todo.iloc[rank::world_size].reset_index(drop=True)


def resolve_num_gpus(config: Dict[str, Any], num_videos: int) -> int:
    """
    Workers to run: cache_data.num_gpus (None: every visible GPU), at most the
    visible GPUs and the videos to encode; 1 without CUDA (single device).
    """
    available = torch.cuda.device_count()

    if available == 0:
        return 1

    requested = config.get("num_gpus")

    if requested is None:
        count = available
    else:
        count = int(requested)

        if count < 1:
            raise ValueError(f"num_gpus must be >= 1 or null, got {requested!r}.")

        if count > available:
            LOGGER.warning(
                "num_gpus=%d but only %d GPUs are visible; using %d.",
                count,
                available,
                available,
            )

    return max(1, min(count, available, num_videos))


def cache_worker(
    rank: int,
    world_size: int,
    todo: pd.DataFrame,
    variants: Sequence[CacheVariant],
    config: Dict[str, Any],
    inference_config,
    prompt_embeds: Optional[torch.Tensor],
    batch_fn: BatchFn,
    skip_components: Sequence[str],
    model_dims: Tuple[int, int],
):
    """
    Encode this rank's shard of todo with its own copy of the model. The
    device stays the string "cuda" (now cuda:rank), so make_generator keeps
    its CUDA generator and the noise doesn't depend on the GPU count.
    """
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)

    shard = shard_todo(todo, world_size, rank)

    LOGGER.info("Worker %d/%d: %d videos.", rank, world_size, len(shard))

    pipe, device, _ = dit_utils.load_config_pipeline(
        inference_config,
        skip_components=skip_components,
        model=model_of(config),
    )

    dims = (
        len(pipe.transformer.transformer_blocks),
        pipe.scheduler.config.num_train_timesteps,
    )

    if dims != tuple(model_dims):
        raise RuntimeError(
            f"Loaded model has (blocks, num_train_timesteps) = {dims}, but the "
            f"cache settings were built for {tuple(model_dims)}."
        )

    encode_activation_videos(
        shard,
        variants,
        pipe,
        device,
        config,
        prompt_embeds,
        batch_fn,
        rank=rank,
        world_size=world_size,
    )


def run_on_gpus(
    todo: pd.DataFrame,
    variants: Sequence[CacheVariant],
    config: Dict[str, Any],
    inference_config,
    prompt_embeds: Optional[torch.Tensor],
    batch_fn: BatchFn,
    skip_components: Sequence[str],
    model_dims: Tuple[int, int],
):
    """
    Encode todo on every GPU in parallel: one process per GPU, each with its
    own model copy and a disjoint shard, writing straight to the cache
    directories. A failed worker raises here, before metadata.csv is written.
    """
    world_size = resolve_num_gpus(config, len(todo))
    args = (
        world_size,
        todo,
        variants,
        config,
        inference_config,
        prompt_embeds,
        batch_fn,
        skip_components,
        model_dims,
    )

    if world_size == 1:
        cache_worker(0, *args)
        return

    LOGGER.info(
        "Caching %d videos on %d GPUs (one model copy and one shard each).",
        len(todo),
        world_size,
    )
    mp.spawn(cache_worker, args=args, nprocs=world_size, join=True)


def cache_activation_split(
    config: Dict[str, Any],
    build_variants_fn: Callable[..., List[CacheVariant]],
    batch_fn: BatchFn,
):
    """
    Cache the pooled activations of the dataset's splits in one mode (IntPhys2:
    one split; Physion++: readout_data and test_data, jointly) into every
    cache build_variants_fn gives (fw_noised: one per gaussian_seed).
    """
    inference_config = dit_utils.load_inference_config(ARGS_PATH)

    # Read (and checked) before the model is loaded, so data errors show up
    # early.
    splits = load_dataset_splits(config)

    # With an empty prompt, the cached null-text embedding (encoded once if
    # missing) replaces T5, which the main pipeline then never loads.
    prompt_embeds, skip_components = prepare_prompt_embeds(
        config, inference_config, config["batch_size"]
    )

    # layers: all needs the number of Transformer blocks; read from the model
    # configs so the weights are only loaded by the GPU workers.
    num_blocks, num_train_timesteps = dit_utils.model_dimensions(
        inference_config, model_of(config)
    )

    variants = build_variants_fn(
        config,
        inference_config,
        num_blocks=num_blocks,
        num_train_timesteps=num_train_timesteps,
    )

    run_splits(
        config,
        variants,
        splits,
        lambda todo: run_on_gpus(
            todo,
            variants,
            config,
            inference_config,
            prompt_embeds,
            batch_fn,
            skip_components,
            (num_blocks, num_train_timesteps),
        ),
    )


# ---------------------------------------------------------------------------


MODES = {
    "fw_noised": partial(
        cache_activation_split,
        build_variants_fn=build_forward_variants,
        batch_fn=forward_batch_activations,
    ),
    "inv_noised": partial(
        cache_activation_split,
        build_variants_fn=build_inverse_variants,
        batch_fn=inverse_batch_activations,
    ),
}


def as_list(value: Any) -> List[Any]:
    """value as a deduplicated list (in the given order); a scalar gives [value]."""
    values = value if isinstance(value, (list, tuple)) else [value]

    return list(dict.fromkeys(values))


def merge_config(config_all: Dict[str, Any], mode: str, model: str) -> Dict[str, Any]:
    """
    The settings of one (mode, model) combination: the shared keys of the
    cache_data section (data_root, output_root, batch_size, ...) overridden by
    the mode's own section, plus model, dataset (shared), and mode (names the
    output folder).
    """
    shared = {
        key: value
        for key, value in config_all.items()
        if key not in MODES and key not in ("mode", "noise_modes", "model")
    }
    config = {**shared, **(config_all.get(mode) or {})}
    config["model"] = dit_utils.resolve_model(model or DEFAULT_DIT_MODEL)
    config["dataset"] = dataset_of(config)
    config["mode"] = mode

    return config


def run_dit(models: List[str]):
    """
    Cache every (DiT model, noise mode) combination: models from
    selected_model, noise modes from DiT.cache_data.noise_modes (or the
    older mode key).
    """
    config_all = section("cache_data", DIT)

    if config_all.get("model") is not None:
        LOGGER.warning(
            "Ignoring cache_data.model %r: selected_model chooses the DiT models (%s).",
            config_all["model"],
            models,
        )

    modes = as_list(noise_modes(config_all))
    unknown = [mode for mode in modes if mode not in MODES]

    if unknown or modes == [None]:
        raise ValueError(
            f"DiT.cache_data.noise_modes must list values of {list(MODES)}, got "
            f"{unknown or None!r}."
        )

    # Every combination is built (and so validated) before any model loads.
    combinations = [
        merge_config(config_all, mode, model) for model in models for mode in modes
    ]

    LOGGER.info(
        "Caching %d combinations: models %s x modes %s.",
        len(combinations),
        models,
        modes,
    )

    for number, config in enumerate(combinations, start=1):
        mode = config["mode"]
        seeds, per_seed = resolve_gaussian_seeds(config.get("gaussian_seed", 0))
        output_dirs = (
            [output_dir_for(config, seed) for seed in seeds]
            if mode == "fw_noised" and per_seed
            else [output_dir_for(config)]
        )
        LOGGER.info(
            "[%d/%d] Caching %s | noise mode: %s | model: %s | into %s.",
            number,
            len(combinations),
            config["dataset"],
            mode,
            config["model"],
            ", ".join(str(path) for path in output_dirs),
        )

        MODES[mode](config)

    LOGGER.info("DiT: finished (%d combinations).", len(combinations))


# ---------------------------------------------------------------------------
# Encoders: videomae, vjepa1
# ---------------------------------------------------------------------------


DEFAULT_SPATIAL_POOLING_STRIDE = {"videomae": 8, "vjepa1": 4}


def encoder_modules(family: str) -> SimpleNamespace:
    """The utils, get_activations, and video_processing modules of an encoder family."""
    package = ENCODER_PACKAGES[family]

    return SimpleNamespace(
        utils=importlib.import_module(f"{package}.utils"),
        get_activations=importlib.import_module(f"{package}.get_activations"),
        video_processing=importlib.import_module(f"{package}.video_processing"),
    )


def encoder_input(family: str, model_config, modules: SimpleNamespace) -> Dict[str, Any]:
    """
    The encoder's input shape and family-specific cache_config entries:
    {"frames": frames the encoder sees, "height", "width", "settings": the
    cache_config.json keys describing the input}. Checks that the input
    tiles into whole tokens.
    """
    vp = modules.video_processing

    if family == "videomae":
        frames = modules.utils.encoder_frames(model_config)
        height, width = model_config.height, model_config.width
        vp.check_input_shape(frames, height, width)
        settings = {
            "checkpoint_path": model_config.checkpoint_path,
            "arch": model_config.arch,
            # Frames sampled per video; the encoder sees encoder_frames of them.
            "num_frames": model_config.num_frames,
            "drop_first_frame": model_config.drop_first_frame,
            "encoder_frames": frames,
            "height": height,
            "width": width,
        }
    else:
        frames = model_config.num_frames
        height = width = model_config.resolution
        vp.check_input_shape(frames, model_config.resolution)
        settings = {
            "checkpoint_path": model_config.checkpoint_path,
            "checkpoint_key": model_config.checkpoint_key,
            "arch": model_config.arch,
            # Frames sampled per video; all of them go to the encoder.
            "num_frames": frames,
            "height": height,
            "width": width,
        }

    return {"frames": frames, "height": height, "width": width, "settings": settings}


def build_encoder_cache_config(
    config: Dict[str, Any],
    family: str,
    model_config,
    modules: SimpleNamespace,
    num_blocks: int,
) -> Dict[str, Any]:
    """Settings that define an encoder cache; written to cache_config.json (plus split)."""
    shape = encoder_input(family, model_config, modules)
    vp = modules.video_processing
    token_grid = (
        shape["frames"] // vp.TUBELET_SIZE,
        shape["height"] // vp.PATCH_SIZE,
        shape["width"] // vp.PATCH_SIZE,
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

    stride = int(config.get("spatial_pooling_stride", DEFAULT_SPATIAL_POOLING_STRIDE[family]))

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
        "model": modules.utils.MODEL_NAME,
        **shape["settings"],
        "resize_mode": model_config.resize_mode,
        "model_dtype": model_config.dtype,
        "dtype": "float16",
        "token_grid": list(token_grid),
        "layers": resolve_layers(config.get("layers", "all"), num_blocks),
        "activation_pooling": poolings,
        "spatial_pooling_stride": stride,
    }


def encode_encoder_videos(
    todo: pd.DataFrame,
    model,
    cache_config: Dict[str, Any],
    model_config,
    modules: SimpleNamespace,
    config: Dict[str, Any],
):
    """
    Encode every video in todo (of any split, from run_splits) once, pool
    the outputs of all configured blocks with every pooling, and save one
    cache file per video.
    """
    blocks = modules.utils.get_encoder_blocks(model)
    layers = cache_config["layers"]
    token_grid = tuple(cache_config["token_grid"])

    LOGGER.info(
        "%s | tapping %d of %d encoder blocks (%s) | pooling %s (stride %d) | "
        "token grid %s",
        cache_config["model"],
        len(layers),
        len(blocks),
        type(blocks[0]).__name__,
        cache_config["activation_pooling"],
        cache_config["spatial_pooling_stride"],
        token_grid,
    )

    load_fn = partial(
        load_encoder_video,
        load_and_preprocess=modules.video_processing.load_and_preprocess,
        model_config=model_config,
    )
    loader = make_video_loader(todo, load_fn, config)
    reduce_fn = partial(
        pool_activation,
        token_grid=token_grid,
        poolings=cache_config["activation_pooling"],
        stride=cache_config["spatial_pooling_stride"],
    )
    splits = "+".join(todo["split"].unique())

    for video, indices in tqdm(
        loader, desc=f"{cache_config['model']} {cache_config['dataset']} {splits}"
    ):
        result = modules.get_activations.collect_activations(
            model, video, layers, save_dtype=torch.float16, reduce_fn=reduce_fn
        )

        if result.token_grid != token_grid:
            raise RuntimeError(
                f"Encoder token grid {result.token_grid} differs from the "
                f"cache's {token_grid}."
            )

        activations = {
            encoder_activation_key(layer, pooling): value
            for layer in layers
            for pooling, value in result.activations[layer].items()
        }

        for i, index in enumerate(indices.tolist()):
            row = todo.iloc[index]
            # The single variant of an encoder cache (run_splits).
            path = row["pending"][0]
            # clone() so each file stores only its own slice of the batch.
            save_cache_file(
                Path(path),
                row,
                {"activations": {key: value[i].clone() for key, value in activations.items()}},
            )


def run_encoder(family: str):
    """
    Cache the pooled activations of the dataset's splits (IntPhys2: one
    split; Physion++: readout_data and test_data, jointly) with one encoder
    family, into <output_root>/<MODEL_NAME>/<split>.
    """
    config = section("cache_data", family)
    config["dataset"] = dataset_of(config)
    config.setdefault("batch_size", 1)
    config.setdefault("num_workers", 0)
    config["overwrite"] = bool(config.get("overwrite", False))

    modules = encoder_modules(family)
    model_name = modules.utils.MODEL_NAME
    output_dir = Path(config["output_root"]) / model_name
    model_config = modules.utils.load_model_config(str(ARGS_PATH))

    LOGGER.info("Caching %s with %s into %s.", config["dataset"], model_name, output_dir)

    # Read (and checked) before the model is loaded, so data errors show up
    # early.
    splits = load_dataset_splits(config)

    model, _, _ = modules.utils.load_model(model_config)
    cache_config = build_encoder_cache_config(
        config,
        family,
        model_config,
        modules,
        len(modules.utils.get_encoder_blocks(model)),
    )

    run_splits(
        config,
        [(output_dir, cache_config)],
        splits,
        lambda todo: encode_encoder_videos(
            todo, model, cache_config, model_config, modules, config
        ),
    )

    LOGGER.info("%s: finished.", model_name)


# ---------------------------------------------------------------------------


def main():
    runs = selected_runs()
    families = list(runs)
    failed = []

    LOGGER.info("Caching with %s.", families)

    for family in families:
        try:
            if family == DIT:
                run_dit(runs[DIT])
            else:
                run_encoder(family)
        except Exception:
            if len(families) == 1:
                raise

            LOGGER.exception("%s failed; continuing.", family)
            failed.append(family)

    if failed:
        raise RuntimeError(
            f"{len(failed)} of {len(families)} models failed: {failed}. See the errors above."
        )

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
