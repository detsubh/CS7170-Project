#!/usr/bin/env python3

"""
Train linear probes that predict possible (1) vs. impossible (0) videos from
the pooled activations cached by cache_data.py (format in data.py), for the
model(s) selected in args.yaml (selected_model: DiT, CogVideoX-2b,
Video-repa-2b, videomae, vjepa1, or a list, probed in turn). Settings: the
probe section of args.yaml, deep-merged with the selected model's own probe
section, if any (config.py).

Caches probed per model:
    DiT       every (model, mode) pair of the DiT models of selected_model
              (DiT itself: all of them) x probe.data.noise_modes, from
              its <model>_<mode> cache; one probe per (noise level, layer,
              pooling). spatial_mean (3, 1920) is flattened to (5760,).
              fw_noised caches built with a gaussian_seed list hold one cache
              per seed, <model>_fw_noised/<seed>/<split>: the seed folder
              probe.data.fw_seed names is probed (it may be omitted when
              there is only one), and its results files end in _seed<seed>.
    videomae  the VideoMAEv2 cache; one probe per (layer, pooling).
              spatial_mean (3, 768) is flattened to (2304,).
    vjepa1    the VJEPA1 cache; one probe per (layer, pooling). spatial_mean
              (2, 1024) is flattened to (2048,).
With standardize (default True), features use the train set's mean and std.

Datasets: probe.data.dataset is one dataset or a list; each is probed in
turn, with the settings below. A dataset's root may hold the caches of every
model (e.g. DiTs/<model>_<mode>, VideoMAEv2, VJEPA1): each run's cache folder
is searched under it by name (the root itself, a direct subfolder, or a
unique folder at any depth); train_root / test_root, if set, serve a
dataset without its own root. A failing (model, dataset, cache) run is logged, the others still run,
and the script exits with an error listing the failures.
    phys2       phys2_root: <cache>/Main, cv_folds-fold (default 4)
                cross-validation grouped by scene (data.kfold_by_scene,
                shuffled with cv_seed). With intphy2_metadata_path set,
                videos come from that shared metadata.csv instead of each
                cache's Main/metadata.csv.
    physion_pp  physion_root: train on <cache>/readout_data, test on
                <cache>/test_data; a single fold.

Early stopping (patience, metric, tolerance, select_best, val_fraction):
with patience set, each epoch scores metric on a monitored set, and training
stops after patience epochs without improvement (> tolerance) or after
epochs; select_best restores the best epoch's weights. The monitored set
is a validation set (val_<name>) of val_fraction of the training scenes,
per condition, chosen with cv_seed (data.split_by_scene), and is not
trained on:
    phys2       each fold's training scenes.
    physion_pp  readout_data's scenes (scenario_subfolder); test_data is
                only scored.
With patience null, probes train for epochs epochs with no validation set.

Metrics (probe.metrics: accuracy, precision, recall, f1, auroc; the first
three macro-averaged) and cross-entropy are computed per fold on train,
validation, and test sets, and on test per condition (category for
Physion++).

Output, one CSV per cache: <result_output_root>/<dataset>/
probe_metrics_<cache folder>.csv (<model>_<mode> for the DiTs, VideoMAEv2,
VJEPA1), one row per probe, metrics averaged over folds (*_std = population
std over folds), plus num_train/val/test, epochs_trained, best_epoch, and
the early-stopping settings. A row is appended when all its folds finish;
with overwrite False, finished probes are skipped, so an interrupted run
resumes (same cv_folds, cv_seed, early stopping).

Relative surprise (phys2 only): each IntPhys2 SceneIndex has two pairs of
videos (<k>_Possible / <k>_Impossible, k = 1, 2). A held-out video's
surprise is z = logit_impossible - logit_possible. Per pair, relative
surprise = z(impossible) - z(possible) (rel_surprise_logit) and
sigmoid(z_imp) - sigmoid(z_pos) (rel_surprise_sigmoid, in [-1, 1]); positive
means the impossible video is more surprising. A scene's value is the mean
over its pairs. Written next to the metrics file:
    relative_surprise_<cache folder>.csv         per probe: mean over each
        fold's scenes, then over folds (*_std), overall and per condition;
        num_scenes = SceneIndex scored.
    relative_surprise_scenes_<cache folder>.csv  per probe and SceneIndex:
        fold, scene, condition, num_pairs, relative surprise.
Surprise rows are written just before the probe's metrics row; on resume,
those of probes missing from the metrics file are dropped.

    python probe.py
"""

import importlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from config import (
    ARGS_PATH,
    COGVIDEOX_2B,
    noise_modes,
    resolve_dit_model,
    section as config_section,
    selected_runs,
)

from data import (  # noqa: E402
    CONFIG_FILE,
    METADATA_FILE,
    NOISINGS,
    encoder_activation_key,
    kfold_by_scene,
    load_cache_metadata,
    split_by_scene,
    video_cache_file,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

LOGGER = logging.getLogger("probe")

CONFIG_PATH = ARGS_PATH

DIT = "DiT"
# Encoder families: the package whose utils.MODEL_NAME names the cache folder.
ENCODER_PACKAGES = {"videomae": "models.videomae", "vjepa1": "models.vjepa1"}

OPTIMIZERS = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "sgd": torch.optim.SGD,
}

NUM_CLASSES = 2

# Seeds probe initialization and minibatch shuffling.
PROBE_SEED = 0

PHYS2 = "phys2"
PHYSION_PP = "physion_pp"
DATASETS = (PHYS2, PHYSION_PP)

# Split directories of each dataset's cache (see cache_data.py).
PHYS2_SPLIT = "Main"

# probe.data key of the shared IntPhys2 metadata.csv used for every
# (model, mode) instead of each cache's own Main/metadata.csv.
INTPHYS2_METADATA_KEY = "intphy2_metadata_path"
# Outcome of an IntPhys2 type (<k>_Possible / <k>_Impossible) -> label.
INTPHYS2_LABELS = {"possible": 1, "impossible": 0}
PHYSION_TRAIN_SPLIT = "readout_data"
PHYSION_TEST_SPLIT = "test_data"

# probe.data.mode -> the noising recorded in cache_config.json.
FW_MODE = "fw_noised"
MODE_NOISING = {FW_MODE: "forward", "inv_noised": "inverse"}

# probe.data key choosing the seed folder of a multi-seed fw_noised cache
# (<model>_fw_noised/<seed>/<split>, cache_data.py with a gaussian_seed list).
FW_SEED_KEY = "fw_seed"

DEFAULT_CV_FOLDS = 4
DEFAULT_CV_SEED = 0
DEFAULT_VAL_FRACTION = 0.2

# The set early stopping scores its metric on, per dataset: a validation
# split of each fold's training set (phys2) or of readout_data (physion_pp).
MONITORED_SPLIT = {PHYS2: "val", PHYSION_PP: "val"}

# Results file of one (model, mode) combination: <prefix>_<model>_<mode>.csv.
RESULTS_PREFIX = "probe_metrics"
# phys2 relative surprise: per probe, and per probe and SceneIndex.
SURPRISE_PREFIX = "relative_surprise"
SURPRISE_SCENES_PREFIX = "relative_surprise_scenes"

# Class index of impossible videos (label 0); possible is 1.
IMPOSSIBLE = 0

# probe.data key of each dataset's cache root.
ROOT_KEYS = {PHYS2: "phys2_root", PHYSION_PP: "physion_root"}

# Columns that identify a probe in the results files. Encoder caches have no
# noise level: their probes have noise_level None and no noise columns.
PROBE_KEY = ("noise_level", "layer", "pooling")

# (train, val, test) indices into the probed videos, one per fold. val is
# empty without early stopping.
Folds = List[Tuple[np.ndarray, np.ndarray, np.ndarray]]


class LinearProbe(nn.Module):
    """
    Linear classifier over standardized activations. mean and std are
    buffers, so the probe's state_dict holds everything it needs.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, NUM_CLASSES)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit_standardization(self, features: torch.Tensor):
        """Set mean and std from (videos, dim) training features."""
        self.mean.copy_(features.mean(dim=0))
        self.std.copy_(features.std(dim=0).clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear((x - self.mean) / self.std)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Area under the ROC curve of scores for label 1 (possible), as the
    Mann-Whitney U statistic; tied scores share their average rank, like
    sklearn's roc_auc_score. NaN when labels hold only one class.
    """
    positive = labels == 1
    num_positive = int(positive.sum())
    num_negative = len(labels) - num_positive

    if num_positive == 0 or num_negative == 0:
        return float("nan")

    sorted_scores, order = scores.double().sort()
    _, inverse, counts = torch.unique_consecutive(
        sorted_scores, return_inverse=True, return_counts=True
    )
    # 1-based ranks; a run of c ties ending at rank e averages e - (c - 1) / 2.
    average_ranks = counts.cumsum(dim=0).double() - (counts.double() - 1) / 2
    ranks = torch.empty_like(sorted_scores)
    ranks[order] = average_ranks[inverse]

    u = ranks[positive].sum().item() - num_positive * (num_positive + 1) / 2

    return u / (num_positive * num_negative)


def macro_scores(
    predictions: torch.Tensor, labels: torch.Tensor
) -> Tuple[float, float, float]:
    """
    Macro (precision, recall, F1): per-class scores averaged over the
    classes in labels or predictions, like sklearn's average="macro" with
    zero_division=0.
    """
    precision, recall, f1 = [], [], []

    for c in range(NUM_CLASSES):
        predicted, actual = predictions == c, labels == c
        tp = (predicted & actual).sum().item()
        fp = (predicted & ~actual).sum().item()
        fn = (~predicted & actual).sum().item()

        # Absent from both labels and predictions.
        if tp + fp + fn == 0:
            continue

        precision.append(tp / (tp + fp) if tp + fp else 0.0)
        recall.append(tp / (tp + fn) if tp + fn else 0.0)
        f1.append(2 * tp / (2 * tp + fp + fn))

    if not f1:
        return 0.0, 0.0, 0.0

    return (
        sum(precision) / len(precision),
        sum(recall) / len(recall),
        sum(f1) / len(f1),
    )


def macro_metric(index: int):
    return lambda logits, labels: macro_scores(logits.argmax(dim=1), labels)[index]


# name -> fn(logits, labels); the names probe.metrics may list.
METRICS = {
    "accuracy": lambda logits, labels: (
        (logits.argmax(dim=1) == labels).float().mean().item()
    ),
    "precision": macro_metric(0),
    "recall": macro_metric(1),
    "f1": macro_metric(2),
    # Logit margin for possible: ranks like its softmax probability, without
    # ties from probabilities saturating at 1.
    "auroc": lambda logits, labels: roc_auc(logits[:, 1] - logits[:, 0], labels),
}


def metric_names(config: Dict[str, Any]) -> List[str]:
    """Names compute_metrics returns, in order: loss, then probe.metrics."""
    return ["loss", *config["metrics"]]


def compute_metrics(
    logits: torch.Tensor, labels: torch.Tensor, names: List[str]
) -> Dict[str, float]:
    """
    Cross-entropy loss and every metric in names; all NaN for an empty set
    (e.g. a condition absent from a fold's test set).
    """
    if len(labels) == 0:
        return {name: float("nan") for name in ["loss", *names]}

    return {
        "loss": F.cross_entropy(logits, labels).item(),
        **{name: METRICS[name](logits, labels) for name in names},
    }


# ---------------------------------------------------------------------------
# Config and data
# ---------------------------------------------------------------------------


def as_list(value: Any) -> List[Any]:
    """A YAML scalar or list as a list, duplicates dropped, order kept."""
    values = value if isinstance(value, (list, tuple)) else [value]

    return list(dict.fromkeys(values))


def get_device() -> str:
    """Select CUDA when available, otherwise CPU."""
    if torch.cuda.is_available():
        return "cuda"

    LOGGER.warning("CUDA is not available. Running on CPU.")
    return "cpu"


def encoder_model_name(family: str) -> str:
    """The cache folder name (utils.MODEL_NAME) of an encoder family."""
    return importlib.import_module(f"{ENCODER_PACKAGES[family]}.utils").MODEL_NAME


def load_probe_config(
    path: Union[str, Path] = CONFIG_PATH,
    section: str = "probe",
    overrides: Optional[Mapping[str, Any]] = None,
    family: str = DIT,
    dit_models: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    A probe section of args.yaml for one model family (the common probe
    section deep-merged with <family>.probe; seed_probe_DiT.py reads
    DiT.seed_probe) as one dict: its data and train keys plus metrics,
    validated, with optimizer and metrics in canonical form. datasets is
    the list of datasets to probe (data.dataset, one or a list); dataset_config
    gives one dataset's settings, and every dataset's are validated here so
    config errors show up before any probe trains. models and modes list
    the caches: for DiT, dit_models (the DiT models of selected_model; else
    data.model, else the default model) and data.noise_modes (or the older
    data.mode), canonical and deduplicated; for an encoder, its MODEL_NAME
    with mode None. run_config picks one combination. overrides replace
    data keys before validation (e.g. a fixed dataset and noise mode).
    """
    settings = config_section(section, family, path)

    config = {
        **(settings.get("data") or {}),
        **(overrides or {}),
        **(settings.get("train") or {}),
        "metrics": [
            str(name).strip().lower() for name in settings.get("metrics") or ["accuracy"]
        ],
        "family": family,
    }

    config["datasets"] = as_list(
        [str(dataset).strip().lower() for dataset in as_list(config.pop("dataset", None))]
    )
    unknown_datasets = [d for d in config["datasets"] if d not in DATASETS]

    if unknown_datasets or not config["datasets"]:
        raise ValueError(
            f"{section}.data.dataset must be one of {DATASETS} or a list of them, "
            f"got {unknown_datasets or config['datasets']!r}."
        )

    modes = noise_modes(config)
    data_models = config.pop("model", None)

    if family == DIT:
        if dit_models:
            if data_models is not None:
                LOGGER.warning(
                    "Ignoring %s.data.model %r: selected_model chooses the DiT models (%s).",
                    section,
                    data_models,
                    list(dit_models),
                )

            data_models = dit_models

        config["models"] = as_list(
            [resolve_dit_model(model) for model in as_list(data_models or COGVIDEOX_2B)]
        )
        config["modes"] = as_list([str(mode).strip().lower() for mode in as_list(modes)])
        unknown_modes = [mode for mode in config["modes"] if mode not in MODE_NOISING]

        if unknown_modes or modes is None:
            raise ValueError(
                f"{section}.data.noise_modes must list values of {list(MODE_NOISING)}, "
                f"got {modes!r}."
            )

        if config.get(FW_SEED_KEY) is not None:
            config[FW_SEED_KEY] = int(config[FW_SEED_KEY])
    else:
        # Clean-video encoder: one cache, no noising mode (model and
        # noise_modes, popped above, are DiT-only).
        config["models"] = [encoder_model_name(family)]
        config["modes"] = [None]

    # Seeds the phys2 folds and every dataset's validation split.
    config["cv_seed"] = int(
        DEFAULT_CV_SEED if config.get("cv_seed") is None else config["cv_seed"]
    )

    config["optimizer"] = str(config["optimizer"]).strip().lower()

    if config["optimizer"] not in OPTIMIZERS:
        raise ValueError(
            f"probe.train.optimizer must be one of {list(OPTIMIZERS)} (any case), "
            f"got {config['optimizer']!r}."
        )

    if config["epochs"] < 1:
        raise ValueError(f"probe.train.epochs must be at least 1, got {config['epochs']}.")

    unknown = [name for name in config["metrics"] if name not in METRICS]

    if unknown:
        raise ValueError(f"Unknown metrics {unknown}; choose from {list(METRICS)}.")

    for dataset in config["datasets"]:
        dataset_config(config, dataset)

    return config


def dataset_config(config: Dict[str, Any], dataset: str) -> Dict[str, Any]:
    """
    A copy of config (from load_probe_config) for probing one dataset:
    dataset set, train_root and test_root from the dataset's root
    (ROOT_KEYS; train_root / test_root as a fallback), and the
    dataset-specific checks: cv_folds for phys2, and the early-stopping
    metric scored on the dataset's monitored set (load_early_stopping).
    """
    config = {**config, "dataset": dataset}
    root = config.get(ROOT_KEYS[dataset])

    if root:
        config["train_root"] = config["test_root"] = root

    if not config.get("train_root"):
        raise ValueError(f"probe.data.{ROOT_KEYS[dataset]} must be set for {dataset}.")

    if dataset == PHYS2:
        config["cv_folds"] = int(config.get("cv_folds") or DEFAULT_CV_FOLDS)

        if config["cv_folds"] < 2:
            raise ValueError(
                f"probe.data.cv_folds must be at least 2, got {config['cv_folds']}."
            )
    elif not config.get("test_root"):
        raise ValueError(f"probe.data.{ROOT_KEYS[dataset]} must be set for {dataset}.")

    load_early_stopping(config)

    return config


def load_early_stopping(config: Dict[str, Any]):
    """
    Validate the early-stopping keys of probe.train in place. early_stopping
    is True when patience is set. metric names loss or a key of METRICS; it
    is scored on the dataset's monitored set (MONITORED_SPLIT: val for
    both datasets) and becomes <split>_<name>. A val_ or test_
    prefix in args.yaml must match that set.
    """
    config["early_stopping"] = config.get("patience") is not None

    if not config["early_stopping"]:
        return

    config["patience"] = int(config["patience"])

    if config["patience"] < 1:
        raise ValueError(
            f"probe.train.patience must be at least 1 (or null for no early "
            f"stopping), got {config['patience']}."
        )

    split = MONITORED_SPLIT[config["dataset"]]
    name = str(config.get("metric") or "loss").strip().lower()
    prefix, _, rest = name.partition("_")

    if rest and prefix in ("train", "val", "test"):
        if prefix != split:
            raise ValueError(
                f"probe.train.metric {name!r}: early stopping on {config['dataset']} "
                f"is scored on the {split} set ({', '.join(f'{d}: {s}' for d, s in MONITORED_SPLIT.items())}). "
                f"Use {split}_{rest} or just {rest!r}."
            )

        name = rest

    if name != "loss" and name not in METRICS:
        raise ValueError(
            f"probe.train.metric must be one of {['loss', *METRICS]} (optionally "
            f"prefixed {split}_), got {config.get('metric')!r}."
        )

    config["metric"] = f"{split}_{name}"
    config["tolerance"] = float(config.get("tolerance") or 0.0)

    if config["tolerance"] < 0:
        raise ValueError(
            f"probe.train.tolerance must be at least 0, got {config['tolerance']}."
        )

    config["select_best"] = bool(
        True if config.get("select_best") is None else config["select_best"]
    )
    config["val_fraction"] = float(
        DEFAULT_VAL_FRACTION
        if config.get("val_fraction") is None
        else config["val_fraction"]
    )

    if not 0.0 < config["val_fraction"] < 1.0:
        raise ValueError(
            f"probe.train.val_fraction must be in (0, 1), got {config['val_fraction']}."
        )


def run_config(config: Dict[str, Any], model: str, mode: Optional[str]) -> Dict[str, Any]:
    """config for probing one (model, mode) combination (mode None: an encoder)."""
    return {**config, "model": model, "mode": mode}


def cache_folder_name(config: Dict[str, Any]) -> str:
    """
    The folder cache_data.py writes: <model>_<mode> for a DiT, the model
    name (VideoMAEv2, VJEPA1) for an encoder.
    """
    if config.get("mode") is None:
        return config["model"]

    return f"{config['model']}_{config['mode']}"


def seed_cache_dir(
    cache_dir: Path, config: Dict[str, Any], split: str, marker: str
) -> Optional[Path]:
    """
    The seed folder of a multi-seed fw_noised cache (cache_dir/<seed>,
    holding <split>/<marker>) to probe: the one of probe.data.fw_seed, else
    the only one. None when cache_dir has no such seed folder.
    """
    seeds = {
        int(path.name): path
        for path in cache_dir.iterdir()
        if path.is_dir() and path.name.isdigit() and (path / split / marker).is_file()
    }

    if not seeds:
        return None

    seed = config.get(FW_SEED_KEY)

    if seed is not None:
        if seed not in seeds:
            raise FileNotFoundError(
                f"No seed {seed} cache with split {split} in {cache_dir} (seeds "
                f"found: {sorted(seeds)}); check probe.data.{FW_SEED_KEY}."
            )

        return seeds[seed]

    if len(seeds) > 1:
        raise ValueError(
            f"{cache_dir} holds caches for seeds {sorted(seeds)}; choose one with "
            f"probe.data.{FW_SEED_KEY}."
        )

    return next(iter(seeds.values()))


def find_cache_root(
    root: Union[str, Path],
    config: Dict[str, Any],
    split: str,
    marker: str = METADATA_FILE,
) -> Path:
    """
    The <model>_<mode> cache folder under root holding the split (a
    <split>/<marker> file; metadata.csv marks a complete split, written
    last): root itself, root/<model>_<mode>, or else a folder of that name
    (any case) at any depth below root. It must be unique. For fw_noised, a
    folder without the split may instead hold one cache per noise seed
    (<model>_fw_noised/<seed>/<split>); the seed folder is returned
    (seed_cache_dir).
    """
    root = Path(root)
    name = cache_folder_name(config)

    if not root.is_dir():
        raise FileNotFoundError(f"Cache root {root} does not exist.")

    def is_named(path: Path) -> bool:
        return path.name.lower() == name.lower()

    if is_named(root):
        candidates = [root]
    elif (root / name).is_dir():
        candidates = [root / name]
    else:
        candidates = sorted(path for path in root.rglob("*") if path.is_dir() and is_named(path))

    complete = []

    for path in candidates:
        if (path / split / marker).is_file():
            complete.append(path)
        elif config["mode"] == FW_MODE:
            seed_dir = seed_cache_dir(path, config, split, marker)

            if seed_dir is not None:
                complete.append(seed_dir)

    if len(complete) > 1:
        raise ValueError(
            f"{len(complete)} {name} caches with split {split} under {root}; "
            f"point the root at one of them:\n"
            + "\n".join(str(path) for path in complete)
        )

    if not complete:
        if candidates:
            raise FileNotFoundError(
                f"Found {', '.join(str(path) for path in candidates)} under "
                f"{root}, but no split {split} in it (no {split}/{marker}"
                + (" or <seed>/" + f"{split}/{marker}" if config["mode"] == FW_MODE else "")
                + ")."
            )

        subfolders = sorted(path.name for path in root.iterdir() if path.is_dir())
        raise FileNotFoundError(
            f"No {name} cache folder under {root}. Its subfolders: "
            f"{subfolders or 'none'}. Check selected_model, probe.data.noise_modes, and "
            f"{ROOT_KEYS.get(config.get('dataset'), 'the cache root')}."
        )

    return complete[0]


def results_path_for(config: Dict[str, Any], prefix: str = RESULTS_PREFIX) -> Path:
    """
    <result_output_root>/<dataset>/<prefix>_<model>_<mode>.csv, with
    _seed<seed> before .csv when probing one seed folder of a multi-seed
    fw_noised cache (config["cache_seed"], set by load_splits).
    """
    seed = config.get("cache_seed")
    suffix = "" if seed is None else f"_seed{seed}"

    return (
        Path(config["result_output_root"])
        / config["dataset"]
        / f"{prefix}_{cache_folder_name(config)}{suffix}.csv"
    )


def cache_seed_of(cache_root: Path, config: Dict[str, Any]) -> Optional[int]:
    """The seed of cache_root if it is a <model>_fw_noised/<seed> folder."""
    if config["mode"] == FW_MODE and cache_root.name.isdigit() and (
        cache_root.parent.name.lower() == cache_folder_name(config).lower()
    ):
        return int(cache_root.name)

    return None


def intphys2_label(video_type: str) -> int:
    """1 for a <k>_Possible type, 0 for <k>_Impossible (as cache_data.py)."""
    outcome = str(video_type).split("_", 1)[-1].strip().lower()

    if outcome not in INTPHYS2_LABELS:
        raise ValueError(f"Unknown IntPhys2 video type: {video_type!r}")

    return INTPHYS2_LABELS[outcome]


def load_intphys2_metadata(
    metadata_path: Union[str, Path], cache_root: Path
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    IntPhys2 videos from one shared metadata.csv (the raw IntPhys2 file or a
    cache's metadata.csv) instead of the cache's own Main/metadata.csv, with
    the cache's Main/cache_config.json. Needs name, SceneIndex, condition,
    and type; label (from type), scene (SceneIndex before its first _), and
    cache_file (videos/<name>.pt) are derived when absent. Every listed
    video must have its cache file under <cache_root>/Main.
    """
    metadata_path = Path(metadata_path)
    split_dir = cache_root / PHYS2_SPLIT

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"probe.data.{INTPHYS2_METADATA_KEY} {metadata_path} does not exist."
        )

    with open(split_dir / CONFIG_FILE, "r", encoding="utf-8") as file:
        cache_config = json.load(file)

    df = pd.read_csv(metadata_path, dtype=str)
    absent = [
        column
        for column in ("name", "SceneIndex", "condition", "type")
        if column not in df.columns
    ]

    if absent:
        raise ValueError(f"{metadata_path} has no column(s) {absent}.")

    labels = df["type"].map(intphys2_label)

    if "label" in df.columns:
        df["label"] = df["label"].astype(int)
        mismatched = df["label"] != labels

        if mismatched.any():
            raise ValueError(
                f"{metadata_path}: label disagrees with type for {int(mismatched.sum())} "
                f"videos, e.g. {df.loc[mismatched, 'name'].iloc[0]}."
            )
    else:
        df["label"] = labels

    if "scene" not in df.columns:
        # 0_1, 0_2 are regenerations of scene 0.
        df["scene"] = df["SceneIndex"].str.split("_").str[0]

    if "cache_file" not in df.columns:
        df["cache_file"] = df["name"].map(video_cache_file)

    df["cache_path"] = [str(split_dir / path) for path in df["cache_file"]]
    missing = [path for path in df["cache_path"] if not Path(path).is_file()]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(df)} videos listed in {metadata_path} have no "
            f"cache file in {split_dir}, e.g. {missing[0]}; cache them with "
            "cache_data.py (it skips videos already cached)."
        )

    return df, cache_config


def load_splits(
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, Folds, Dict[str, Any]]:
    """
    (metadata of every probed video, folds, cache_config). Physion++ is one
    fold: its readout_data cache (train) and
    test_data cache (test), which must share their settings. IntPhys2's
    videos (the shared intphy2_metadata_path file if set, else the cache's
    own Main/metadata.csv) are split into cv_folds scene-grouped folds with
    cv_seed. With early stopping, each fold's train set gives up a
    validation set (with_validation).
    """
    if config["dataset"] == PHYSION_PP:
        cache_root = find_cache_root(config["train_root"], config, PHYSION_TRAIN_SPLIT)
        train_df, cache_config = load_cache_metadata(cache_root, PHYSION_TRAIN_SPLIT)
        test_df, test_config = load_cache_metadata(
            find_cache_root(config["test_root"], config, PHYSION_TEST_SPLIT),
            PHYSION_TEST_SPLIT,
        )
        differing = sorted(
            key
            for key in set(cache_config) | set(test_config)
            if key != "split" and cache_config.get(key) != test_config.get(key)
        )

        if differing:
            raise ValueError(
                f"The {PHYSION_TRAIN_SPLIT} and {PHYSION_TEST_SPLIT} caches were "
                f"built with different settings: {differing}."
            )

        df = pd.concat([train_df, test_df], ignore_index=True)
        splits = [(np.arange(len(train_df)), np.arange(len(train_df), len(df)))]
    elif config.get(INTPHYS2_METADATA_KEY):  # phys2 from here on
        # One shared metadata.csv for every (model, mode); each cache only
        # needs its Main/cache_config.json and videos/.
        cache_root = find_cache_root(
            config["train_root"], config, PHYS2_SPLIT, marker=CONFIG_FILE
        )
        df, cache_config = load_intphys2_metadata(config[INTPHYS2_METADATA_KEY], cache_root)
    else:
        cache_root = find_cache_root(config["train_root"], config, PHYS2_SPLIT)
        df, cache_config = load_cache_metadata(cache_root, PHYS2_SPLIT)

    # Multi-seed fw_noised cache: results go to a per-seed file.
    config["cache_seed"] = cache_seed_of(cache_root, config)

    if config["cache_seed"] is not None:
        LOGGER.info("%s: probing seed folder %s", cache_folder_name(config), cache_root)

    if config["dataset"] == PHYS2:
        df = df.reset_index(drop=True)
        fold_of = kfold_by_scene(df, num_folds=config["cv_folds"], seed=config["cv_seed"])
        splits = [
            (np.flatnonzero(fold_of != fold), np.flatnonzero(fold_of == fold))
            for fold in range(config["cv_folds"])
        ]

    folds = [
        (*with_validation(df, train_index, config), test_index)
        for train_index, test_index in splits
    ]

    noising = cache_config.get("noising")

    if config["mode"] is None:
        if noising is not None or cache_config.get("model") != config["model"]:
            raise ValueError(
                f"{cache_root} holds a {cache_config.get('model')!r} cache "
                f"(noising {noising!r}), not a clean {config['model']!r} cache."
            )
    elif noising != MODE_NOISING[config["mode"]]:
        raise ValueError(
            f"mode {config['mode']} expects a {MODE_NOISING[config['mode']]!r} "
            f"noising cache, but this cache has noising {noising!r}."
        )

    return df, folds, cache_config


def uses_validation(config: Dict[str, Any]) -> bool:
    """Whether each fold's training videos give up a validation set for early stopping."""
    return config["early_stopping"] and MONITORED_SPLIT[config["dataset"]] == "val"


def with_validation(
    df: pd.DataFrame, train_index: np.ndarray, config: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    (train, val) indices into df: when early stopping scores a validation
    set, val_fraction of the train_index videos' scenes, per condition,
    chosen with cv_seed (data.split_by_scene); otherwise all of train_index
    and no validation.
    """
    if not uses_validation(config):
        return train_index, np.array([], dtype=int)

    train_df, val_df = split_by_scene(
        df.iloc[train_index].assign(_position=train_index),
        test_fraction=config["val_fraction"],
        seed=config["cv_seed"],
    )

    return (
        train_df["_position"].to_numpy(dtype=int),
        val_df["_position"].to_numpy(dtype=int),
    )


class LevelActivationDataset(Dataset):
    """
    (features, label) of one noise level per cached video. features maps
    each pooling to its fp16 (layers, dim) activations, each flattened
    (spatial_mean (3, 1920) -> (5760,)). keys maps each pooling to its
    activation key per layer. Files are memory-mapped, so only these
    activations are read.
    """

    def __init__(self, metadata: pd.DataFrame, keys: Dict[str, List[str]]):
        self.metadata = metadata.reset_index(drop=True)
        self.keys = keys

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        row = self.metadata.iloc[index]
        activations = torch.load(
            row["cache_path"], map_location="cpu", weights_only=True, mmap=True
        )["activations"]

        features = {
            pooling: torch.stack([activations[key].reshape(-1) for key in keys])
            for pooling, keys in self.keys.items()
        }

        return features, torch.tensor(row["label"], dtype=torch.long)


def activation_key_fn(cache_config: Dict[str, Any]):
    """
    key_fn(level, layer, pooling) of a cache's activation dict: the noising's
    key (data.NOISINGS) for a DiT cache; layer<l>_<pooling> (level ignored,
    None) for an encoder cache.
    """
    noising = cache_config.get("noising")

    if noising is None:
        return lambda level, layer, pooling: encoder_activation_key(layer, pooling)

    return NOISINGS[noising][1]


def cache_levels(cache_config: Dict[str, Any]) -> Tuple[List[Any], List[Any]]:
    """
    (noise levels, their timestep labels) of a cache: the forward timesteps
    or inverse steps (labelled step_timesteps) of a DiT cache, or [None] for
    an encoder cache.
    """
    noising = cache_config.get("noising")

    if noising is None:
        return [None], [None]

    levels_key, _ = NOISINGS[noising]
    levels = [int(level) for level in cache_config[levels_key]]
    # Timestep label of each level: the level itself for forward noising,
    # step_timesteps (grid[step + 1]) for inverse noising.
    timesteps = [int(t) for t in cache_config.get("step_timesteps", levels)]

    return levels, timesteps


def load_level_features(
    df: pd.DataFrame,
    cache_config: Dict[str, Any],
    level: int,
    config: Dict[str, Any],
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Every video's activations at one noise level: {pooling: fp16 (videos,
    layers, dim)} with layers in cache_config order, and (videos,) labels.
    """
    key_fn = activation_key_fn(cache_config)
    keys = {
        pooling: [key_fn(level, layer, pooling) for layer in cache_config["layers"]]
        for pooling in cache_config["activation_pooling"]
    }
    loader = DataLoader(
        LevelActivationDataset(df, keys),
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        shuffle=False,
    )

    features = {pooling: [] for pooling in keys}
    labels = []

    for batch, label in loader:
        for pooling, value in batch.items():
            features[pooling].append(value)

        labels.append(label)

    return (
        {pooling: torch.cat(values) for pooling, values in features.items()},
        torch.cat(labels),
    )


# ---------------------------------------------------------------------------
# Results files
# ---------------------------------------------------------------------------


def append_rows(path: Path, rows: Sequence[Mapping[Any, Any]]):
    """Append rows to a CSV, writing its header if new; columns must match."""
    frame = pd.DataFrame(rows)

    if not path.is_file():
        frame.to_csv(path, index=False)
        return

    header = list(pd.read_csv(path, nrows=0).columns)

    if list(frame.columns) != header:
        raise ValueError(
            f"{path} has different columns (other metrics, conditions, or "
            "folds); set overwrite: True to start it over."
        )

    frame.to_csv(path, mode="a", header=False, index=False)


def run_columns(config: Dict[str, Any], num_folds: int) -> Dict[str, Any]:
    """
    Settings recorded in every results row, which a resumed run
    must share: num_folds, cv_seed (phys2 folds, and the validation split),
    and the early-stopping settings (val_fraction only with a validation set).
    """
    columns: Dict[str, Any] = {"num_folds": num_folds}
    has_val = uses_validation(config)

    if config["dataset"] == PHYS2 or has_val:
        columns["cv_seed"] = config["cv_seed"]

    if config["early_stopping"]:
        columns.update(
            es_metric=config["metric"],
            patience=config["patience"],
            tolerance=config["tolerance"],
            select_best=config["select_best"],
        )

        if has_val:
            columns["val_fraction"] = config["val_fraction"]

    return columns


def probe_keys(frame: pd.DataFrame) -> List[Tuple[Optional[int], int, str]]:
    """PROBE_KEY tuple of every row of a results frame (noise_level None without the column)."""
    levels = (
        frame["noise_level"].astype(int).tolist()
        if "noise_level" in frame.columns
        else [None] * len(frame)
    )

    return list(
        zip(
            levels,
            frame["layer"].astype(int),
            frame["pooling"].astype(str),
        )
    )


def prepare_results(
    results_path: Path,
    config: Dict[str, Any],
    num_folds: int,
    extra_paths: Sequence[Path] = (),
) -> set:
    """
    Make results_path's folder and return the probes (PROBE_KEY tuples)
    already in results_path, the metrics file, which marks a probe done.
    With overwrite, delete it and extra_paths (results written alongside,
    e.g. relative surprise) instead. extra_paths keep only rows of done
    probes (a run interrupted between a probe's files leaves none behind),
    and must hold every done probe: otherwise the results predate them and
    need overwrite.
    """
    results_path.parent.mkdir(parents=True, exist_ok=True)
    paths = [results_path, *extra_paths]

    if config["overwrite"] or not results_path.is_file():
        for path in paths:
            if path.is_file():
                path.unlink()

        return set()

    existing = pd.read_csv(results_path)

    for column, value in run_columns(config, num_folds).items():
        if len(existing) and (
            column not in existing.columns or (existing[column] != value).any()
        ):
            raise ValueError(
                f"{results_path} was written with a different {column} (now "
                f"{value}) or by an older probe.py; set overwrite: True to "
                "start it over."
            )

    done = set(probe_keys(existing))

    for path in extra_paths:
        frame = pd.read_csv(path, dtype={"SceneIndex": str}) if path.is_file() else None
        keys = probe_keys(frame) if frame is not None else []
        missing = done - set(keys)

        if missing:
            raise ValueError(
                f"{len(missing)} probes in {results_path} have no rows in {path} "
                "(results from an older probe.py?); set overwrite: True to start "
                "them over."
            )

        finished = [key in done for key in keys]

        if frame is not None and not all(finished):
            frame[finished].to_csv(path, index=False)

    return done


def summarize_folds(
    fold_metrics: List[Dict[str, float]], names: List[str]
) -> Dict[str, Any]:
    """
    Mean over the folds of every column of fold_metrics (NaN-skipping), plus
    the population std over the folds of the overall train, val, and test
    metrics (<split>_<name>_std) when there is more than one fold.
    """
    frame = pd.DataFrame(fold_metrics)
    mean, std = frame.mean(), frame.std(ddof=0)
    summary: Dict[str, Any] = {}

    for column in ("num_train", "num_val", "num_test", "epochs_trained", "best_epoch"):
        if column not in frame.columns:
            continue

        value = float(mean[column])
        summary[column] = int(value) if value.is_integer() else value

    for split in ("train", "val", "test"):
        if f"{split}_loss" not in frame.columns:
            continue

        for name in names:
            column = f"{split}_{name}"
            summary[column] = float(mean[column])

            if len(frame) > 1:
                summary[f"{column}_std"] = float(std[column])

    for column in frame.columns:
        if column not in summary:
            summary[column] = float(mean[column])

    return summary


# ---------------------------------------------------------------------------
# Relative surprise (phys2)
# ---------------------------------------------------------------------------


def surprise_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """
    The possible/impossible video pairs of every IntPhys2 SceneIndex: one
    row per (SceneIndex, pair), with its scene, condition, pair (k of type
    <k>_Possible / <k>_Impossible), and the positions in df of its
    impossible (label 0) and possible (label 1) videos.
    """
    table = df[["SceneIndex", "scene", "condition", "label"]].assign(
        pair=df["type"].astype(str).str.split("_").str[0].to_numpy(),
        position=np.arange(len(df)),
    )
    rows = []

    for (scene_index, pair), group in table.groupby(["SceneIndex", "pair"], sort=False):
        impossible = group["position"][group["label"] == IMPOSSIBLE]
        possible = group["position"][group["label"] != IMPOSSIBLE]

        if len(impossible) != 1 or len(possible) != 1:
            raise ValueError(
                f"SceneIndex {scene_index} pair {pair}: expected one possible and "
                "one impossible video (type <k>_Possible and <k>_Impossible), got "
                f"types {sorted(df['type'].iloc[group['position']])}."
            )

        rows.append(
            {
                "SceneIndex": scene_index,
                "scene": group["scene"].iloc[0],
                "condition": group["condition"].iloc[0],
                "pair": pair,
                "impossible": int(impossible.iloc[0]),
                "possible": int(possible.iloc[0]),
            }
        )

    return pd.DataFrame(rows)


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Logistic function, overflow-free."""
    return 0.5 * (1.0 + np.tanh(0.5 * values))


def relative_surprise(
    test_logits: torch.Tensor,
    test_index: np.ndarray,
    pairs: pd.DataFrame,
    num_videos: int,
) -> pd.DataFrame:
    """
    Relative surprise of one fold's held-out SceneIndex: test_logits are the
    probe's logits of the test_index videos (positions in the num_videos
    probed). A video's surprise is z = logit_impossible - logit_possible.
    Per pair, rel_surprise_logit = z(impossible) - z(possible) and
    rel_surprise_sigmoid = sigmoid(z(impossible)) - sigmoid(z(possible));
    one row per SceneIndex in the fold (SceneIndex, scene, condition,
    num_pairs, and their means over its pairs).
    """
    z = np.full(num_videos, np.nan)
    z[test_index] = (
        test_logits[:, IMPOSSIBLE] - test_logits[:, 1 - IMPOSSIBLE]
    ).double().numpy()

    fold_pairs = pairs[np.isin(pairs["impossible"], test_index)]

    if not np.isin(fold_pairs["possible"], test_index).all():
        raise ValueError("A possible/impossible pair is split across folds.")

    z_impossible = z[fold_pairs["impossible"].to_numpy()]
    z_possible = z[fold_pairs["possible"].to_numpy()]

    return (
        fold_pairs[["SceneIndex", "scene", "condition"]]
        .assign(
            rel_surprise_logit=z_impossible - z_possible,
            rel_surprise_sigmoid=sigmoid(z_impossible) - sigmoid(z_possible),
        )
        .groupby(["SceneIndex", "scene", "condition"], sort=False)
        .agg(
            num_pairs=("rel_surprise_logit", "size"),
            rel_surprise_logit=("rel_surprise_logit", "mean"),
            rel_surprise_sigmoid=("rel_surprise_sigmoid", "mean"),
        )
        .reset_index()
    )


def summarize_surprise(
    fold_scenes: List[pd.DataFrame], condition_names: Sequence[str]
) -> Dict[str, Any]:
    """
    One probe's relative surprise over its folds' relative_surprise frames:
    num_scenes, then per fold the mean over its SceneIndex, averaged over
    the folds, with the population std over the folds (*_std, more than one
    fold), and per condition (averaged over the folds holding it).
    """
    kinds = ("logit", "sigmoid")
    per_fold = []

    for scenes in fold_scenes:
        row = {kind: scenes[f"rel_surprise_{kind}"].mean() for kind in kinds}

        for condition in condition_names:
            subset = scenes[scenes["condition"] == condition]

            for kind in kinds:
                row[f"{kind}_{condition}"] = subset[f"rel_surprise_{kind}"].mean()

        per_fold.append(row)

    frame = pd.DataFrame(per_fold)
    mean, std = frame.mean(), frame.std(ddof=0)
    summary: Dict[str, Any] = {"num_scenes": int(sum(len(scenes) for scenes in fold_scenes))}

    for kind in kinds:
        summary[f"rel_surprise_{kind}"] = float(mean[kind])

        if len(frame) > 1:
            summary[f"rel_surprise_{kind}_std"] = float(std[kind])

    for condition in condition_names:
        for kind in kinds:
            summary[f"rel_surprise_{kind}_{condition}"] = float(mean[f"{kind}_{condition}"])

    return summary


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class EarlyStopping:
    """
    Tracks config's early-stopping metric (<split>_<name>; scored on the
    set train_probe is given) over epochs: an epoch improves on the best
    so far when it beats it by more than tolerance (lower is better for
    loss, higher otherwise); NaN never improves. stop() is True after
    patience epochs in a row without improvement. The best epoch's
    state_dict is kept for select_best.
    """

    def __init__(self, config: Dict[str, Any]):
        self.name = config["metric"].split("_", 1)[1]
        self.sign = -1.0 if self.name == "loss" else 1.0
        self.patience = config["patience"]
        self.tolerance = config["tolerance"]
        self.best = float("nan")
        self.best_epoch = float("nan")
        self.best_state: Optional[Dict[str, torch.Tensor]] = None
        self.wait = 0

    def score(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        if self.name == "loss":
            return F.cross_entropy(logits, labels).item()

        return METRICS[self.name](logits, labels)

    def update(self, epoch: int, value: float, probe: nn.Module):
        """Record epoch's (1-based) value; keep probe's weights if it improved."""
        improved = not np.isnan(value) and (
            np.isnan(self.best) or self.sign * (value - self.best) > self.tolerance
        )

        if improved:
            self.best, self.best_epoch, self.wait = value, epoch, 0
            self.best_state = {
                key: tensor.detach().clone() for key, tensor in probe.state_dict().items()
            }
        else:
            self.wait += 1

    def stop(self) -> bool:
        return self.wait >= self.patience


def train_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    config: Dict[str, Any],
    device: str,
    stop_features: Optional[torch.Tensor] = None,
    stop_labels: Optional[torch.Tensor] = None,
) -> Tuple[LinearProbe, Dict[str, float]]:
    """
    Train a probe on float32 (videos, dim) features for up to epochs epochs
    of shuffled batch_size minibatches, standardized with features' mean
    and std if standardize. The data stays on device throughout.

    With early stopping (and stop_features: the monitored set, validation
    or test), the metric is scored on them after every epoch and training
    stops after patience epochs without improvement; with select_best, the
    probe is reset to its best epoch.
    Returns (probe, {"epochs_trained", "best_epoch" (early stopping only)}).
    """
    torch.manual_seed(PROBE_SEED)
    generator = torch.Generator().manual_seed(PROBE_SEED)

    probe = LinearProbe(features.shape[1])

    # Otherwise mean and std stay 0 and 1: no standardization.
    if config.get("standardize", True):
        probe.fit_standardization(features)

    probe.to(device)

    optimizer = OPTIMIZERS[config["optimizer"]](
        probe.parameters(), lr=config["learning_rate"]
    )
    features, labels = features.to(device), labels.to(device)

    stopper: Optional[EarlyStopping] = None
    monitored: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    if config["early_stopping"] and stop_features is not None and stop_labels is not None:
        stopper = EarlyStopping(config)
        monitored = (stop_features.to(device), stop_labels.to(device))

    epochs_trained = 0

    for epoch in range(1, config["epochs"] + 1):
        probe.train()

        for batch in torch.randperm(len(labels), generator=generator).split(
            config["batch_size"]
        ):
            batch = batch.to(device)
            loss = F.cross_entropy(probe(features[batch]), labels[batch])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        epochs_trained = epoch

        if stopper is None or monitored is None:
            continue

        stop_x, stop_y = monitored
        probe.eval()

        with torch.no_grad():
            stop_logits = torch.cat([probe(x) for x in stop_x.split(config["batch_size"])])

        stopper.update(epoch, stopper.score(stop_logits, stop_y), probe)

        if stopper.stop():
            break

    info: Dict[str, float] = {"epochs_trained": epochs_trained}

    if stopper is not None:
        info["best_epoch"] = stopper.best_epoch

        if config["select_best"] and stopper.best_state is not None:
            probe.load_state_dict(stopper.best_state)

    return probe.cpu(), info


@torch.no_grad()
def predict(
    probe: LinearProbe,
    features: torch.Tensor,
    batch_size: int,
    device: str,
) -> torch.Tensor:
    """Logits (videos, NUM_CLASSES) of (videos, dim) features, on CPU."""
    probe.to(device).eval()

    return torch.cat(
        [probe(x.to(device)).cpu() for x in features.split(batch_size)]
    )


def evaluate_fold(
    x: torch.Tensor,
    labels: torch.Tensor,
    conditions: np.ndarray,
    condition_names: Sequence[str],
    train_index: np.ndarray,
    val_index: np.ndarray,
    test_index: np.ndarray,
    config: Dict[str, Any],
    device: str,
) -> Tuple[Dict[str, float], torch.Tensor]:
    """
    Train a probe on the train_index videos of (videos, dim) features x,
    early-stopped (if early_stopping) on the val_index videos, or on the
    test_index videos for a dataset whose MONITORED_SPLIT is test. Returns
    (metrics, test logits): metrics are num_train, (num_val,) num_test,
    epochs_trained, (best_epoch,) train_<metric>, (val_<metric>,)
    test_<metric>, and test_<metric>_<condition> for every condition in
    condition_names; the test logits (test videos, NUM_CLASSES) are the
    final probe's (its best epoch with select_best).
    """
    def subset(index: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        index_t = torch.tensor(index, dtype=torch.long)
        return x[index_t], labels[index_t]

    x_train, y_train = subset(train_index)
    x_test, y_test = subset(test_index)
    splits = [("train", x_train, y_train)]

    if not config["early_stopping"]:
        probe, info = train_probe(x_train, y_train, config, device)
    elif MONITORED_SPLIT[config["dataset"]] == "val":
        x_val, y_val = subset(val_index)
        splits.append(("val", x_val, y_val))
        probe, info = train_probe(x_train, y_train, config, device, x_val, y_val)
    else:
        probe, info = train_probe(x_train, y_train, config, device, x_test, y_test)

    splits.append(("test", x_test, y_test))

    metrics: Dict[str, float] = {
        f"num_{split}": len(y) for split, _, y in splits
    }
    metrics.update(info)
    test_logits = torch.empty(0)

    for split, features, y in splits:
        logits = predict(probe, features, config["batch_size"], device)

        for name, value in compute_metrics(logits, y, config["metrics"]).items():
            metrics[f"{split}_{name}"] = value

        if split == "test":
            test_logits = logits

    test_conditions = conditions[test_index]

    for condition in condition_names:
        mask = torch.from_numpy(test_conditions == condition)

        for name, value in compute_metrics(
            test_logits[mask], y_test[mask], config["metrics"]
        ).items():
            metrics[f"test_{name}_{condition}"] = value

    return metrics, test_logits


def train(config: Dict[str, Any]):
    """
    Train one probe per (noise level, layer, pooling) of one cache (a DiT's
    (model, mode); an encoder's single level None), once per fold, and
    append its fold-averaged metrics to probe_metrics_<cache folder>.csv (and, for phys2, its relative surprise
    to the relative_surprise files) as soon as all its folds are trained.
    Within a noise level, the folds are the outer loop, so progress is
    logged once per fold.
    """
    device = get_device()
    df, folds, cache_config = load_splits(config)
    num_folds = len(folds)

    levels, timesteps = cache_levels(cache_config)
    noised = cache_config.get("noising") is not None
    layers = [int(layer) for layer in cache_config["layers"]]
    poolings = list(cache_config["activation_pooling"])

    results_path = results_path_for(config)
    # Relative surprise (phys2): pairs of every SceneIndex, and its files.
    pairs = surprise_pairs(df) if config["dataset"] == PHYS2 else None
    surprise_path = results_path_for(config, SURPRISE_PREFIX)
    scenes_path = results_path_for(config, SURPRISE_SCENES_PREFIX)
    done = prepare_results(
        results_path,
        config,
        num_folds,
        [surprise_path, scenes_path] if pairs is not None else [],
    )

    conditions = df["condition"].to_numpy(dtype=str)
    condition_names = sorted(set(conditions))
    names = metric_names(config)
    cv_columns = run_columns(config, num_folds)
    name = cache_folder_name(config)

    if num_folds == 1:
        LOGGER.info("%s | %s", name, config["dataset"])

    for level, timestep in zip(levels, timesteps):
        todo = [
            (layer, pooling)
            for layer in layers
            for pooling in poolings
            if (level, layer, pooling) not in done
        ]

        if not todo:
            continue

        # Each cache file is read once per level; folds slice these features.
        features, labels = load_level_features(df, cache_config, level, config)
        fold_metrics: Dict[Tuple[int, str], List[Dict[str, float]]] = {
            probe: [] for probe in todo
        }
        fold_scenes: Dict[Tuple[int, str], List[pd.DataFrame]] = {
            probe: [] for probe in todo
        }

        for fold, (train_index, val_index, test_index) in enumerate(folds):
            if num_folds > 1:
                LOGGER.info(
                    "%s | %s | fold %d/%d", name, config["dataset"], fold + 1, num_folds
                )

            for layer, pooling in todo:
                x = features[pooling][:, layers.index(layer)].float()
                metrics, test_logits = evaluate_fold(
                    x,
                    labels,
                    conditions,
                    condition_names,
                    train_index,
                    val_index,
                    test_index,
                    config,
                    device,
                )
                fold_metrics[(layer, pooling)].append(metrics)

                if pairs is not None:
                    fold_scenes[(layer, pooling)].append(
                        relative_surprise(test_logits, test_index, pairs, len(df)).assign(
                            fold=fold + 1
                        )
                    )

                if fold < num_folds - 1:
                    continue

                # Last fold: the probe is finished, write its rows.
                metrics = fold_metrics.pop((layer, pooling))
                scenes = fold_scenes.pop((layer, pooling))
                identity = {"model": config["model"], "dataset": config["dataset"]}

                if noised:
                    identity.update(
                        mode=config["mode"],
                        noising=cache_config["noising"],
                        noise_level=level,
                        timestep=timestep,
                    )

                identity.update(layer=layer, pooling=pooling, feature_dim=x.shape[1])

                # Surprise first: the metrics row marks the probe done.
                if pairs is not None:
                    scene_columns = [
                        "fold",
                        "SceneIndex",
                        "scene",
                        "condition",
                        "num_pairs",
                        "rel_surprise_logit",
                        "rel_surprise_sigmoid",
                    ]
                    append_rows(
                        scenes_path,
                        [
                            {**identity, **row}
                            for row in pd.concat(scenes)[scene_columns].to_dict("records")
                        ],
                    )
                    append_rows(
                        surprise_path,
                        [
                            {
                                **identity,
                                **cv_columns,
                                **summarize_surprise(scenes, condition_names),
                            }
                        ],
                    )

                append_rows(
                    results_path,
                    [{**identity, **cv_columns, **summarize_folds(metrics, names)}],
                )


def main():
    selected = selected_runs(CONFIG_PATH)
    # Built (and so validated) before any probe trains.
    configs = {
        family: load_probe_config(family=family, dit_models=dit_models)
        for family, dit_models in selected.items()
    }
    runs = [
        (family, dataset, model, mode)
        for family, config in configs.items()
        for dataset in config["datasets"]
        for model in config["models"]
        for mode in config["modes"]
    ]
    failed = []

    for number, (family, dataset, model, mode) in enumerate(runs, start=1):
        run = run_config(dataset_config(configs[family], dataset), model, mode)
        name = cache_folder_name(run)
        LOGGER.info("[%d/%d] Probing %s on %s.", number, len(runs), name, dataset)

        try:
            train(run)
        except Exception:
            LOGGER.exception("%s | %s failed; continuing.", name, dataset)
            failed.append(f"{name} ({dataset})")

    if failed:
        raise RuntimeError(
            f"{len(failed)} of {len(runs)} runs failed: {failed}. See the errors above."
        )

    LOGGER.info("Finished successfully (%d runs).", len(runs))


if __name__ == "__main__":
    main()
