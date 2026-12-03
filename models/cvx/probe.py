#!/usr/bin/env python3

"""
Train linear probes that predict possible (1) vs. impossible (0) videos from
the pooled Transformer activations cached by cache_data.py.

probe.data.model and probe.data.mode are lists (a single value also works),
and every (model, mode) combination is probed in turn, each from its own
<model>_<mode> cache. If one combination fails (e.g. its cache is missing),
the error is logged, the others still run, and the script exits with an
error listing the failed combinations.

For each combination, one probe is trained, independently, for every
(noise level, layer, pooling) of the cache: every noise_timesteps value
(fw_noised) or noise_level_steps value (inv_noised), every cached
Transformer block, and every activation_pooling. mean activations are
(1920,); spatial_mean activations, (3, 1920), are flattened to (5760,)
before the linear layer. With standardize (default True), each probe
standardizes its features with its train set's mean and std.

Early stopping (probe.train patience, metric, tolerance, select_best,
val_fraction): with patience set, after every epoch the probe scores metric
(loss or a probe metric, e.g. auroc) on the dataset's monitored set:
    phys2       a validation set: val_fraction of each fold's training
                scenes, held out (data.split_by_scene, seeded with cv_seed,
                so scenes are not shared and every condition is spread over
                both); the probe trains on the rest. Recorded as val_<name>.
    physion_pp  the dedicated test set (test_data); the probe trains on the
                whole readout_data. Recorded as test_<name>. The test set
                thus picks the epoch, so its reported metrics are an
                optimistic estimate.
An epoch improves on the best so far when it beats it by more than
tolerance (lower is better for loss, higher for the others); training stops
after patience epochs without improvement, or after epochs. With
select_best the probe is reset to its best epoch's weights before it is
scored; otherwise it keeps the weights of the epoch it stopped at. With
patience null, every probe trains for epochs epochs on the whole training
set, with no validation set.

Data (probe.data in args.yaml): the cache folder <model>_<mode> (e.g.
CogVideoX-2b_inv_noised, as cache_data.py names it) is searched for under
train_root and test_root: the root itself, its direct subfolder, or a
folder at any depth below it, which must be unique.
    phys2       <model>_<mode>/Main under train_root, evaluated with
                cv_folds-fold (default 4) cross-validation grouped by scene
                (data.kfold_by_scene): all videos of a scene share a fold,
                each condition's scenes are spread over the folds, and the
                fold assignment is shuffled with cv_seed. Every probe is
                trained cv_folds times, each time testing on one fold and
                training on the others. test_root is unused.
    physion_pp  train on <model>_<mode>/readout_data under train_root, test
                on <model>_<mode>/test_data under test_root (Physion++'s own
                split, a single fold); cv_folds, cv_seed, and val_fraction
                are unused.
The cache format is defined in data.py (codebase root). Each cache file is
read once per noise level, memory-mapped so only that level's activations
are loaded; the folds are slices of those features. Within a noise level
every fold trains all the level's probes in turn. The only progress logged
is "<model> | <mode> | fold k/K" as each fold starts (phys2), or
"<model> | <mode>" once per combination (physion_pp); errors are still
logged.

probe.metrics may hold accuracy, precision, recall, f1, and auroc; precision,
recall, and f1 are macro averages over the two classes. They and the
cross-entropy are computed, per fold, on the train (the videos the probe
was fit on), validation (with early stopping), and test sets, and on the
test set per condition (the category for Physion++).

Results go to one CSV per (model, mode) combination, all in the same folder:
<result_output_root>/<dataset>/probe_metrics_<model>_<mode>.csv (e.g.
probe_metrics_CogVideoX-2b_inv_noised.csv). It has one row per probe: every
metric averaged over the folds, with its std over the folds (population
std, *_std columns) for the overall train, val, and test metrics when there
is more than one fold. num_train, num_val, and num_test are the mean fold
sizes; epochs_trained and best_epoch (1-based, early stopping only) the
mean over the folds. With early stopping it also records es_metric,
patience, tolerance, select_best, and val_fraction. Per-fold results and
the fold assignment are not saved.
A probe's row is appended as soon as all its folds are trained; with
overwrite False, probes already in the file are skipped, so an interrupted
run resumes (it must use the same cv_folds, cv_seed, and early stopping
settings).

Settings are in the probe section of args.yaml.

    python probe.py
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from utils import DEFAULT_MODEL, LOGGER, get_device, resolve_model

# data.py lives at the codebase root. Appended so this directory's modules
# (utils, ...) keep priority.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from data import (  # noqa: E402
    METADATA_FILE,
    NOISINGS,
    kfold_by_scene,
    load_cache_metadata,
    split_by_scene,
)


CONFIG_PATH = Path(__file__).with_name("args.yaml")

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
PHYSION_TRAIN_SPLIT = "readout_data"
PHYSION_TEST_SPLIT = "test_data"

# probe.data.mode -> the noising recorded in cache_config.json.
MODE_NOISING = {"fw_noised": "forward", "inv_noised": "inverse"}

DEFAULT_CV_FOLDS = 4
DEFAULT_CV_SEED = 0
DEFAULT_VAL_FRACTION = 0.2

# The set early stopping scores its metric on, per dataset: a validation
# split of each fold's training set (phys2), or the dedicated test set
# (physion_pp), whose probes then train on the whole readout_data.
MONITORED_SPLIT = {PHYS2: "val", PHYSION_PP: "test"}

# Results file of one (model, mode) combination: <prefix>_<model>_<mode>.csv.
RESULTS_PREFIX = "probe_metrics"

# Columns that identify a probe in the results files.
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


def load_probe_config(path: Union[str, Path] = CONFIG_PATH) -> Dict[str, Any]:
    """
    The probe section of args.yaml as one dict: its data and train keys plus
    metrics, validated, with dataset, optimizer, and metrics in canonical
    form. model and mode become the lists models and modes (canonical,
    deduplicated); run_config picks one combination of them.
    """
    with open(path, "r", encoding="utf-8") as file:
        section = yaml.safe_load(file)["probe"]

    config = {
        **(section.get("data") or {}),
        **(section.get("train") or {}),
        "metrics": [
            str(name).strip().lower() for name in section.get("metrics") or ["accuracy"]
        ],
    }

    config["dataset"] = str(config["dataset"]).strip().lower()

    if config["dataset"] not in DATASETS:
        raise ValueError(
            f"probe.data.dataset must be one of {DATASETS}, got {config['dataset']!r}."
        )

    config["models"] = as_list(
        [resolve_model(model) for model in as_list(config.pop("model", None) or DEFAULT_MODEL)]
    )
    config["modes"] = as_list(
        [str(mode).strip().lower() for mode in as_list(config.pop("mode", None))]
    )
    unknown_modes = [mode for mode in config["modes"] if mode not in MODE_NOISING]

    if unknown_modes or not config["modes"]:
        raise ValueError(
            f"probe.data.mode must list values of {list(MODE_NOISING)}, got "
            f"{unknown_modes or config['modes']!r}."
        )

    # Seeds the phys2 folds and every dataset's validation split.
    config["cv_seed"] = int(
        DEFAULT_CV_SEED if config.get("cv_seed") is None else config["cv_seed"]
    )

    if config["dataset"] == PHYS2:
        config["cv_folds"] = int(config.get("cv_folds") or DEFAULT_CV_FOLDS)

        if config["cv_folds"] < 2:
            raise ValueError(
                f"probe.data.cv_folds must be at least 2, got {config['cv_folds']}."
            )
    elif not config.get("test_root"):
        raise ValueError("probe.data.test_root must be set for physion_pp.")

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

    load_early_stopping(config)

    return config


def load_early_stopping(config: Dict[str, Any]):
    """
    Validate the early-stopping keys of probe.train in place. early_stopping
    is True when patience is set. metric names loss or a key of METRICS; it
    is scored on the dataset's monitored set (MONITORED_SPLIT: val for
    phys2, test for physion_pp) and becomes <split>_<name>. A val_ or test_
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


def run_config(config: Dict[str, Any], model: str, mode: str) -> Dict[str, Any]:
    """config for probing one (model, mode) combination."""
    return {**config, "model": model, "mode": mode}


def cache_folder_name(config: Dict[str, Any]) -> str:
    """<model>_<mode>, the folder cache_data.output_dir_for writes."""
    return f"{config['model']}_{config['mode']}"


def find_cache_root(root: Union[str, Path], config: Dict[str, Any], split: str) -> Path:
    """
    The <model>_<mode> cache folder under root holding a complete split
    (<split>/metadata.csv): root itself, root/<model>_<mode>, or else a
    folder of that name (any case) at any depth below root. It must be
    unique.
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

    complete = [path for path in candidates if (path / split / METADATA_FILE).is_file()]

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
                f"{root}, but no complete split {split} in it (no "
                f"{split}/{METADATA_FILE}; cache_data.py writes it last)."
            )

        subfolders = sorted(path.name for path in root.iterdir() if path.is_dir())
        raise FileNotFoundError(
            f"No {name} cache folder under {root}. Its subfolders: "
            f"{subfolders or 'none'}. Check probe.data.model and mode."
        )

    return complete[0]


def results_path_for(config: Dict[str, Any]) -> Path:
    """<result_output_root>/<dataset>/probe_metrics_<model>_<mode>.csv."""
    return (
        Path(config["result_output_root"])
        / config["dataset"]
        / f"{RESULTS_PREFIX}_{cache_folder_name(config)}.csv"
    )


def load_splits(
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, Folds, Dict[str, Any]]:
    """
    (metadata of every probed video, folds, cache_config). Physion++ is one
    fold: its readout_data cache (train) and
    test_data cache (test), which must share their settings. IntPhys2's Main
    cache is split into cv_folds scene-grouped folds with cv_seed. With early
    stopping, each fold's train set gives up a validation set (with_validation).
    """
    if config["dataset"] == PHYSION_PP:
        train_df, cache_config = load_cache_metadata(
            find_cache_root(config["train_root"], config, PHYSION_TRAIN_SPLIT),
            PHYSION_TRAIN_SPLIT,
        )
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
    else:
        df, cache_config = load_cache_metadata(
            find_cache_root(config["train_root"], config, PHYS2_SPLIT), PHYS2_SPLIT
        )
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

    if noising != MODE_NOISING[config["mode"]]:
        raise ValueError(
            f"mode {config['mode']} expects a {MODE_NOISING[config['mode']]!r} "
            f"noising cache, but this cache has noising {noising!r}."
        )

    return df, folds, cache_config


def with_validation(
    df: pd.DataFrame, train_index: np.ndarray, config: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    (train, val) indices into df: when early stopping scores a validation
    set (phys2), val_fraction of the train_index videos' scenes, per
    condition, chosen with cv_seed (data.split_by_scene); otherwise all of
    train_index and no validation (physion_pp stops on its test set).
    """
    if not config["early_stopping"] or MONITORED_SPLIT[config["dataset"]] != "val":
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
    _, key_fn = NOISINGS[cache_config["noising"]]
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


def probe_key(row: Union[Dict[str, Any], pd.Series]) -> Tuple[int, int, str]:
    return int(row["noise_level"]), int(row["layer"]), str(row["pooling"])


def append_rows(path: Path, rows: List[Dict[str, Any]]):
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
    must share: num_folds, cv_seed (phys2 folds and validation split), and
    the early-stopping settings (val_fraction only with a validation set).
    """
    columns: Dict[str, Any] = {"num_folds": num_folds}

    if config["dataset"] == PHYS2:
        columns["cv_seed"] = config["cv_seed"]

    if config["early_stopping"]:
        columns.update(
            es_metric=config["metric"],
            patience=config["patience"],
            tolerance=config["tolerance"],
            select_best=config["select_best"],
        )

        if MONITORED_SPLIT[config["dataset"]] == "val":
            columns["val_fraction"] = config["val_fraction"]

    return columns


def prepare_results(
    results_path: Path, config: Dict[str, Any], num_folds: int
) -> set:
    """
    Make results_path's folder and return the probes (PROBE_KEY tuples)
    already in results_path. With overwrite, delete it instead.
    """
    results_path.parent.mkdir(parents=True, exist_ok=True)

    if config["overwrite"] and results_path.is_file():
        results_path.unlink()

    if not results_path.is_file():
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

    return {probe_key(row) for _, row in existing.iterrows()}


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
) -> Dict[str, float]:
    """
    Train a probe on the train_index videos of (videos, dim) features x,
    early-stopped (if early_stopping) on the val_index videos (phys2) or the
    test_index videos (physion_pp), and return num_train, (num_val,)
    num_test, epochs_trained, (best_epoch,) train_<metric>, (val_<metric>,)
    test_<metric>, and test_<metric>_<condition> for every condition in
    condition_names.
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

    return metrics


def train(config: Dict[str, Any]):
    """
    Train one probe per (noise level, layer, pooling) of one (model, mode)
    cache, once per fold, and append its fold-averaged metrics to
    probe_metrics_<model>_<mode>.csv as soon as all its folds are trained.
    Within a noise level, the folds are the outer loop, so progress is
    logged once per fold.
    """
    device = get_device()
    df, folds, cache_config = load_splits(config)
    num_folds = len(folds)

    levels_key, _ = NOISINGS[cache_config["noising"]]
    levels = [int(level) for level in cache_config[levels_key]]
    # Timestep label of each level: the level itself for forward noising,
    # step_timesteps (grid[step + 1]) for inverse noising.
    timesteps = [int(t) for t in cache_config.get("step_timesteps", levels)]
    layers = [int(layer) for layer in cache_config["layers"]]
    poolings = list(cache_config["activation_pooling"])

    results_path = results_path_for(config)
    done = prepare_results(results_path, config, num_folds)

    conditions = df["condition"].to_numpy(dtype=str)
    condition_names = sorted(set(conditions))
    names = metric_names(config)
    cv_columns = run_columns(config, num_folds)

    if num_folds == 1:
        LOGGER.info("%s | %s", config["model"], config["mode"])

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

        for fold, (train_index, val_index, test_index) in enumerate(folds):
            if num_folds > 1:
                LOGGER.info(
                    "%s | %s | fold %d/%d",
                    config["model"],
                    config["mode"],
                    fold + 1,
                    num_folds,
                )

            for layer, pooling in todo:
                x = features[pooling][:, layers.index(layer)].float()
                fold_metrics[(layer, pooling)].append(
                    evaluate_fold(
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
                )

                if fold < num_folds - 1:
                    continue

                # Last fold: the probe is finished, write its row.
                metrics = fold_metrics.pop((layer, pooling))
                identity = {
                    "model": config["model"],
                    "dataset": config["dataset"],
                    "mode": config["mode"],
                    "noising": cache_config["noising"],
                    "noise_level": level,
                    "timestep": timestep,
                    "layer": layer,
                    "pooling": pooling,
                    "feature_dim": x.shape[1],
                }

                append_rows(
                    results_path,
                    [{**identity, **cv_columns, **summarize_folds(metrics, names)}],
                )


def main():
    config = load_probe_config()
    combinations = [(model, mode) for model in config["models"] for mode in config["modes"]]
    failed = []

    for model, mode in combinations:
        combo = run_config(config, model, mode)

        try:
            train(combo)
        except Exception:
            LOGGER.exception("%s | %s failed; continuing.", model, mode)
            failed.append(cache_folder_name(combo))

    if failed:
        raise RuntimeError(
            f"{len(failed)} of {len(combinations)} combinations failed: {failed}. "
            "See the errors above."
        )


if __name__ == "__main__":
    main()
