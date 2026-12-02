#!/usr/bin/env python3

"""
Train linear probes that predict possible (1) vs. impossible (0) videos from
the pooled Transformer activations cached by cache_data.py.

One probe is trained, independently, for every (noise level, layer,
pooling) of the cache: every noise_timesteps value (fw_noised) or
noise_level_steps value (inv_noised), every cached Transformer block, and
every activation_pooling. mean activations are (1920,); spatial_mean
activations, (3, 1920), are flattened to (5760,) before the linear layer.
With standardize (default True), each probe standardizes its features with
the train mean and std.

Data (probe.data in args.yaml): the cache folder <model>_<mode> (e.g.
CogVideoX-2b_inv_noised, as cache_data.py names it) is searched for under
train_root and test_root: the root itself, its direct subfolder, or a
folder at any depth below it, which must be unique.
    phys2       <model>_<mode>/Main under train_root, split by scene
                (data.split_by_scene) with train_fraction and
                train_test_split_seed; test_root is unused.
    physion_pp  train on <model>_<mode>/readout_data under train_root, test
                on <model>_<mode>/test_data under test_root (Physion++'s own
                split); train_fraction and train_test_split_seed are unused.
The cache format is defined in data.py (codebase root). Each cache file is
read once per noise level, memory-mapped so only that level's activations
are loaded. Progress is logged per noise level and per probe, with no
progress bars, so it reads well in log files.

probe.metrics may hold accuracy, precision, recall, f1, and auroc; precision,
recall, and f1 are macro averages over the two classes. They and the
cross-entropy are computed on the train and test sets, and on the test set
per condition (the category for Physion++). One row per probe is appended
to <result_output_root>/<dataset>/<model>_<mode>/probe_metrics.csv as soon
as it is trained; with overwrite False, probes already in that file are
skipped, so an interrupted run resumes.

Settings are in the probe section of args.yaml.

    python probe.py
"""

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple, Union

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

RESULTS_FILE = "probe_metrics.csv"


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


def macro_metric(index: int) -> Callable[[torch.Tensor, torch.Tensor], float]:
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


def compute_metrics(
    logits: torch.Tensor, labels: torch.Tensor, names: List[str]
) -> Dict[str, float]:
    """Cross-entropy loss and every metric in names."""
    return {
        "loss": F.cross_entropy(logits, labels).item(),
        **{name: METRICS[name](logits, labels) for name in names},
    }


def format_metrics(metrics: Dict[str, float]) -> str:
    return " ".join(f"{name} {value:.4f}" for name, value in metrics.items())


# ---------------------------------------------------------------------------
# Config and data
# ---------------------------------------------------------------------------


def load_probe_config(path: Union[str, Path] = CONFIG_PATH) -> Dict[str, Any]:
    """
    The probe section of args.yaml as one dict: its data and train keys plus
    metrics, validated, with dataset, model, optimizer, and metrics in
    canonical form.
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

    if config["mode"] not in MODE_NOISING:
        raise ValueError(
            f"probe.data.mode must be one of {list(MODE_NOISING)}, got {config['mode']!r}."
        )

    config["model"] = resolve_model(config.get("model") or DEFAULT_MODEL)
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

    return config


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

    LOGGER.info("Using %s cache: %s", split, complete[0])

    return complete[0]


def results_dir_for(config: Dict[str, Any]) -> Path:
    """<result_output_root>/<dataset>/<model>_<mode>."""
    return (
        Path(config["result_output_root"])
        / config["dataset"]
        / f"{config['model']}_{config['mode']}"
    )


def load_splits(
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    (train metadata, test metadata, cache_config). Physion++ uses its
    readout_data and test_data caches, which must share their settings;
    IntPhys2's Main cache is split by scene.
    """
    if config["dataset"] == PHYSION_PP:
        if not config.get("test_root"):
            raise ValueError("probe.data.test_root must be set for physion_pp.")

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

        LOGGER.info(
            "physion_pp: training on %s, testing on %s; train_fraction and "
            "train_test_split_seed are unused.",
            PHYSION_TRAIN_SPLIT,
            PHYSION_TEST_SPLIT,
        )
    else:
        df, cache_config = load_cache_metadata(
            find_cache_root(config["train_root"], config, PHYS2_SPLIT), PHYS2_SPLIT
        )
        train_df, test_df = split_by_scene(
            df,
            test_fraction=1.0 - float(config["train_fraction"]),
            seed=int(config["train_test_split_seed"]),
        )

    noising = cache_config.get("noising")

    if noising != MODE_NOISING[config["mode"]]:
        raise ValueError(
            f"mode {config['mode']} expects a {MODE_NOISING[config['mode']]!r} "
            f"noising cache, but this cache has noising {noising!r}."
        )

    return train_df, test_df, cache_config


def log_labels(name: str, metadata: pd.DataFrame):
    """Log a split's size and label balance (the majority-class baseline)."""
    counts = metadata["label"].value_counts().sort_index()

    LOGGER.info(
        "%s: %d videos, %d scenes, labels %s, majority-class acc %.4f",
        name,
        len(metadata),
        metadata["scene"].nunique(),
        counts.to_dict(),
        counts.max() / len(metadata),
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
# Training
# ---------------------------------------------------------------------------


def train_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    config: Dict[str, Any],
    device: str,
) -> LinearProbe:
    """
    Train a probe on float32 (videos, dim) features for epochs epochs of
    shuffled batch_size minibatches, standardized with features' mean and
    std if standardize. The data stays on device throughout.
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
    probe.train()

    for _ in range(config["epochs"]):
        for batch in torch.randperm(len(labels), generator=generator).split(
            config["batch_size"]
        ):
            batch = batch.to(device)
            loss = F.cross_entropy(probe(features[batch]), labels[batch])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return probe.cpu()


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


def train(config: Dict[str, Any]):
    """
    Train one probe per (noise level, layer, pooling) of the cache and
    append its metrics to probe_metrics.csv as soon as it is trained.
    """
    device = get_device()
    train_df, test_df, cache_config = load_splits(config)
    log_labels("train", train_df)
    log_labels("test", test_df)

    levels_key, _ = NOISINGS[cache_config["noising"]]
    levels = [int(level) for level in cache_config[levels_key]]
    # Timestep label of each level: the level itself for forward noising,
    # step_timesteps (grid[step + 1]) for inverse noising.
    timesteps = [int(t) for t in cache_config.get("step_timesteps", levels)]
    layers = [int(layer) for layer in cache_config["layers"]]
    poolings = list(cache_config["activation_pooling"])
    total = len(levels) * len(layers) * len(poolings)

    results_dir = results_dir_for(config)
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / RESULTS_FILE

    done, header = set(), None

    if results_path.is_file():
        if config["overwrite"]:
            results_path.unlink()
            LOGGER.info("overwrite=True: replacing %s.", results_path)
        else:
            existing = pd.read_csv(results_path)
            header = list(existing.columns)
            done = set(
                zip(
                    existing["noise_level"].astype(int),
                    existing["layer"].astype(int),
                    existing["pooling"].astype(str),
                )
            )
            LOGGER.info(
                "overwrite=False: %d of %d probes already in %s; skipping them.",
                len(done),
                total,
                results_path,
            )

    conditions = test_df["condition"]
    condition_masks = {
        condition: torch.tensor((conditions == condition).to_numpy())
        for condition in sorted(conditions.unique())
    }

    LOGGER.info(
        "%d probes: %d noise levels %s x %d layers x poolings %s, %d epochs each.",
        total,
        len(levels),
        levels,
        len(layers),
        poolings,
        config["epochs"],
    )

    trained = 0
    level_name = "step" if cache_config["noising"] == "inverse" else "timestep"

    for l_number, (level, timestep) in enumerate(zip(levels, timesteps), start=1):
        scenario = f"Noise level {l_number}/{len(levels)}: {level_name} {level} (t={timestep})"
        todo = [
            (layer, pooling)
            for layer in layers
            for pooling in poolings
            if (level, layer, pooling) not in done
        ]

        if not todo:
            LOGGER.info("%s | all probes already done, skipping.", scenario)
            continue

        LOGGER.info(
            "%s | loading activations of %d train / %d test videos",
            scenario,
            len(train_df),
            len(test_df),
        )

        # Each cache file is read once per level, for train and test.
        train_features, train_labels = load_level_features(
            train_df, cache_config, level, config
        )
        test_features, test_labels = load_level_features(
            test_df, cache_config, level, config
        )

        LOGGER.info(
            "%s | training %d probes (layers %s x poolings %s)",
            scenario,
            len(todo),
            sorted({layer for layer, _ in todo}),
            sorted({pooling for _, pooling in todo}),
        )

        for layer, pooling in todo:
            l_index = layers.index(layer)
            x_train = train_features[pooling][:, l_index].float()
            x_test = test_features[pooling][:, l_index].float()

            LOGGER.info(
                "[%d/%d] Training probe: level=%d (t=%d) layer=%d pooling=%s (dim %d)",
                len(done) + trained + 1,
                total,
                level,
                timestep,
                layer,
                pooling,
                x_train.shape[1],
            )
            probe = train_probe(x_train, train_labels, config, device)
            train_logits = predict(probe, x_train, config["batch_size"], device)
            test_logits = predict(probe, x_test, config["batch_size"], device)

            train_metrics = compute_metrics(train_logits, train_labels, config["metrics"])
            test_metrics = compute_metrics(test_logits, test_labels, config["metrics"])

            row = {
                "model": config["model"],
                "dataset": config["dataset"],
                "mode": config["mode"],
                "noising": cache_config["noising"],
                "noise_level": level,
                "timestep": timestep,
                "layer": layer,
                "pooling": pooling,
                "feature_dim": x_train.shape[1],
                "num_train": len(train_labels),
                "num_test": len(test_labels),
                **{f"train_{name}": value for name, value in train_metrics.items()},
                **{f"test_{name}": value for name, value in test_metrics.items()},
            }

            for condition, mask in condition_masks.items():
                for name, value in compute_metrics(
                    test_logits[mask], test_labels[mask], config["metrics"]
                ).items():
                    row[f"test_{name}_{condition}"] = value

            if header is None:
                header = list(row)
                pd.DataFrame([row]).to_csv(results_path, index=False)
            elif list(row) != header:
                raise ValueError(
                    f"{results_path} has different columns (other metrics or "
                    "conditions); set overwrite: True to start it over."
                )
            else:
                pd.DataFrame([row]).to_csv(
                    results_path, mode="a", header=False, index=False
                )

            trained += 1
            LOGGER.info(
                "[%d/%d] level=%d (t=%d) layer=%d pooling=%s | train %s | test %s",
                len(done) + trained,
                total,
                level,
                timestep,
                layer,
                pooling,
                format_metrics(train_metrics),
                format_metrics(test_metrics),
            )

    LOGGER.info(
        "Trained %d probes (%d skipped as already done); metrics in %s",
        trained,
        len(done),
        results_path,
    )


def main():
    config = load_probe_config()
    LOGGER.info(
        "Probing %s %s activations of %s | searching for %s under train root "
        "%s and test root %s | results in %s",
        config["dataset"],
        config["mode"],
        config["model"],
        cache_folder_name(config),
        config["train_root"],
        config["test_root"]
        if config["dataset"] == PHYSION_PP
        else "(unused: scene split of the train cache)",
        results_dir_for(config),
    )

    train(config)

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
