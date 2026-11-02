#!/usr/bin/env python3

"""
Train and evaluate a linear probe that predicts possible (1) vs. impossible
(0) IntPhys2 videos from cached CogVideoX activations.

Each run handles one probe, for one (noising_timestep, layer). mode="train"
fits it on the mean-pooled activations of the training_seed noise draw over
the train split. mode="eval" runs the saved probe on the test split once per
testing_seeds noise draw. The split is by scene (data.split_by_scene), so
train and test share no scene; it must match between train and eval.

Activations come from the cache written by cache_latents.py (format in
data.py, codebase root) and are read once into memory, so the cache files
are not re-read every epoch.

Settings are in the config inside main(). The probe checkpoint and its
eval results CSV are written to output_dir.

    python gaussian_probe.py
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from utils import LOGGER, get_device

# data.py lives at the codebase root. Appended so this directory's modules
# (utils, ...) keep priority.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from data import (  # noqa: E402
    CachedIntPhys2Dataset,
    load_cache_metadata,
    split_by_scene,
)


OPTIMIZERS = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "sgd": torch.optim.SGD,
}

NUM_CLASSES = 2

MODES = ("train", "eval")

# Settings that define the train/test split; eval refuses a checkpoint
# trained on a different split.
SPLIT_KEYS = ("cached_data_root", "split", "train_subset_fraction", "split_seed")


class LinearProbe(nn.Module):
    """
    Linear classifier over standardized activations. mean and std are
    buffers, so the checkpoint's state_dict holds everything eval needs.
    """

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


def probe_name(config: Dict[str, Any]) -> str:
    return f"probe_t{int(config['noising_timestep'])}_layer{int(config['layer'])}"


def load_split(
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Read the cache metadata and split its videos into train and test."""
    df, cache_config = load_cache_metadata(config["cached_data_root"], config["split"])

    if cache_config.get("pooling") != "mean":
        raise ValueError(
            f"Linear probes need mean-pooled (dim,) activations; this cache "
            f"uses pooling={cache_config.get('pooling')!r}."
        )

    train_df, test_df = split_by_scene(
        df,
        test_fraction=1.0 - config["train_subset_fraction"],
        seed=config["split_seed"],
    )

    return train_df, test_df, cache_config


def load_features(
    df: pd.DataFrame,
    cache_config: Dict[str, Any],
    config: Dict[str, Any],
    seeds: Union[int, List[int]],
    desc: str,
) -> Tuple[CachedIntPhys2Dataset, torch.Tensor, torch.Tensor]:
    """
    Read the noising_timestep, layer activations of every video in df once.
    features is float32 (videos, dim) for one seed or (videos, seeds, dim)
    for a list of seeds; labels is (videos,).
    """
    dataset = CachedIntPhys2Dataset(
        df,
        cache_config,
        feature="activations",
        timesteps=int(config["noising_timestep"]),
        layers=int(config["layer"]),
        seeds=seeds,
    )
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        shuffle=False,
    )

    features, labels = [], []

    for feature, label in tqdm(loader, desc=desc):
        features.append(feature.float())
        labels.append(label)

    return dataset, torch.cat(features), torch.cat(labels)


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


def train_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    config: Dict[str, Any],
    device: str,
) -> LinearProbe:
    """
    Train the probe on (videos, dim) features. Logs the average
    cross-entropy and the running accuracy (correct predictions over the
    epoch's batches, as the weights update) at the end of each epoch.
    """
    torch.manual_seed(config["probe_seed"])

    probe = LinearProbe(features.shape[1])

    if config["standardize"]:
        probe.fit_standardization(features)

    probe.to(device)

    optimizer = OPTIMIZERS[config["optimizer"]](
        probe.parameters(), lr=config["learning_rate"]
    )
    loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(config["probe_seed"]),
    )

    for epoch in range(1, config["epochs"] + 1):
        probe.train()
        total_loss, correct, seen = 0.0, 0, 0

        for x, y in loader:
            x, y = x.to(device), y.to(device)

            logits = probe(x)
            loss = F.cross_entropy(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            seen += len(y)

        LOGGER.info(
            "Epoch %d/%d | loss %.4f | running acc %.4f",
            epoch,
            config["epochs"],
            total_loss / seen,
            correct / seen,
        )

    return probe.cpu()


@torch.no_grad()
def predict(
    probe: LinearProbe,
    features: torch.Tensor,
    batch_size: int,
    device: str,
) -> torch.Tensor:
    """Logits (videos, NUM_CLASSES) of (videos, dim) features, on CPU."""
    probe.eval()

    return torch.cat(
        [probe(x.to(device)).cpu() for x in features.split(batch_size)]
    )


def train(config: Dict[str, Any]):
    """Train the probe on training_seed activations and save it."""
    if config["optimizer"] not in OPTIMIZERS:
        raise ValueError(
            f"optimizer must be one of {list(OPTIMIZERS)}, got {config['optimizer']!r}."
        )

    device = get_device()
    train_df, _, cache_config = load_split(config)

    dataset, features, labels = load_features(
        train_df,
        cache_config,
        config,
        seeds=int(config["training_seed"]),
        desc="Loading train activations",
    )
    log_labels("train", dataset.metadata)
    LOGGER.info(
        "Training probe: timestep %d, layer %d, seed %d, features %s",
        config["noising_timestep"],
        config["layer"],
        config["training_seed"],
        tuple(features.shape),
    )

    probe = train_probe(features, labels, config, device)

    path = Path(config["output_dir"]) / f"{probe_name(config)}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": probe.state_dict(),
            "dim": features.shape[1],
            "config": config,
        },
        path,
    )
    LOGGER.info("Saved probe to: %s", path)


def evaluate(config: Dict[str, Any]):
    """
    Evaluate the saved probe on the test split for each testing seed:
    cross-entropy, accuracy, and accuracy per condition.
    """
    path = Path(config["output_dir"]) / f"{probe_name(config)}.pt"

    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run with mode='train' first.")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    mismatched = [
        key for key in SPLIT_KEYS if checkpoint["config"].get(key) != config[key]
    ]

    if mismatched:
        raise ValueError(
            f"{path} was trained on a different split ({', '.join(mismatched)} "
            f"differ); retrain or match the config."
        )

    device = get_device()
    _, test_df, cache_config = load_split(config)
    seeds = [int(seed) for seed in config["testing_seeds"]]

    dataset, features, labels = load_features(
        test_df,
        cache_config,
        config,
        seeds=seeds,
        desc="Loading test activations",
    )
    log_labels("test", dataset.metadata)

    probe = LinearProbe(checkpoint["dim"])
    probe.load_state_dict(checkpoint["state_dict"])
    probe.to(device)

    conditions = dataset.metadata["condition"]
    condition_masks = {
        condition: torch.tensor((conditions == condition).to_numpy())
        for condition in sorted(conditions.unique())
    }

    rows = []

    for s_index, seed in enumerate(seeds):
        logits = predict(probe, features[:, s_index], config["batch_size"], device)
        correct = (logits.argmax(dim=1) == labels).float()

        row = {
            "timestep": int(config["noising_timestep"]),
            "layer": int(config["layer"]),
            "training_seed": int(checkpoint["config"]["training_seed"]),
            "seed": seed,
            "loss": F.cross_entropy(logits, labels).item(),
            "accuracy": correct.mean().item(),
        }

        for condition, mask in condition_masks.items():
            row[f"acc_{condition}"] = correct[mask].mean().item()

        LOGGER.info(
            "Seed %d | loss %.4f | acc %.4f", seed, row["loss"], row["accuracy"]
        )
        rows.append(row)

    results = pd.DataFrame(rows)
    LOGGER.info(
        "Timestep %d, layer %d | acc %.4f +- %.4f over seeds %s",
        config["noising_timestep"],
        config["layer"],
        results["accuracy"].mean(),
        results["accuracy"].std(ddof=0),
        seeds,
    )

    results_path = Path(config["output_dir"]) / f"{probe_name(config)}_eval.csv"
    results.to_csv(results_path, index=False)
    LOGGER.info("Saved results to: %s", results_path)


def main():
    config = dict(
        #training
        epochs=50,
        learning_rate=0.001,
        batch_size=32,
        # adam, adamw, or sgd.
        optimizer="adam",
        # possible values are 'train' and 'eval'; if 'train', the model will be trained; otherwise, it will only be evaluated
        mode = 'train',
        # Seeds probe initialization and batch shuffling.
        probe_seed=0,
        # Standardize each feature with the training mean and std.
        standardize=True,
        # Probe checkpoint and eval results CSV.
        output_dir=str(Path(__file__).with_name("probes")),

        #data
        # Noise seed of the training activations.
        training_seed=0,
        # Noise seeds of the test activations, each evaluated separately.
        testing_seeds=[0, 1, 2, 3],
        # cache_root of cache_latents.py, holding <split>/.
        cached_data_root=str(Path(__file__).resolve().parents[2] / "cache"),
        split="Main",
        # Fraction of scenes used for training; the rest form the test set.
        train_subset_fraction=0.7,
        # Seeds the scene split; must match between train and eval.
        split_seed=42,
        noising_timestep=300,
        layer = 10,
        # DataLoader workers that read the cache files.
        num_workers=0,
    )

    if config["mode"] not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {config['mode']!r}.")

    if config["mode"] == "train":
        train(config)
    else:
        evaluate(config)

    LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
