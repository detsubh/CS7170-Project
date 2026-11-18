#!/usr/bin/env python3

"""
Train and evaluate a linear probe that predicts possible (1) vs. impossible
(0) IntPhys2 videos from cached CogVideoX activations.

mode="train" fits one probe per (timestep, layer, seed) in noising_timesteps
x layers x seeds, each independently on the mean-pooled activations of that
seed's noise draw over the train split, and saves each one. mode="eval"
requires every one of those probes and runs each on the test split at every
seed. The split is by scene (data.split_by_scene), so train and test share
no scene; it must match between train and eval.

Activations come from the cache written by cache_data.py, mode fw_noised (format in
data.py, codebase root) and are read once into memory, so the cache files
are not re-read every epoch.

eval writes probe_eval.csv: loss, accuracy, and ROC AUC, overall and per
condition, for every (timestep, layer, train seed, test seed), then their
mean and std per (timestep, layer) over the same-seed pairs (train seed ==
test seed) and over the cross-seed pairs (train seed != test seed). The
cosine similarity between the test activations of every pair of seeds,
unrelated to the probes, goes to seed_cosine_similarity.csv.

Settings are in the config inside main(). Probe checkpoints and both eval
CSVs are written to output_dir.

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

# eval settings: probe tested on its training seed, or on another seed.
SAME_SEED = "same_seed"
CROSS_SEED = "cross_seed"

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
    """File stem of the probe, e.g. probe_t300_layer10_tr_seed_0."""
    return (
        f"probe_t{int(config['noising_timestep'])}_layer{int(config['layer'])}"
        f"_tr_seed_{int(config['training_seed'])}"
    )


def make_probe_config(
    config: Dict[str, Any], timestep: int, layer: int, seed: int
) -> Dict[str, Any]:
    """config plus the noising_timestep, layer, and training_seed of one probe."""
    return dict(config, noising_timestep=timestep, layer=layer, training_seed=seed)


def probe_selection(config: Dict[str, Any]) -> Dict[str, List[int]]:
    """The timesteps, layers, and seeds of every probe, as load_features args."""
    return dict(
        timesteps=[int(timestep) for timestep in config["noising_timesteps"]],
        layers=[int(layer) for layer in config["layers"]],
        seeds=[int(seed) for seed in config["seeds"]],
    )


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
    timesteps: Union[int, List[int]],
    layers: Union[int, List[int]],
    seeds: Union[int, List[int]],
    desc: str,
) -> Tuple[CachedIntPhys2Dataset, torch.Tensor, torch.Tensor]:
    """
    Read the selected activations of every video in df once. features is
    float32 (videos, [timesteps,] [layers,] [seeds,] dim): a list keeps its
    dimension, an int drops it. labels is (videos,).
    """
    dataset = CachedIntPhys2Dataset(
        df,
        cache_config,
        feature="activations",
        timesteps=timesteps,
        layers=layers,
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
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    config: Dict[str, Any],
    device: str,
) -> LinearProbe:
    """
    Train the probe on (videos, dim) features. After the last epoch, logs
    its average cross-entropy and running accuracy (correct predictions over
    the epoch's batches, as the weights update), with the loss and accuracy
    on (videos, dim) test_features of the same seed.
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

    for _ in range(config["epochs"]):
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

    test_logits = predict(probe, test_features, config["batch_size"], device)
    test_loss = F.cross_entropy(test_logits, test_labels).item()
    test_acc = (test_logits.argmax(dim=1) == test_labels).float().mean().item()

    LOGGER.info(
        "t=%d layer=%d seed=%d | epoch %d/%d | loss %.4f | acc %.4f | "
        "test loss %.4f | test acc %.4f",
        config["noising_timestep"],
        config["layer"],
        config["training_seed"],
        config["epochs"],
        config["epochs"],
        total_loss / seen,
        correct / seen,
        test_loss,
        test_acc,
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


def seed_cosine_similarity(features: torch.Tensor) -> torch.Tensor:
    """
    (seeds, seeds) cosine similarity between the activations of every pair
    of seeds in (videos, seeds, dim) features, averaged over videos. The
    features are first centered by their mean over all videos and seeds.
    """
    centered = features - features.flatten(0, 1).mean(dim=0)
    normed = F.normalize(centered, dim=-1)

    return torch.einsum("nsd,ntd->st", normed, normed) / features.shape[0]


def train(config: Dict[str, Any]):
    """
    Train and save one probe per (timestep, layer, seed) in noising_timesteps
    x layers x seeds, each on that seed's train activations and reported on
    that seed's test activations.
    """
    if config["optimizer"] not in OPTIMIZERS:
        raise ValueError(
            f"optimizer must be one of {list(OPTIMIZERS)}, got {config['optimizer']!r}."
        )

    if config["epochs"] < 1:
        raise ValueError(f"epochs must be at least 1, got {config['epochs']}.")

    device = get_device()
    train_df, test_df, cache_config = load_split(config)
    selection = probe_selection(config)

    # (videos, timesteps, layers, seeds, dim), each cache file read once.
    dataset, features, labels = load_features(
        train_df, cache_config, config, **selection, desc="Loading train activations"
    )
    log_labels("train", dataset.metadata)

    # Only reported after training; the saved probe is the last epoch's.
    test_dataset, test_features, test_labels = load_features(
        test_df, cache_config, config, **selection, desc="Loading test activations"
    )
    log_labels("test", test_dataset.metadata)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    for t_index, timestep in enumerate(selection["timesteps"]):
        for l_index, layer in enumerate(selection["layers"]):
            for s_index, seed in enumerate(selection["seeds"]):
                # The keys eval reads, so each checkpoint names its probe.
                probe_config = make_probe_config(config, timestep, layer, seed)
                index = (slice(None), t_index, l_index, s_index)

                probe = train_probe(
                    features[index].contiguous(),
                    labels,
                    test_features[index].contiguous(),
                    test_labels,
                    probe_config,
                    device,
                )

                path = output_dir / f"{probe_name(probe_config)}.pt"
                torch.save(
                    {
                        "state_dict": probe.state_dict(),
                        "dim": features.shape[-1],
                        "config": probe_config,
                    },
                    path,
                )
                LOGGER.info("Saved probe to: %s", path)

    LOGGER.info(
        "Trained %d probes in %s",
        len(selection["timesteps"]) * len(selection["layers"]) * len(selection["seeds"]),
        output_dir,
    )


def evaluate(config: Dict[str, Any]):
    """
    Evaluate every probe in noising_timesteps x layers x seeds, all of which
    must be saved, on the test split at every seed. Writes probe_eval.csv:
    one row per (timestep, layer, train seed, test seed) with cross-entropy,
    accuracy, and ROC AUC, overall and per condition, then their mean and std
    per (timestep, layer) over the same-seed pairs and, pooled over train
    seeds, the cross-seed pairs. Writes the cosine similarity of the test
    activations between seeds to seed_cosine_similarity.csv.
    """
    selection = probe_selection(config)
    timesteps, layers, seeds = (
        selection["timesteps"],
        selection["layers"],
        selection["seeds"],
    )
    output_dir = Path(config["output_dir"])

    # Check every probe before reading any activations.
    paths = {
        (timestep, layer, seed): output_dir
        / f"{probe_name(make_probe_config(config, timestep, layer, seed))}.pt"
        for timestep in timesteps
        for layer in layers
        for seed in seeds
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(paths)} probes are missing; run with "
            f"mode='train' first:\n" + "\n".join(missing)
        )

    checkpoints = {
        key: torch.load(path, map_location="cpu", weights_only=True)
        for key, path in paths.items()
    }
    mismatched = [
        str(paths[key])
        for key, checkpoint in checkpoints.items()
        if any(checkpoint["config"].get(k) != config[k] for k in SPLIT_KEYS)
    ]

    if mismatched:
        raise ValueError(
            f"{len(mismatched)} probes were trained on a different split "
            f"({', '.join(SPLIT_KEYS)} must match); retrain or match the "
            f"config:\n" + "\n".join(mismatched)
        )

    device = get_device()
    _, test_df, cache_config = load_split(config)

    # (videos, timesteps, layers, seeds, dim), each cache file read once.
    dataset, features, labels = load_features(
        test_df, cache_config, config, **selection, desc="Loading test activations"
    )
    log_labels("test", dataset.metadata)

    conditions = dataset.metadata["condition"]
    condition_masks = {
        condition: torch.tensor((conditions == condition).to_numpy())
        for condition in sorted(conditions.unique())
    }

    rows, similarities = [], []

    for t_index, timestep in enumerate(timesteps):
        for l_index, layer in enumerate(layers):
            for train_seed in seeds:
                checkpoint = checkpoints[(timestep, layer, train_seed)]
                probe = LinearProbe(checkpoint["dim"])
                probe.load_state_dict(checkpoint["state_dict"])
                probe.to(device)

                for s_index, test_seed in enumerate(seeds):
                    logits = predict(
                        probe,
                        features[:, t_index, l_index, s_index],
                        config["batch_size"],
                        device,
                    )
                    correct = (logits.argmax(dim=1) == labels).float()
                    # Logit margin for possible: ranks like its softmax
                    # probability, without ties from probabilities at 1.
                    scores = logits[:, 1] - logits[:, 0]

                    row = {
                        "timestep": timestep,
                        "layer": layer,
                        "setting": SAME_SEED if train_seed == test_seed else CROSS_SEED,
                        "statistic": "value",
                        "train_seed": train_seed,
                        "test_seed": test_seed,
                        "loss": F.cross_entropy(logits, labels).item(),
                        "accuracy": correct.mean().item(),
                        "auroc": roc_auc(scores, labels),
                    }

                    for condition, mask in condition_masks.items():
                        row[f"acc_{condition}"] = correct[mask].mean().item()
                        row[f"auroc_{condition}"] = roc_auc(
                            scores[mask], labels[mask]
                        )

                    rows.append(row)

            similarity = seed_cosine_similarity(features[:, t_index, l_index])

            for a_index, seed_a in enumerate(seeds):
                for b_index, seed_b in enumerate(seeds):
                    similarities.append(
                        {
                            "timestep": timestep,
                            "layer": layer,
                            "seed_a": seed_a,
                            "seed_b": seed_b,
                            "cosine_similarity": similarity[a_index, b_index].item(),
                        }
                    )

    results = pd.DataFrame(rows)
    metrics = list(results.columns[results.columns.get_loc("loss"):])

    # Mean and std per (timestep, layer) and setting, as the last rows.
    summary = []

    for (timestep, layer, setting), group in results.groupby(
        ["timestep", "layer", "setting"], sort=False
    ):
        for statistic, values in (
            ("mean", group[metrics].mean()),
            ("std", group[metrics].std(ddof=0)),
        ):
            summary.append(
                {
                    "timestep": timestep,
                    "layer": layer,
                    "setting": setting,
                    "statistic": statistic,
                    **values.to_dict(),
                }
            )

    summary = pd.DataFrame(summary)

    for (timestep, layer), group in summary.groupby(["timestep", "layer"], sort=False):
        stats = group.set_index(["setting", "statistic"])

        def describe(setting: str) -> str:
            if (setting, "mean") not in stats.index:
                return "n/a"

            mean, std = stats.loc[(setting, "mean")], stats.loc[(setting, "std")]
            return (
                f"acc {mean['accuracy']:.4f} +- {std['accuracy']:.4f}, "
                f"auroc {mean['auroc']:.4f} +- {std['auroc']:.4f}"
            )

        LOGGER.info(
            "t=%d layer=%d | same seed %s | cross seed %s",
            timestep,
            layer,
            describe(SAME_SEED),
            describe(CROSS_SEED),
        )

    LOGGER.info(
        "Summary over seeds:\n%s",
        summary.to_string(index=False, float_format="%.4f"),
    )

    results = pd.concat([results, summary], ignore_index=True)
    # Summary rows leave the seeds empty; keep the others as ints.
    results[["train_seed", "test_seed"]] = results[["train_seed", "test_seed"]].astype(
        "Int64"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "probe_eval.csv"
    results.to_csv(results_path, index=False)
    LOGGER.info("Saved results to: %s", results_path)

    similarities = pd.DataFrame(similarities)
    between_seeds = similarities[similarities["seed_a"] != similarities["seed_b"]]

    if len(between_seeds):
        LOGGER.info(
            "Mean cosine similarity of centered test activations between "
            "different seeds, averaged over videos:\n%s",
            between_seeds.groupby(["timestep", "layer"])["cosine_similarity"]
            .mean()
            .to_string(float_format="%.4f"),
        )

    similarity_path = output_dir / "seed_cosine_similarity.csv"
    similarities.to_csv(similarity_path, index=False)
    LOGGER.info("Saved seed cosine similarity to: %s", similarity_path)


def main():
    config = dict(
        #training
        epochs=200,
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
        # Probe checkpoints, probe_eval.csv, and seed_cosine_similarity.csv.
        output_dir=str(Path(__file__).with_name("probes")),

        #data
        # Noise seeds; train fits one probe per timestep x layer x seed.
        seeds = [0, 1, 2, 3],
        # cache_root of cache_data.py (fw_noised), holding <split>/.
        cached_data_root=r"/scratch/de.t/7170/cached_data/",
        split="Main",
        # Fraction of scenes used for training; the rest form the test set.
        train_subset_fraction=0.7,
        # Seeds the scene split; must match between train and eval.
        split_seed=42,
        noising_timesteps=[300, 800],
        layers=[10, 18],
        # DataLoader workers that read the cache files.
        num_workers=1,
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
