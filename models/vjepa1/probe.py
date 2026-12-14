#!/usr/bin/env python3

"""
Train and evaluate possible-vs-impossible linear probes on the V-JEPA (v1)
cache written by cache_features.py (one probe per layer).

Set mode="train" in main(), then rerun with mode="eval". The scene split
depends only on the metadata and split_seed.

    python probe.py
"""

import sys
from pathlib import Path

from cache_features import NO_SEED, NO_TIMESTEP

# gaussian_probe.py's `from utils import ...` resolves to this directory's
# utils.py, which comes first on sys.path.
sys.path.append(str(Path(__file__).resolve().parents[1] / "DiTs"))

import gaussian_probe  # noqa: E402


def main():
    config = dict(
        # training
        epochs=200,
        learning_rate=0.001,
        batch_size=32,
        # adam, adamw, or sgd.
        optimizer="adam",
        # 'train' fits and saves the probes; 'eval' tests the saved probes.
        mode="train",
        # Seeds probe initialization and batch shuffling.
        probe_seed=0,
        # Standardize each feature with the training mean and std.
        standardize=True,
        # Probe checkpoints, probe_eval.csv, probe_scores.csv, and
        # probe_surprise.csv (chunk runs add a _chunks3 suffix).
        output_dir=str(Path(__file__).with_name("probes")),

        # data
        # Placeholders: the encoder has no noise seed or timestep.
        seeds=[NO_SEED],
        noising_timesteps=[NO_TIMESTEP],
        # cache_root of cache_features.py, holding <split>/.
        cached_data_root=r"/scratch/de.t/7170/cached_data_vjepa1/",
        split="Main",
        train_subset_fraction=0.7,
        split_seed=42,
        # Subset of the cached layers (ViT-L: 0-23).
        layers=list(range(24)),
        # DataLoader workers that read the cache files.
        num_workers=1,

        # features: pooling variant "mean" or "chunks". Both come from the
        # same time-pooled cache; run train + eval per variant.
        feature_pooling="mean",
        # chunks only: the 8 temporal slices are split into 3 groups (3/3/2).
        num_chunks=3,
        chunk_drop_first=False,
        # Groups of matched possible/impossible videos for the paired
        # surprise (probe_surprise*.csv): SceneIndex or scene.
        pair_by="SceneIndex",
    )

    if config["mode"] not in gaussian_probe.MODES:
        raise ValueError(
            f"mode must be one of {gaussian_probe.MODES}, got {config['mode']!r}."
        )

    if config["mode"] == "train":
        gaussian_probe.train(config)
    else:
        gaussian_probe.evaluate(config)

    gaussian_probe.LOGGER.info("Finished successfully.")


if __name__ == "__main__":
    main()
