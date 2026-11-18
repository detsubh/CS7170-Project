#!/usr/bin/env python3

"""
Train and evaluate possible-vs-impossible linear probes on the VideoMAEv2
cache written by cache_features.py.

This reuses models/cvx/gaussian_probe.py unchanged and only supplies a
VideoMAEv2 config: the cache has a single placeholder timestep and seed (0),
so there is one probe per layer, and the cross-seed results and
seed_cosine_similarity.csv are trivial.

Keep train_subset_fraction and split_seed equal to the CogVideoX probe
config: the split depends only on the metadata and split_seed, so all
models are then trained and tested on the same scenes.

    python probe.py   # mode="train", then rerun with mode="eval"
"""

import sys
from pathlib import Path

from cache_features import NO_SEED, NO_TIMESTEP

# gaussian_probe.py's `from utils import LOGGER, get_device` resolves to this
# directory's utils.py (it comes first on sys.path), so cvx's diffusers-based
# utils is never imported.
sys.path.append(str(Path(__file__).resolve().parents[1] / "cvx"))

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
        # Probe checkpoints, probe_eval.csv, and seed_cosine_similarity.csv.
        output_dir=str(Path(__file__).with_name("probes")),

        # data
        # Placeholders: the encoder has no noise seed or timestep.
        seeds=[NO_SEED],
        noising_timesteps=[NO_TIMESTEP],
        # cache_root of cache_features.py, holding <split>/.
        cached_data_root=r"/scratch/de.t/7170/cached_data_videomaev2/",
        split="Main",
        # Same as the CogVideoX probes, so the scene split matches.
        train_subset_fraction=0.7,
        split_seed=42,
        # Subset of the cached layers.
        layers=list(range(12)),
        # DataLoader workers that read the cache files.
        num_workers=1,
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
