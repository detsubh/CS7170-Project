#!/usr/bin/env python3

"""
Same-seed vs cross-seed linear probing of forward-noised IntPhys2 activations.

cache_data.py (fw_noised with a list of gaussian_seed values) writes one
cache per noise seed, <train_root>/seed<s>/<model>_fw_noised/Main, each in
the single-seed format (its cache_config.json records its gaussian_seed).
This script asks whether a probe trained on the activations of one noise
draw still works on another. Two experiments, both with cv_folds-fold
(default 4) cross-validation grouped by scene:

    same_seed   train and test on seed s (every seed s)
    cross_seed  train on seed i, test on seed j != i (every ordered pair)

The dataset is fixed to IntPhys2 (phys2) and the noising to forward
(fw_noised); seed_probe has no dataset or mode keys. The seeds are every
seed<s> folder under train_root, or only those in seed_probe.data.seeds.
All seed caches must have the same settings apart from gaussian_seed.

The folds are computed once (data.kfold_by_scene with cv_seed) on one video
table shared by every seed, so fold k holds out the same videos and scenes
whatever the seed. For every probe (noise level, layer, pooling, as in
probe.py) and fold, one probe is trained per seed i on seed i's training
videos (early-stopped on seed i's validation split, as probe.py) and scored
on the held-out videos of every seed j: an S x S matrix per fold for the
cost of S trainings. The diagonal is same_seed, the rest cross_seed.
Metrics (seed_probe.metrics, plus the cross-entropy) are computed overall and
per IntPhys2 condition.

Aggregation (averages):
    pair      each (train_seed, test_seed): mean over the folds, with the
              population std over the folds (*_fold_std)
    summary   each experiment: mean of its pairs' fold means (same_seed: the
              S diagonal pairs; cross_seed: the S (S - 1) others), with the
              population std over those pairs (*_seed_std) and the mean of
              their fold stds (*_fold_std). Cross-seed rows also carry
              gap_<metric> = same_seed - cross_seed.

Results, in seed_probe.data.result_output_root:
    seed_probe_folds_<model>.csv     one row per (probe, fold, train_seed,
                                     test_seed); written as each probe
                                     finishes, so an interrupted run resumes
                                     (overwrite False skips probes already
                                     in it; it must use the same seeds,
                                     cv_folds, cv_seed, and early stopping)
    seed_probe_pairs_<model>.csv     one row per (probe, train_seed, test_seed)
    seed_probe_summary_<model>.csv   one row per (probe, experiment)
    tables/                          CSV + Markdown:
        T1_same_vs_cross             every probe and metric: same, cross, gap
        T2_conditions_<metric>       per condition, the best probe
        T3_seed_matrix_<model>_<metric>  train x test seed matrix, best probe
    figures/                         per metric:
        fig1_same_vs_cross_<metric>  same vs cross bars per probe
        fig2_seed_matrix_<metric>    train x test seed heatmap, best probe
        fig3_vs_layer_<metric>       same vs cross over layers (> 1 layer)
        fig3_vs_noise_<metric>       same vs cross over timesteps (> 1 level)
        fig4_conditions_<metric>     same vs cross per condition, best probe
        fig5_per_seed_<metric>       per train seed: same vs mean cross
The best probe of a model has the highest same_seed test AUROC (the first
of seed_probe.metrics if auroc is not listed). The pairs and summary files,
tables, and figures are rebuilt from the folds files on every run, so
running again after training only redraws them.

Settings are in the seed_probe section of args.yaml.

    python seed_probe.py
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import yaml

from probe import (
    CONFIG_FILE,
    CONFIG_PATH,
    INTPHYS2_METADATA_KEY,
    METADATA_FILE,
    PHYS2,
    PHYS2_SPLIT,
    append_rows,
    as_list,
    compute_metrics,
    find_cache_root,
    kfold_by_scene,
    load_cache_metadata,
    load_intphys2_metadata,
    load_level_features,
    load_probe_config,
    predict,
    prepare_results,
    run_columns,
    run_config,
    train_probe,
    with_validation,
)
from utils import LOGGER, get_device


SECTION = "seed_probe"
MODE = "fw_noised"
NOISING = "forward"
# Fixed for this script; seed_probe.data may not change them.
FIXED_SETTINGS = {"dataset": PHYS2, "mode": MODE}

SEED_DIR_PATTERN = re.compile(r"^seed(\d+)$", re.IGNORECASE)

SAME, CROSS = "same_seed", "cross_seed"
EXPERIMENTS = (SAME, CROSS)

FOLDS_PREFIX = "seed_probe_folds"
PAIRS_PREFIX = "seed_probe_pairs"
SUMMARY_PREFIX = "seed_probe_summary"

# Columns that identify a probe of one model.
PROBE_COLUMNS = ["noise_level", "layer", "pooling"]
GROUP_COLUMNS = ["model", "timestep", *PROBE_COLUMNS, "feature_dim"]

# Display names of the cache poolings (as plots.py).
FEATURE_NAMES = {"mean": "collapsed", "spatial_mean": "temporal"}

# Metrics whose chance level is 0.5 on IntPhys2's balanced pairs.
CHANCE_LEVEL = {"accuracy": 0.5, "auroc": 0.5}

# Most probes fig1 shows (the best ones by same-seed score); the rest are in
# fig3 and the tables.
MAX_BAR_PROBES = 24
# Width of each probe's same / cross bar group in fig1 (1 = touching groups).
FIG1_GROUP_WIDTH = 0.5

# Chart colors: categorical slots 1-2 (same, cross), the sequential blue ramp
# (seed matrix), and recessive ink/grid.
EXPERIMENT_COLORS = {SAME: "#257de0", CROSS: "#f47230"}
EXPERIMENT_LABELS = {SAME: "same seed", CROSS: "cross seed"}
# Texture on cross-seed fills, so identity never rests on color alone.
EXPERIMENT_HATCH = {SAME: "", CROSS: "///"}
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK_SECONDARY = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SURFACE = "#ffffff"

SeedCaches = Dict[int, Tuple[Path, Dict[str, Any]]]
Folds = List[Tuple[np.ndarray, np.ndarray, np.ndarray]]


# ---------------------------------------------------------------------------
# Config and data
# ---------------------------------------------------------------------------


def load_seed_probe_config(path: Union[str, Path] = CONFIG_PATH) -> Dict[str, Any]:
    """
    The seed_probe section of args.yaml, validated like probe.py's probe
    section with dataset phys2 and mode fw_noised fixed. seeds is a sorted
    list of seeds, or None for every seed folder under train_root.
    """
    with open(path, "r", encoding="utf-8") as file:
        data = (yaml.safe_load(file)[SECTION] or {}).get("data") or {}

    ignored = sorted(key for key in FIXED_SETTINGS if key in data)

    if ignored:
        LOGGER.warning(
            "Ignoring %s.data %s: seed_probe.py always probes %s.",
            SECTION,
            ignored,
            FIXED_SETTINGS,
        )

    config = load_probe_config(path, section=SECTION, overrides=FIXED_SETTINGS)

    for key in ("train_root", "result_output_root"):
        if not config.get(key):
            raise ValueError(f"{SECTION}.data.{key} must be set.")

    seeds = config.get("seeds")
    config["seeds"] = (
        None if seeds is None else sorted({int(seed) for seed in as_list(seeds)})
    )

    if config["seeds"] is not None and not config["seeds"]:
        raise ValueError(f"{SECTION}.data.seeds must list seeds, or be null for all.")

    return config


def discover_seed_caches(config: Dict[str, Any]) -> SeedCaches:
    """
    {seed: (cache folder <model>_fw_noised, its Main cache_config.json)} of
    every seed<s> folder under train_root (only config["seeds"] if set). Each
    cache must be a forward-noising cache of its folder's seed, and all must
    share every other setting.
    """
    root = Path(config["train_root"])

    if not root.is_dir():
        raise FileNotFoundError(f"{SECTION}.data.train_root {root} does not exist.")

    found = {}

    for path in sorted(root.iterdir()):
        match = SEED_DIR_PATTERN.match(path.name)

        if path.is_dir() and match:
            found[int(match.group(1))] = path

    if config["seeds"] is not None:
        missing = [seed for seed in config["seeds"] if seed not in found]

        if missing:
            raise FileNotFoundError(
                f"No seed folders for seeds {missing} under {root} (found "
                f"{sorted(found) or 'none'})."
            )

        found = {seed: found[seed] for seed in config["seeds"]}

    if not found:
        raise FileNotFoundError(
            f"No seed<s> folders under {root}; cache them with cache_data.py "
            "(fw_noised with a list of gaussian_seed values)."
        )

    # With a shared metadata.csv, a cache needs only its config and videos.
    marker = CONFIG_FILE if config.get(INTPHYS2_METADATA_KEY) else METADATA_FILE
    caches: SeedCaches = {}

    for seed, seed_dir in sorted(found.items()):
        cache_root = find_cache_root(seed_dir, config, PHYS2_SPLIT, marker=marker)

        with open(cache_root / PHYS2_SPLIT / CONFIG_FILE, "r", encoding="utf-8") as file:
            cache_config = json.load(file)

        if cache_config.get("noising") != NOISING:
            raise ValueError(
                f"{cache_root} is not a forward-noising cache (noising "
                f"{cache_config.get('noising')!r})."
            )

        if int(cache_config.get("gaussian_seed", seed)) != seed:
            raise ValueError(
                f"{cache_root} is in {seed_dir.name} but was cached with "
                f"gaussian_seed {cache_config['gaussian_seed']}."
            )

        caches[seed] = (cache_root, cache_config)

    def settings(cache_config: Dict[str, Any]) -> Dict[str, Any]:
        return {
            key: value
            for key, value in cache_config.items()
            if key not in ("gaussian_seed", "split")
        }

    reference_seed = min(caches)
    reference = settings(caches[reference_seed][1])

    for seed, (cache_root, cache_config) in caches.items():
        other = settings(cache_config)
        differing = sorted(
            key
            for key in set(reference) | set(other)
            if reference.get(key) != other.get(key)
        )

        if differing:
            raise ValueError(
                f"The seed {seed} cache ({cache_root}) differs from the seed "
                f"{reference_seed} cache in {differing}; all seed caches must "
                "share their settings apart from gaussian_seed."
            )

    return caches


def load_seed_tables(
    config: Dict[str, Any], caches: SeedCaches
) -> Tuple[pd.DataFrame, Dict[int, List[str]], Folds]:
    """
    (videos, {seed: cache file of every video}, folds). videos is one table
    shared by every seed (the first seed's row order): from the shared
    intphy2_metadata_path if set, else each seed's Main/metadata.csv, which
    must list the same videos. The folds are computed once on it, so every
    seed has the same train / validation / test videos per fold.
    """
    tables = {}

    for seed, (cache_root, _) in caches.items():
        if config.get(INTPHYS2_METADATA_KEY):
            df, _ = load_intphys2_metadata(config[INTPHYS2_METADATA_KEY], cache_root)
        else:
            df, _ = load_cache_metadata(cache_root, PHYS2_SPLIT)

        if df["name"].duplicated().any():
            raise ValueError(
                f"Seed {seed}: video names repeat, e.g. "
                f"{df.loc[df['name'].duplicated(), 'name'].iloc[0]}."
            )

        tables[seed] = df.reset_index(drop=True)

    seeds = sorted(tables)
    videos = tables[seeds[0]]
    cache_paths = {}

    for seed in seeds:
        table = tables[seed]

        if set(table["name"]) != set(videos["name"]):
            different = sorted(set(table["name"]) ^ set(videos["name"]))
            raise ValueError(
                f"Seeds {seeds[0]} and {seed} list different videos "
                f"({len(different)} differ, e.g. {different[0]})."
            )

        aligned = table.set_index("name").loc[videos["name"]].reset_index()

        if (aligned["label"].to_numpy() != videos["label"].to_numpy()).any():
            raise ValueError(f"Seeds {seeds[0]} and {seed} disagree on video labels.")

        cache_paths[seed] = aligned["cache_path"].tolist()

    fold_of = kfold_by_scene(videos, num_folds=config["cv_folds"], seed=config["cv_seed"])
    folds = [
        (
            *with_validation(videos, np.flatnonzero(fold_of != fold), config),
            np.flatnonzero(fold_of == fold),
        )
        for fold in range(config["cv_folds"])
    ]

    return videos, cache_paths, folds


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def evaluate_seed_matrix(
    x_by_seed: Dict[int, torch.Tensor],
    labels: torch.Tensor,
    conditions: np.ndarray,
    condition_names: Sequence[str],
    train_index: np.ndarray,
    val_index: np.ndarray,
    test_index: np.ndarray,
    config: Dict[str, Any],
    device: str,
) -> List[Dict[str, Any]]:
    """
    One fold of one probe. For every seed i, train a probe on seed i's
    train_index videos of its (videos, dim) features (early-stopped on its
    val_index videos), then score it on the test_index videos of every seed
    j. One row per (train_seed, test_seed): experiment, num_*, epochs_trained,
    (best_epoch,) the train seed's train_<metric> (and val_<metric>), and
    test_<metric> overall and per condition (test_<metric>_<condition>).
    """
    def as_index(index: np.ndarray) -> torch.Tensor:
        return torch.tensor(index, dtype=torch.long)

    train_t, val_t, test_t = as_index(train_index), as_index(val_index), as_index(test_index)
    y_train, y_val, y_test = labels[train_t], labels[val_t], labels[test_t]
    names = config["metrics"]
    early_stopping = config["early_stopping"]
    test_conditions = conditions[test_index]
    condition_masks = {
        condition: torch.from_numpy(test_conditions == condition)
        for condition in condition_names
    }
    rows = []

    for train_seed, x in x_by_seed.items():
        x_train = x[train_t]

        if early_stopping:
            probe, info = train_probe(x_train, y_train, config, device, x[val_t], y_val)
        else:
            probe, info = train_probe(x_train, y_train, config, device)

        fitted: Dict[str, Any] = {"num_train": len(train_index)}

        if early_stopping:
            fitted["num_val"] = len(val_index)

        fitted["num_test"] = len(test_index)
        fitted.update(info)
        splits = [("train", x_train, y_train)]

        if early_stopping:
            splits.append(("val", x[val_t], y_val))

        for split, features, y in splits:
            logits = predict(probe, features, config["batch_size"], device)

            for name, value in compute_metrics(logits, y, names).items():
                fitted[f"{split}_{name}"] = value

        for test_seed, x_other in x_by_seed.items():
            row: Dict[str, Any] = {
                "train_seed": train_seed,
                "test_seed": test_seed,
                "experiment": SAME if test_seed == train_seed else CROSS,
                **fitted,
            }
            logits = predict(probe, x_other[test_t], config["batch_size"], device)

            for name, value in compute_metrics(logits, y_test, names).items():
                row[f"test_{name}"] = value

            for condition, mask in condition_masks.items():
                for name, value in compute_metrics(
                    logits[mask], y_test[mask], names
                ).items():
                    row[f"test_{name}_{condition}"] = value

            rows.append(row)

    return rows


def results_path(config: Dict[str, Any], prefix: str, model: Optional[str] = None) -> Path:
    """<result_output_root>/<prefix>_<model>.csv."""
    return Path(config["result_output_root"]) / f"{prefix}_{model or config['model']}.csv"


def train_model(config: Dict[str, Any]):
    """
    Train every probe of one model's seed caches (every noise level, layer,
    and pooling), once per fold and train seed, scoring each on every seed,
    and append a probe's rows to seed_probe_folds_<model>.csv once all its
    folds are done.
    """
    device = get_device()
    caches = discover_seed_caches(config)
    seeds = sorted(caches)
    cache_config = caches[seeds[0]][1]
    videos, cache_paths, folds = load_seed_tables(config, caches)
    num_folds = len(folds)

    if len(seeds) < 2:
        LOGGER.warning(
            "%s: only seed %s; the cross-seed experiment needs two seeds and is "
            "skipped.",
            config["model"],
            seeds,
        )

    levels = [int(level) for level in cache_config["noise_timesteps"]]
    layers = [int(layer) for layer in cache_config["layers"]]
    poolings = list(cache_config["activation_pooling"])
    LOGGER.info(
        "%s | seeds %s | %d videos | %d folds | timesteps %s | layers %s | poolings %s",
        config["model"],
        seeds,
        len(videos),
        num_folds,
        levels,
        layers,
        poolings,
    )

    folds_path = results_path(config, FOLDS_PREFIX)
    done = prepare_results(folds_path, config, num_folds)
    seeds_value = " ".join(str(seed) for seed in seeds)

    if done:
        recorded = pd.read_csv(folds_path, usecols=["seeds"], dtype=str)["seeds"]

        if (recorded != seeds_value).any():
            raise ValueError(
                f"{folds_path} was written with seeds {sorted(set(recorded))}, "
                f"not {seeds_value!r}; set overwrite: True to start it over."
            )

    columns = {**run_columns(config, num_folds), "seeds": seeds_value}
    conditions = videos["condition"].to_numpy(dtype=str)
    condition_names = sorted(set(conditions))

    for level in levels:
        todo = [
            (layer, pooling)
            for layer in layers
            for pooling in poolings
            if (level, layer, pooling) not in done
        ]

        if not todo:
            continue

        # Each seed's cache files are read once per level.
        features = {}
        labels = None

        for seed in seeds:
            features[seed], seed_labels = load_level_features(
                videos.assign(cache_path=cache_paths[seed]), cache_config, level, config
            )

            if labels is None:
                labels = seed_labels
            elif not torch.equal(labels, seed_labels):
                raise ValueError(f"Seed {seed}: cached labels differ from seed {seeds[0]}.")

        assert labels is not None
        rows: Dict[Tuple[int, str], List[Dict[str, Any]]] = {probe: [] for probe in todo}

        for fold, (train_index, val_index, test_index) in enumerate(folds):
            LOGGER.info(
                "%s | t%d | fold %d/%d | %d probes x %d train seeds",
                config["model"],
                level,
                fold + 1,
                num_folds,
                len(todo),
                len(seeds),
            )

            for layer, pooling in todo:
                x_by_seed = {
                    seed: features[seed][pooling][:, layers.index(layer)].float()
                    for seed in seeds
                }
                rows[(layer, pooling)].extend(
                    {"fold": fold + 1, **row}
                    for row in evaluate_seed_matrix(
                        x_by_seed,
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

        for layer, pooling in todo:
            identity = {
                "model": config["model"],
                "dataset": PHYS2,
                "mode": MODE,
                "noising": NOISING,
                "noise_level": level,
                "timestep": level,
                "layer": layer,
                "pooling": pooling,
                "feature_dim": int(features[seeds[0]][pooling].shape[-1]),
            }
            append_rows(
                folds_path,
                [{**identity, **columns, **row} for row in rows[(layer, pooling)]],
            )

        del features


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def value_columns(frame: pd.DataFrame) -> List[str]:
    """Columns to average: epochs and every train_/val_/test_ metric."""
    return [
        column
        for column in frame.columns
        if column in ("epochs_trained", "best_epoch")
        or column.startswith(("train_", "val_", "test_"))
        and column not in ("train_seed", "test_seed")
        and not column.endswith(("_fold_std", "_seed_std"))
    ]


def aggregate_pairs(folds_df: pd.DataFrame) -> pd.DataFrame:
    """One row per (probe, train_seed, test_seed): fold means and fold stds."""
    keys = [*GROUP_COLUMNS, "train_seed", "test_seed", "experiment"]
    values = value_columns(folds_df)
    grouped = folds_df.groupby(keys, sort=True)

    return pd.concat(
        [
            grouped.size().rename("num_folds"),
            grouped[values].mean(),
            grouped[values].std(ddof=0).add_suffix("_fold_std"),
        ],
        axis=1,
    ).reset_index()


def aggregate_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (probe, experiment): the mean of its pairs' fold means, their
    std over the pairs (*_seed_std), and the mean fold std (*_fold_std). Cross
    rows also get gap_<test metric> = same - cross.
    """
    values = value_columns(pairs)
    grouped = pairs.groupby([*GROUP_COLUMNS, "experiment"], sort=True)
    summary = pd.concat(
        [
            grouped.size().rename("num_pairs"),
            grouped[values].mean(),
            grouped[values].std(ddof=0).add_suffix("_seed_std"),
            grouped[[f"{column}_fold_std" for column in values]].mean(),
        ],
        axis=1,
    ).reset_index()

    test_columns = [column for column in values if column.startswith("test_")]
    same = summary[summary["experiment"] == SAME].set_index(GROUP_COLUMNS)[test_columns]
    cross = summary[summary["experiment"] == CROSS].set_index(GROUP_COLUMNS)[test_columns]

    if len(cross):
        gap = (same - cross).add_prefix("gap_").reset_index().assign(experiment=CROSS)
        summary = summary.merge(gap, on=[*GROUP_COLUMNS, "experiment"], how="left")

    order = {experiment: index for index, experiment in enumerate(EXPERIMENTS)}

    return summary.sort_values(
        [*GROUP_COLUMNS, "experiment"],
        key=lambda column: column.map(order) if column.name == "experiment" else column,
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def format_pm(mean: float, std: float) -> str:
    if pd.isna(mean):
        return "–"

    return f"{mean:.3f}" if pd.isna(std) else f"{mean:.3f} ± {std:.3f}"


def format_cell(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return "–" if np.isnan(value) else f"{value:.3f}"

    return str(value)


def write_table(frame: pd.DataFrame, stem: Path, markdown: Optional[pd.DataFrame] = None):
    """frame as <stem>.csv and (markdown or frame) as a Markdown table <stem>.md."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(f"{stem}.csv", index=False)
    table = frame if markdown is None else markdown
    lines = [
        "| " + " | ".join(str(column) for column in table.columns) + " |",
        "|" + "|".join("---" for _ in table.columns) + "|",
    ]
    lines += [
        "| " + " | ".join(format_cell(value) for value in row) + " |"
        for row in table.itertuples(index=False)
    ]
    Path(f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def probe_label(row: Union[pd.Series, Dict[str, Any]]) -> str:
    feature = FEATURE_NAMES.get(row["pooling"], row["pooling"])
    return f"t{int(row['noise_level'])} · L{int(row['layer'])} · {feature}"


def select_probe(frame: pd.DataFrame, key: Tuple) -> pd.Series:
    """Boolean mask of frame's rows of one probe (its GROUP_COLUMNS values)."""
    mask = pd.Series(True, index=frame.index)

    for column, value in zip(GROUP_COLUMNS, key):
        mask &= frame[column] == value

    return mask


def experiment_row(summary: pd.DataFrame, key: Tuple, experiment: str) -> Optional[pd.Series]:
    """The summary row of one probe (GROUP_COLUMNS values) and experiment."""
    match = summary[
        select_probe(summary, key)
        & (summary["experiment"] == experiment)
    ]
    return match.iloc[0] if len(match) else None


def best_probe(summary: pd.DataFrame, metric: str) -> Tuple:
    """GROUP_COLUMNS of a model's probe with the highest same-seed test_<metric>."""
    same = summary[summary["experiment"] == SAME]
    scores = same[f"test_{metric}"]
    row = same.loc[scores.idxmax()] if scores.notna().any() else same.iloc[0]

    return tuple(row[GROUP_COLUMNS])


def write_tables(
    summaries: Dict[str, pd.DataFrame],
    pairs: Dict[str, pd.DataFrame],
    metrics: Sequence[str],
    best: Dict[str, Tuple],
    conditions: Sequence[str],
    out_dir: Path,
):
    # T1: every probe, every metric: same, cross, gap.
    numeric, display = [], []

    for model, summary in summaries.items():
        for key, probe_rows in summary.groupby(GROUP_COLUMNS, sort=True):
            same = probe_rows[probe_rows["experiment"] == SAME]
            cross = probe_rows[probe_rows["experiment"] == CROSS]
            base = dict(zip(GROUP_COLUMNS, key))
            number = {"model": model, "probe": probe_label(base), **base}
            shown = {"model": model, "probe": probe_label(base)}

            for metric in metrics:
                column = f"test_{metric}"
                s_mean = same[column].iloc[0] if len(same) else np.nan
                s_std = same[f"{column}_seed_std"].iloc[0] if len(same) else np.nan
                c_mean = cross[column].iloc[0] if len(cross) else np.nan
                c_std = cross[f"{column}_seed_std"].iloc[0] if len(cross) else np.nan
                number.update(
                    {
                        f"{metric}_same": s_mean,
                        f"{metric}_same_seed_std": s_std,
                        f"{metric}_cross": c_mean,
                        f"{metric}_cross_seed_std": c_std,
                        f"{metric}_gap": s_mean - c_mean,
                    }
                )
                shown.update(
                    {
                        f"{metric} same": format_pm(s_mean, s_std),
                        f"{metric} cross": format_pm(c_mean, c_std),
                        f"{metric} gap": s_mean - c_mean,
                    }
                )

            numeric.append(number)
            display.append(shown)

    write_table(
        pd.DataFrame(numeric), out_dir / "T1_same_vs_cross", pd.DataFrame(display)
    )

    for metric in metrics:
        # T2: per condition, each model's best probe.
        numeric, display = [], []

        for model, summary in summaries.items():
            key = best[model]
            same = experiment_row(summary, key, SAME)
            cross = experiment_row(summary, key, CROSS)

            for condition in ["all", *conditions]:
                column = f"test_{metric}" + ("" if condition == "all" else f"_{condition}")
                values = {}

                for name, row in (("same", same), ("cross", cross)):
                    values[name] = (
                        (row[column], row[f"{column}_seed_std"])
                        if row is not None and column in row
                        else (np.nan, np.nan)
                    )

                numeric.append(
                    {
                        "model": model,
                        "probe": probe_label(dict(zip(GROUP_COLUMNS, key))),
                        "condition": condition,
                        "same": values["same"][0],
                        "same_seed_std": values["same"][1],
                        "cross": values["cross"][0],
                        "cross_seed_std": values["cross"][1],
                        "gap": values["same"][0] - values["cross"][0],
                    }
                )
                display.append(
                    {
                        "model": model,
                        "probe": numeric[-1]["probe"],
                        "condition": condition,
                        f"{metric} same": format_pm(*values["same"]),
                        f"{metric} cross": format_pm(*values["cross"]),
                        "gap": numeric[-1]["gap"],
                    }
                )

        write_table(
            pd.DataFrame(numeric), out_dir / f"T2_conditions_{metric}", pd.DataFrame(display)
        )

        # T3: train x test seed matrix of each model's best probe.
        for model, pair_frame in pairs.items():
            rows = pair_frame[select_probe(pair_frame, best[model])]
            matrix = rows.pivot(index="train_seed", columns="test_seed", values=f"test_{metric}")
            matrix.columns = [f"test seed {seed}" for seed in matrix.columns]
            matrix = matrix.reset_index().rename(columns={"train_seed": "train seed"})
            write_table(matrix, out_dir / f"T3_seed_matrix_{model}_{metric}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def style_axes(ax, metric: Optional[str] = None, bars: bool = False):
    """Recessive grid and spines; a dashed chance line for accuracy / AUROC."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)

    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.xaxis.label.set_color(INK_SECONDARY)

    if metric in CHANCE_LEVEL:
        ax.axhline(CHANCE_LEVEL[metric], color=INK_SECONDARY, linewidth=1, linestyle="--", zorder=1)

    if bars:
        ax.set_ylim(0, 1.0)


def metric_label(metric: str) -> str:
    return {"auroc": "test AUROC", "f1": "test macro F1"}.get(metric, f"test {metric}")


def add_legend(ax):
    """Legend outside the plot area, right of ax, so it never covers data."""
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
        fontsize=8,
        labelcolor=INK_SECONDARY,
    )


def set_suptitle(fig, text: str):
    """Figure title wrapped to the figure's width, so it is never clipped."""
    import textwrap

    fig.suptitle(
        textwrap.fill(text, width=max(40, int(fig.get_figwidth() * 13))),
        color=INK,
        fontsize=9,
    )


def save_figure(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=200, facecolor=SURFACE)
    import matplotlib.pyplot as plt

    plt.close(fig)


def grouped_bars(
    ax,
    labels: Sequence[str],
    values: Dict[str, Tuple[np.ndarray, np.ndarray]],
    group_width: float = 0.8,
):
    """
    Same / cross bars per label with std error bars; 2px surface gap between
    fills. group_width is the width of each label's group of bars.
    """
    present = [experiment for experiment in EXPERIMENTS if experiment in values]
    width = group_width / max(len(present), 1)
    x = np.arange(len(labels))

    for index, experiment in enumerate(present):
        means, stds = values[experiment]
        ax.bar(
            x + (index - (len(present) - 1) / 2) * width,
            means,
            width,
            yerr=np.nan_to_num(stds),
            color=EXPERIMENT_COLORS[experiment],
            edgecolor=SURFACE,
            linewidth=2,
            hatch=EXPERIMENT_HATCH[experiment],
            error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3},
            label=EXPERIMENT_LABELS[experiment],
            zorder=2,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30 if len(labels) > 3 else 0, ha="right" if len(labels) > 3 else "center")


def figure_same_vs_cross(summaries, metric, out_dir):
    import matplotlib.pyplot as plt

    models = list(summaries)
    fig, axes = plt.subplots(
        1, len(models), figsize=(max(4.5, 1.0 + 0.9 * MAX_BAR_PROBES / 4) * len(models), 4),
        sharey=True, squeeze=False, constrained_layout=True,
    )

    for ax, model in zip(axes[0], models):
        summary = summaries[model]
        same = summary[summary["experiment"] == SAME].copy()
        column = f"test_{metric}"

        if len(same) > MAX_BAR_PROBES:
            LOGGER.info(
                "fig1 %s: showing the %d best of %d probes (all are in T1 and fig3).",
                model, MAX_BAR_PROBES, len(same),
            )
            same = same.nlargest(MAX_BAR_PROBES, column)

        keys = sorted(tuple(row) for row in same[GROUP_COLUMNS].itertuples(index=False))
        values = {}

        for experiment in EXPERIMENTS:
            rows = [experiment_row(summary, key, experiment) for key in keys]

            if any(row is not None for row in rows):
                values[experiment] = (
                    np.array([row[column] if row is not None else np.nan for row in rows]),
                    np.array([row[f"{column}_seed_std"] if row is not None else np.nan for row in rows]),
                )

        grouped_bars(
            ax,
            [probe_label(dict(zip(GROUP_COLUMNS, key))) for key in keys],
            values,
            group_width=FIG1_GROUP_WIDTH,
        )
        style_axes(ax, metric, bars=True)
        ax.set_title(model, color=INK, fontsize=10)

    axes[0][0].set_ylabel(metric_label(metric))
    add_legend(axes[0][-1])
    set_suptitle(fig, f"Same-seed vs cross-seed {metric_label(metric)} per probe "
        "(mean over seed pairs of 4-fold CV means; bars: std over pairs)")
    save_figure(fig, out_dir, f"fig1_same_vs_cross_{metric}")


def figure_seed_matrix(pairs, best, metric, out_dir):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("sequential_blue", SEQUENTIAL_BLUE)
    models = list(pairs)
    matrices = {}

    for model in models:
        rows = pairs[model][select_probe(pairs[model], best[model])]
        matrices[model] = rows.pivot(index="train_seed", columns="test_seed", values=f"test_{metric}")

    stacked = np.concatenate([matrix.to_numpy().ravel() for matrix in matrices.values()])
    vmin, vmax = np.nanmin(stacked), np.nanmax(stacked)

    if vmax - vmin < 1e-6:
        vmin, vmax = vmin - 0.01, vmax + 0.01

    size = max(len(matrix) for matrix in matrices.values())
    fig, axes = plt.subplots(
        1, len(models), figsize=(1.2 + (0.6 * size + 1.4) * len(models), 0.6 * size + 1.6),
        squeeze=False, constrained_layout=True,
    )

    for ax, model in zip(axes[0], models):
        matrix = matrices[model]
        image = ax.imshow(matrix.to_numpy(), cmap=cmap, vmin=vmin, vmax=vmax)

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix.iat[i, j]
                light = (value - vmin) / (vmax - vmin) < 0.55 if not np.isnan(value) else True
                # Same-seed cells (train seed = test seed) in bold.
                same = matrix.index[i] == matrix.columns[j]
                ax.text(j, i, format_cell(value), ha="center", va="center", fontsize=7,
                        color=INK if light else SURFACE, fontweight="bold" if same else "normal")

        ax.set_xticks(range(matrix.shape[1]), [str(seed) for seed in matrix.columns])
        ax.set_yticks(range(matrix.shape[0]), [str(seed) for seed in matrix.index])
        ax.set_xlabel("test seed")
        ax.set_ylabel("train seed")
        ax.tick_params(colors=INK_SECONDARY, labelsize=8)
        ax.xaxis.label.set_color(INK_SECONDARY)
        ax.yaxis.label.set_color(INK_SECONDARY)
        ax.set_title(f"{model}\n{probe_label(dict(zip(GROUP_COLUMNS, best[model])))}", color=INK, fontsize=9)

    colorbar = fig.colorbar(image, ax=axes[0].tolist(), shrink=0.8)
    colorbar.set_label(metric_label(metric), color=INK_SECONDARY)
    colorbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    set_suptitle(fig, f"{metric_label(metric)} by train and test seed, best probe (4-fold CV means; bold: same seed)")
    save_figure(fig, out_dir, f"fig2_seed_matrix_{metric}")


def figure_profile(summaries, best, metric, out_dir, axis: str):
    """
    Same vs cross against layer (axis "layer", at the best probe's noise
    level) or noise timestep (axis "noise_level", at its layer), one panel
    per model and pooling; skipped with a single value on the axis.
    """
    import matplotlib.pyplot as plt

    fixed = "noise_level" if axis == "layer" else "layer"
    counts = [summary[axis].nunique() for summary in summaries.values()]

    if max(counts) < 2:
        LOGGER.info("Skipping fig3 vs %s: only one %s probed.", axis, axis.replace("_", " "))
        return

    models = list(summaries)
    poolings = sorted({pooling for summary in summaries.values() for pooling in summary["pooling"].unique()})
    fig, axes = plt.subplots(
        len(models), len(poolings), figsize=(4.8 * len(poolings), 3.2 * len(models)),
        sharey=True, squeeze=False, constrained_layout=True,
    )
    column = f"test_{metric}"

    for i, model in enumerate(models):
        summary = summaries[model]
        fixed_value = dict(zip(GROUP_COLUMNS, best[model]))[fixed]

        for j, pooling in enumerate(poolings):
            ax = axes[i][j]
            subset = summary[(summary["pooling"] == pooling) & (summary[fixed] == fixed_value)]

            for experiment in EXPERIMENTS:
                rows = subset[subset["experiment"] == experiment].sort_values(axis)

                if rows.empty:
                    continue

                x = rows[axis].to_numpy()
                mean = rows[column].to_numpy()
                std = np.nan_to_num(rows[f"{column}_seed_std"].to_numpy())
                color = EXPERIMENT_COLORS[experiment]
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
                ax.plot(x, mean, color=color, linewidth=2,
                        linestyle="-" if experiment == SAME else "--",
                        marker="o" if experiment == SAME else "s", markersize=4,
                        label=EXPERIMENT_LABELS[experiment])

            style_axes(ax, metric)
            ax.set_xlabel("DiT block" if axis == "layer" else "noise timestep")
            name = f"t{fixed_value}" if fixed == "noise_level" else f"L{fixed_value}"
            ax.set_title(f"{model} · {FEATURE_NAMES.get(pooling, pooling)} · {name}", color=INK, fontsize=9)

        axes[i][0].set_ylabel(metric_label(metric))

    add_legend(axes[0][-1])
    set_suptitle(fig, f"Same-seed vs cross-seed {metric_label(metric)} by "
        f"{'DiT block' if axis == 'layer' else 'noise timestep'} (bands: std over seed pairs)")
    save_figure(fig, out_dir, f"fig3_vs_{'layer' if axis == 'layer' else 'noise'}_{metric}")


def figure_conditions(summaries, best, metric, conditions, out_dir):
    import matplotlib.pyplot as plt

    models = list(summaries)
    fig, axes = plt.subplots(
        1, len(models), figsize=(4.8 * len(models), 3.8),
        sharey=True, squeeze=False, constrained_layout=True,
    )

    for ax, model in zip(axes[0], models):
        values = {}

        for experiment in EXPERIMENTS:
            row = experiment_row(summaries[model], best[model], experiment)

            if row is None:
                continue

            columns = [f"test_{metric}_{condition}" for condition in conditions]
            values[experiment] = (
                np.array([row.get(column, np.nan) for column in columns], dtype=float),
                np.array([row.get(f"{column}_seed_std", np.nan) for column in columns], dtype=float),
            )

        grouped_bars(ax, list(conditions), values)
        style_axes(ax, metric, bars=True)
        ax.set_title(f"{model}\n{probe_label(dict(zip(GROUP_COLUMNS, best[model])))}", color=INK, fontsize=9)

    axes[0][0].set_ylabel(metric_label(metric))
    add_legend(axes[0][-1])
    set_suptitle(fig, f"Same-seed vs cross-seed {metric_label(metric)} per IntPhys2 condition, best probe "
        "(bars: std over seed pairs)")
    save_figure(fig, out_dir, f"fig4_conditions_{metric}")


def figure_per_seed(pairs, best, metric, out_dir):
    import matplotlib.pyplot as plt

    models = list(pairs)
    fig, axes = plt.subplots(
        1, len(models), figsize=(4.5 * len(models), 3.4),
        sharey=True, squeeze=False, constrained_layout=True,
    )
    column = f"test_{metric}"

    for ax, model in zip(axes[0], models):
        rows = pairs[model][select_probe(pairs[model], best[model])]
        seeds = sorted(rows["train_seed"].unique())
        x = np.arange(len(seeds))
        same = [rows[(rows.train_seed == s) & (rows.test_seed == s)][column].mean() for s in seeds]
        cross_rows = [rows[(rows.train_seed == s) & (rows.test_seed != s)][column] for s in seeds]
        cross = [values.mean() if len(values) else np.nan for values in cross_rows]
        cross_std = [values.std(ddof=0) if len(values) else np.nan for values in cross_rows]

        ax.plot(x - 0.08, same, linestyle="none", marker="o", markersize=8,
                color=EXPERIMENT_COLORS[SAME], markeredgecolor=SURFACE, markeredgewidth=2,
                label="same seed", zorder=3)

        if not np.all(np.isnan(cross)):
            ax.errorbar(x + 0.08, cross, yerr=np.nan_to_num(cross_std), linestyle="none",
                        marker="s", markersize=8, color=EXPERIMENT_COLORS[CROSS],
                        markeredgecolor=SURFACE, markeredgewidth=2, ecolor=INK, elinewidth=1,
                        capsize=3, label="cross seed", zorder=3)

        style_axes(ax, metric)
        ax.set_xticks(x, [str(seed) for seed in seeds])
        ax.set_xlabel("train seed")
        ax.set_title(f"{model}\n{probe_label(dict(zip(GROUP_COLUMNS, best[model])))}", color=INK, fontsize=9)

    axes[0][0].set_ylabel(metric_label(metric))
    add_legend(axes[0][-1])
    set_suptitle(fig, f"{metric_label(metric)} per train seed, best probe (4-fold CV means; cross seed: mean over test seeds, bars: std over test seeds)")
    save_figure(fig, out_dir, f"fig5_per_seed_{metric}")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def make_report(config: Dict[str, Any], models: Sequence[str]):
    """
    Rebuild the pairs and summary files of every model with a folds file,
    then the tables and figures across those models.
    """
    root = Path(config["result_output_root"])
    summaries, pairs = {}, {}

    for model in models:
        folds_path = results_path(config, FOLDS_PREFIX, model)

        if not folds_path.is_file():
            continue

        folds_df = pd.read_csv(folds_path)
        pairs[model] = aggregate_pairs(folds_df)
        summaries[model] = aggregate_summary(pairs[model])
        pairs[model].to_csv(results_path(config, PAIRS_PREFIX, model), index=False)
        summaries[model].to_csv(results_path(config, SUMMARY_PREFIX, model), index=False)
        LOGGER.info(
            "%s: %d probes | saved %s and %s",
            model,
            summaries[model][PROBE_COLUMNS].drop_duplicates().shape[0],
            results_path(config, PAIRS_PREFIX, model),
            results_path(config, SUMMARY_PREFIX, model),
        )

    if not summaries:
        LOGGER.warning("No seed_probe results in %s; nothing to report.", root)
        return

    metrics = list(config["metrics"])
    primary = "auroc" if "auroc" in metrics else metrics[0]
    best = {model: best_probe(summary, primary) for model, summary in summaries.items()}
    conditions = sorted(
        {
            column[len(f"test_{primary}_"):]
            for summary in summaries.values()
            for column in summary.columns
            if column.startswith(f"test_{primary}_")
            and not column.endswith(("_seed_std", "_fold_std"))
        }
    )

    write_tables(summaries, pairs, metrics, best, conditions, root / "tables")
    LOGGER.info("Saved tables to: %s", root / "tables")

    import matplotlib

    matplotlib.use("Agg")
    figures = root / "figures"

    for metric in metrics:
        figure_same_vs_cross(summaries, metric, figures)
        figure_seed_matrix(pairs, best, metric, figures)
        figure_profile(summaries, best, metric, figures, axis="layer")
        figure_profile(summaries, best, metric, figures, axis="noise_level")
        figure_conditions(summaries, best, metric, conditions, figures)
        figure_per_seed(pairs, best, metric, figures)

    LOGGER.info("Saved figures to: %s", figures)


def main():
    config = load_seed_probe_config()
    Path(config["result_output_root"]).mkdir(parents=True, exist_ok=True)
    failed = []

    for model in config["models"]:
        try:
            train_model(run_config(config, model, MODE))
        except Exception:
            LOGGER.exception("%s failed; continuing.", model)
            failed.append(model)

    make_report(config, config["models"])

    if failed:
        raise RuntimeError(
            f"{len(failed)} of {len(config['models'])} models failed: {failed}. "
            "See the errors above."
        )


if __name__ == "__main__":
    main()
