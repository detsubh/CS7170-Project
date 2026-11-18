#!/usr/bin/env python3

"""
Paired surprise from linear-probe scores (report next step 3).

The generative models are text-to-video, so they cannot predict future
frames, and a prediction-error surprise is unavailable. Following Esmati et
al., the surprise of a video is read off the possible-vs-impossible probe:

    surprise = logit(impossible) - logit(possible) = -score

where score = logits[:, 1] - logits[:, 0] is the margin gaussian_probe.py
already uses for ROC AUC. The same definition applies to every model
(CogVideoX, VideoREPA, VideoMAEv2, V-JEPA), so the comparison is fair.

IntPhys 2 is a violation-of-expectation benchmark: impossible videos come
with matched possible ones. Within each matched group (pair_by, default
SceneIndex), every (impossible, possible) pair is compared:

    pair correct  <=>  surprise(impossible) > surprise(possible)   (ties 0.5)

pair_accuracy averages over all pairs; group_accuracy compares each group's
mean surprise of its impossible vs its possible videos (the "relative"
IntPhys-style score). Groups without both labels are skipped and counted. If
most groups are skipped, pair_by is too fine; try pair_by="scene" (the base
scene, which pools the 0, 0_1, 0_2 regenerations).

gaussian_probe.evaluate writes probe_scores.csv (one row per test video per
probe) and calls paired_surprise to write probe_surprise.csv. To recompute
with another grouping without re-running eval:

    python surprise.py probes/probe_scores.csv --pair_by scene
"""

import argparse
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd


# One probe evaluation in probe_scores.csv.
PROBE_KEYS = ["timestep", "layer", "train_seed", "test_seed"]

PAIR_BY = ("SceneIndex", "scene")

# Groups skipped above this fraction trigger a warning about pair_by.
SKIPPED_WARNING_FRACTION = 0.5


def surprise_from_logits(logits) -> np.ndarray:
    """(videos, 2) logits -> surprise = logit(impossible) - logit(possible)."""
    logits = np.asarray(logits, dtype=np.float64)
    return logits[:, 0] - logits[:, 1]


def _compare(impossible: np.ndarray, possible: np.ndarray) -> np.ndarray:
    """1 where surprise(impossible) > surprise(possible), 0.5 on ties, else 0."""
    diff = impossible[:, None] - possible[None, :]
    return (diff > 0) + 0.5 * (diff == 0)


def paired_surprise(
    scores: pd.DataFrame,
    group_keys: Sequence[str] = PROBE_KEYS,
    pair_by: str = "SceneIndex",
) -> pd.DataFrame:
    """
    Paired surprise metrics per probe evaluation.

    Args:
        scores: one row per (probe evaluation, video) with group_keys,
            pair_by, condition, label (1 possible, 0 impossible), surprise.
        group_keys: columns identifying one probe evaluation.
        pair_by: column whose groups hold matched possible/impossible videos.

    Returns:
        One row per probe evaluation: pairs, groups, skipped_groups,
        pair_accuracy, group_accuracy, mean_surprise_gap (mean over pairs of
        surprise(impossible) - surprise(possible)), and pair_acc_<condition>
        per condition of the impossible video.
    """
    if pair_by not in scores.columns:
        raise ValueError(f"pair_by={pair_by!r} is not a column of the scores.")

    group_keys = list(group_keys)
    rows = []

    for key, probe_scores in scores.groupby(group_keys, sort=False):
        pair_correct: List[np.ndarray] = []
        pair_gap: List[np.ndarray] = []
        pair_condition: List[np.ndarray] = []
        group_correct: List[float] = []
        skipped = 0

        for _, group in probe_scores.groupby(pair_by, sort=False):
            impossible = group[group["label"] == 0]
            possible = group[group["label"] == 1]

            if impossible.empty or possible.empty:
                skipped += 1
                continue

            imp = impossible["surprise"].to_numpy(dtype=np.float64)
            pos = possible["surprise"].to_numpy(dtype=np.float64)

            correct = _compare(imp, pos)
            pair_correct.append(correct.ravel())
            pair_gap.append((imp[:, None] - pos[None, :]).ravel())
            pair_condition.append(
                np.repeat(impossible["condition"].to_numpy(), len(pos))
            )
            group_correct.append(
                float(_compare(np.array([imp.mean()]), np.array([pos.mean()]))[0, 0])
            )

        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_keys, key))
        num_groups = len(group_correct)
        row.update(pairs=0, groups=num_groups, skipped_groups=skipped)

        if pair_correct:
            correct = np.concatenate(pair_correct)
            conditions = np.concatenate(pair_condition)
            row.update(
                pairs=len(correct),
                pair_accuracy=correct.mean(),
                group_accuracy=float(np.mean(group_correct)),
                mean_surprise_gap=np.concatenate(pair_gap).mean(),
            )

            for condition in sorted(set(conditions)):
                row[f"pair_acc_{condition}"] = correct[conditions == condition].mean()
        else:
            row.update(
                pair_accuracy=np.nan, group_accuracy=np.nan, mean_surprise_gap=np.nan
            )

        rows.append(row)

    return pd.DataFrame(rows)


def skipped_fraction(summary: pd.DataFrame) -> float:
    """Fraction of pair_by groups skipped (lacking one of the labels)."""
    total = (summary["groups"] + summary["skipped_groups"]).sum()
    return float(summary["skipped_groups"].sum() / total) if total else 0.0


def main():
    parser = argparse.ArgumentParser(
        description="Paired surprise from a probe_scores.csv written by gaussian_probe.py."
    )
    parser.add_argument("scores_csv", type=str)
    parser.add_argument("--pair_by", choices=PAIR_BY, default="SceneIndex")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV; default probe_surprise_<pair_by>.csv next to the input.",
    )
    args = parser.parse_args()

    scores = pd.read_csv(args.scores_csv, dtype={"SceneIndex": str, "scene": str})
    group_keys = [key for key in PROBE_KEYS if key in scores.columns]
    summary = paired_surprise(scores, group_keys, args.pair_by)

    fraction = skipped_fraction(summary)

    if fraction > SKIPPED_WARNING_FRACTION:
        print(
            f"WARNING: {fraction:.0%} of {args.pair_by} groups lack a possible "
            "or an impossible video; try a coarser --pair_by."
        )

    output = Path(args.output) if args.output else Path(args.scores_csv).with_name(
        f"probe_surprise_{args.pair_by}.csv"
    )
    summary.to_csv(output, index=False)
    print(summary.to_string(index=False, float_format="%.4f"))
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
