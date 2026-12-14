#!/usr/bin/env python3

"""
Copy the RGB videos of selected Physion++ categories out of the raw readout
and test downloads into one flat folder per category, with a CSV of labels
and timing frames.

Settings are in the preprocess_physion section of models/DiTs/args.yaml:
readout_data_root, test_data_root, output_readout_data_root,
output_test_data_root, categories (e.g. mass_dominoes_pp), overwrite.

Source layout (raw download):

    <readout_data_root>/readout_data_v1/<category>/<sub>/NNNN_img.mp4, NNNN.pkl
    <test_data_root>/testdata_v1/<category>-copy{0,1}/<sub>/NNNN_img.mp4, NNNN.pkl
    <test_data_root>/testdata_v1/physionpp-*_merge_*.csv   official test list

copy0 and copy1 hold matched pairs: the same <sub>/NNNN in both starts from
the same scene but has a different latent property and the opposite label.
The test folders hold more trials than the benchmark; only the official ones
(listed in the merge CSVs, 192 per property) are copied.

Output layout (per split):

    <output_root>/<category>/
        videos/<video_name>.mp4
        metadata.csv

video_name follows the official CSV naming without the _img.mp4 suffix:
<category>_<sub>_<NNNN> (readout) or <category>-copy<k>_<sub>_<NNNN> (test).

metadata.csv columns:
    video_name
    label                       1 if the red object hits the yellow one, else 0
    start_frame_of_the_clip     first frame of the post-curtain scene
    start_frame_after_curtain   offset from start_frame_of_the_clip
    start_frame_for_prediction  frames before it are observable
    scenario_subfolder, source_path (relative to the split root)
    test only: copy (0/1), pair_id (<sub>_<NNNN>, shared by a matched pair),
               official (always 1, since only official trials are copied)
Timing columns are empty for scenarios without a curtain.

metadata.csv is written last, so a category without it is incomplete. A
category with metadata.csv is skipped unless overwrite is True; an incomplete
one is rebuilt, reusing videos already copied with the right size.

    python preprocess_physion.py
"""

import csv
import glob
import os
import pickle
import shutil
from pathlib import Path

import yaml
from tqdm import tqdm

CONFIG_PATH = Path(__file__).resolve().parent / "models" / "DiTs" / "args.yaml"
READOUT_SUBDIR = "readout_data_v1"
TEST_SUBDIR = "testdata_v1"
TIMING_KEYS = (
    "start_frame_of_the_clip",
    "start_frame_after_curtain",
    "start_frame_for_prediction",
)


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)["preprocess_physion"]


def read_static(pkl_path):
    """Label and timing frames of one trial, as plain Python ints or None."""
    with open(pkl_path, "rb") as f:
        static = pickle.load(f)["static"]
    row = {"label": int(bool(static["does_target_contact_zone"]))}
    for key in TIMING_KEYS:
        value = static.get(key)
        row[key] = None if value is None else int(value)
    return row


def load_official_set(test_dir):
    """Relative paths (copyK dir/sub/NNNN_img.mp4) of the official test trials."""
    official = set()
    for csv_path in sorted(glob.glob(os.path.join(test_dir, "physionpp-*_merge_*.csv"))):
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                path = row["full_stim_paths"].replace("\\", "/")
                official.add(path.split("dump_1102_output/", 1)[1])
    if not official:
        raise FileNotFoundError(f"No physionpp-*_merge_*.csv found in {test_dir}")
    return official


def collect_trials(split_dir, category, is_test):
    """Yield (source_dir_name, sub, idx, mp4_path, pkl_path) for one category."""
    source_dirs = [f"{category}-copy0", f"{category}-copy1"] if is_test else [category]
    for source in source_dirs:
        source_path = os.path.join(split_dir, source)
        if not os.path.isdir(source_path):
            raise FileNotFoundError(f"Category folder not found: {source_path}")
        for mp4 in sorted(glob.glob(os.path.join(source_path, "*", "*_img.mp4"))):
            sub = os.path.basename(os.path.dirname(mp4))
            idx = os.path.basename(mp4)[: -len("_img.mp4")]
            pkl = os.path.join(os.path.dirname(mp4), f"{idx}.pkl")
            if not os.path.exists(pkl):
                print(f"Warning: missing {pkl}; skipping this trial")
                continue
            yield source, sub, idx, mp4, pkl


def copy_if_needed(src, dst):
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
        return
    shutil.copy2(src, dst)


def process_category(split_dir, out_root, category, is_test, overwrite, official):
    split_name = "test" if is_test else "readout"
    out_dir = os.path.join(out_root, category)
    csv_path = os.path.join(out_dir, "metadata.csv")

    if os.path.exists(csv_path) and not overwrite:
        print(f"[{split_name}] {category}: already processed, skipping")
        return
    if overwrite and os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    videos_dir = os.path.join(out_dir, "videos")
    os.makedirs(videos_dir, exist_ok=True)

    trials = list(collect_trials(split_dir, category, is_test))
    if is_test:
        trials = [t for t in trials if f"{t[0]}/{t[1]}/{t[2]}_img.mp4" in official]
    rows = []
    for source, sub, idx, mp4, pkl in tqdm(trials, desc=f"[{split_name}] {category}"):
        video_name = f"{source}_{sub}_{idx}"
        copy_if_needed(mp4, os.path.join(videos_dir, f"{video_name}.mp4"))

        rel_path = f"{source}/{sub}/{idx}_img.mp4"
        row = {"video_name": video_name, **read_static(pkl),
               "scenario_subfolder": sub, "source_path": rel_path}
        if is_test:
            row["copy"] = int(source.rsplit("-copy", 1)[1])
            row["pair_id"] = f"{sub}_{idx}"
            row["official"] = 1
        rows.append(row)

    fields = ["video_name", "label", *TIMING_KEYS, "scenario_subfolder", "source_path"]
    if is_test:
        fields += ["copy", "pair_id", "official"]
    tmp_path = csv_path + ".tmp"
    with open(tmp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row[k] is None else row[k] for k in fields})
    os.replace(tmp_path, csv_path)

    positives = sum(r["label"] for r in rows)
    summary = f"{len(rows)} videos, label 1/0 = {positives}/{len(rows) - positives}"
    print(f"[{split_name}] {category}: {summary} -> {out_dir}")


def main():
    config = load_config()
    categories = config["categories"]
    overwrite = bool(config.get("overwrite", False))

    readout_dir = os.path.join(config["readout_data_root"], READOUT_SUBDIR)
    test_dir = os.path.join(config["test_data_root"], TEST_SUBDIR)
    official = load_official_set(test_dir)

    for category in categories:
        process_category(readout_dir, config["output_readout_data_root"],
                         category, False, overwrite, official)
    for category in categories:
        process_category(test_dir, config["output_test_data_root"],
                         category, True, overwrite, official)


if __name__ == "__main__":
    main()
