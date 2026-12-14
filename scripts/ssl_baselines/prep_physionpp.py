#!/usr/bin/env python
"""
Turn the Physion++ readout and test sets into an IntPhys2-style split that
cache_features.py can read, without changing the repo code.

Input (unzipped readout_data.zip and test_data.zip, README step 5):
    <src>/readout_data_v1/<scenario>_pp/<variant>/NNNN_img.mp4 + NNNN.pkl
    <src>/testdata_v1/physionpp-*_merge_*.csv                  (official test list)
    <src>/testdata_v1/<scenario>_pp-copy{0,1}/<variant>/NNNN_img.mp4

Output:
    <out>/PhysionPP/metadata.csv
    <out>/PhysionPP/videos/<name>.mp4   frames 0 .. start_frame_for_prediction - 1

Protocol (Physion++ paper): the model sees the video only up to
start_frame_for_prediction, i.e. the property-inference part and the start of
the prediction clip, never the outcome. Label 1 = the target touches the zone.
Readout trials (800) train the probe, the official test list (copy0/copy1
pairs with opposite outcomes) tests it; the sbatch splits on the name prefix
(readout_ / test_) when SPLIT=PhysionPP.

metadata.csv uses IntPhys2's columns so the loaders work unchanged:
    name        readout_<scenario>_<variant>_NNNN or test_<scenario>_copyK_<variant>_NNNN
    SceneIndex  R<n> per readout trial; T<n> shared by a test copy0/copy1 pair
                (pair_by=SceneIndex then compares the two copies)
    condition   scenario, e.g. bouncy_wall
    type        1_Possible if the target contacts the zone, else 2_Impossible
                (the loaders map these to label 1 / 0; "possible" here just means
                "contact")
plus extra columns (subset, property, scenario, variant, trial, copy,
start_frame, contact, source) that the loaders ignore.

Usage (CPU only; on a compute node, e.g.
  srun --partition=short --cpus-per-task=8 --mem=8G --time=01:00:00 \
       ~/venvs/cs7170/bin/python -I scripts/ssl_baselines/prep_physionpp.py):
    python -I scripts/ssl_baselines/prep_physionpp.py [--src DIR] [--out DIR] [--workers N] [--limit N]
Re-running skips clips that already exist, so a timed-out run can be resumed.
"""
import argparse
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np  # noqa: F401  (needed by the restricted unpickler)
import pandas as pd

SPLIT = "PhysionPP"
SCRATCH = Path("/scratch") / os.environ.get("USER", "user") / "7170"

# The trial .pkl files are untrusted: only numpy arrays, dtypes, scalars and
# bytes may be rebuilt, nothing that can run code.
ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("_codecs", "encode"),
} | {
    # plain data types: rebuilding these can't run code
    ("builtins", t) for t in ("str", "bytes", "bytearray", "int", "float", "complex", "bool",
                              "list", "tuple", "dict", "set", "frozenset", "slice", "range")
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked class in pickle: {module}.{name}")


def read_static(pkl_path: Path) -> dict:
    try:
        with open(pkl_path, "rb") as file:
            return SafeUnpickler(file).load()["static"]
    except pickle.UnpicklingError as error:
        raise SystemExit(f"{pkl_path}: {error}") from None


def to_bool(value) -> bool:
    if isinstance(value, (bytes, np.ndarray)):
        value = value.item() if isinstance(value, np.ndarray) else value.decode()
    return str(value).strip().lower() in ("true", "1")


def property_of(scenario: str) -> str:
    return scenario.split("_", 1)[0]  # bouncy, deform, friction, mass


def readout_rows(src: Path) -> list:
    rows = []
    videos = sorted((src / "readout_data_v1").glob("*_pp/*/*_img.mp4"))
    if not videos:
        sys.exit(f"No readout videos under {src / 'readout_data_v1'} (unzip readout_data.zip there).")
    for video in videos:
        trial = video.name.split("_", 1)[0]
        variant, scenario = video.parent.name, video.parent.parent.name[: -len("_pp")]
        pkl = video.with_name(f"{trial}.pkl")
        if not pkl.is_file():
            print(f"skip (no pkl): {video}", file=sys.stderr)
            continue
        static = read_static(pkl)
        start = int(np.asarray(static["start_frame_for_prediction"]).item())
        contact = to_bool(static["does_target_contact_zone"])
        rows.append(dict(
            subset="readout", scenario=scenario, variant=variant, trial=trial, copy="",
            start_frame=start, contact=contact, source=str(video),
            name=f"readout_{scenario}_{variant}_{trial}",
        ))
    return rows


def test_rows(src: Path) -> list:
    csvs = sorted((src / "testdata_v1").glob("physionpp-*_merge_*.csv"))
    if not csvs:
        sys.exit(f"No test CSVs under {src / 'testdata_v1'} (unzip test_data.zip there).")
    rows = []
    for csv in csvs:
        df = pd.read_csv(csv, dtype=str)
        for _, r in df.iterrows():
            # .../<scenario>_pp-copyK/<variant>/NNNN_img.mp4 (absolute paths from the authors' disk)
            copy_dir, variant, file_name = r["full_stim_paths"].replace("\\", "/").split("/")[-3:]
            scenario, copy = copy_dir.split("_pp-")
            trial = file_name.split("_", 1)[0]
            rows.append(dict(
                subset="test", scenario=scenario, variant=variant, trial=trial, copy=copy,
                start_frame=int(r["start_frame_for_prediction"]),
                contact=to_bool(r["target_hit_zone_labels"]),
                source=str(src / "testdata_v1" / copy_dir / variant / file_name),
                name=f"test_{scenario}_{copy}_{variant}_{trial}",
            ))
    return rows


def build_metadata(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df["name"].duplicated().any():
        sys.exit(f"Duplicate names, e.g. {df.loc[df['name'].duplicated(), 'name'].iloc[0]}")
    readout = df["subset"] == "readout"
    df.loc[readout, "SceneIndex"] = [f"R{i:04d}" for i in range(readout.sum())]
    # A test pair = same scenario, variant and trial in copy0 and copy1
    keys = df.loc[~readout, ["scenario", "variant", "trial"]].apply(tuple, axis=1)
    pair_ids = {key: f"T{i:04d}" for i, key in enumerate(sorted(set(keys)))}
    df.loc[~readout, "SceneIndex"] = keys.map(pair_ids)
    df["condition"] = df["scenario"]
    df["property"] = df["scenario"].map(property_of)
    df["type"] = np.where(df["contact"], "1_Possible", "2_Impossible")
    df["file_name"] = "videos/" + df["name"] + ".mp4"
    first = ["name", "SceneIndex", "file_name", "condition", "type"]
    return df[first + [c for c in df.columns if c not in first]]


def trim(ffmpeg: str, source: str, target: Path, frames: int) -> str:
    if target.is_file():
        return "kept"
    tmp = target.with_suffix(".tmp.mp4")
    cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", source,
           "-frames:v", str(frames), "-an", "-c:v", "libx264", "-crf", "10",
           "-pix_fmt", "yuv420p", str(tmp)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        return f"FAILED {source}: {result.stderr.strip()[:300]}"
    tmp.rename(target)
    return "made"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=SCRATCH / "PhysionPP",
                        help="folder holding readout_data_v1/ and testdata_v1/")
    parser.add_argument("--out", type=Path, default=SCRATCH / "PhysionPP_ip2",
                        help="DATA_ROOT for the sbatch; the split goes in <out>/PhysionPP")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    parser.add_argument("--limit", type=int, default=0, help="only the first N readout and N test videos (quick check)")
    args = parser.parse_args()

    import imageio_ffmpeg  # in the venv (imageio-ffmpeg); ships its own ffmpeg binary
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    readout, test = readout_rows(args.src), test_rows(args.src)
    if args.limit:
        readout, test = readout[: args.limit], test[: 2 * (args.limit // 2)]
    df = build_metadata(readout + test)

    missing = [p for p in df["source"] if not Path(p).is_file()]
    if missing:
        sys.exit(f"{len(missing)} listed videos are missing, e.g. {missing[0]}")

    split_dir = args.out / SPLIT
    (split_dir / "videos").mkdir(parents=True, exist_ok=True)
    print(f"{len(readout)} readout + {len(test)} test videos -> {split_dir} ({args.workers} workers)")

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(
            lambda r: trim(ffmpeg, r.source, split_dir / r.file_name, r.start_frame),
            df.itertuples(),
        ))
    failed = [r for r in results if r.startswith("FAILED")]
    for line in failed[:10]:
        print(line, file=sys.stderr)
    print(f"clips: {results.count('made')} made, {results.count('kept')} already there, {len(failed)} failed")
    if failed:
        sys.exit("Not writing metadata.csv until every clip exists; rerun to retry the failed ones.")

    df.to_csv(split_dir / "metadata.csv", index=False)

    test_df = df[df["subset"] == "test"]
    pairs = test_df.groupby("SceneIndex")["contact"].agg(["size", "nunique"])
    print(f"wrote {split_dir / 'metadata.csv'}")
    print(df.groupby(["subset", "property"])["contact"].agg(videos="size", contact_rate="mean").to_string())
    print(f"test pairs: {len(pairs)}; with 2 copies and opposite labels: "
          f"{int(((pairs['size'] == 2) & (pairs['nunique'] == 2)).sum())}")
    print(f"start_frame_for_prediction: min {df['start_frame'].min()}, max {df['start_frame'].max()}")


if __name__ == "__main__":
    main()
