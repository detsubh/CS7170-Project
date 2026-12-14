#!/usr/bin/env python3
"""
Collect the IntPhys2 probe results of the SSL baselines (VideoMAEv2, V-JEPA 1)
into one Excel workbook to share for the report.

Reads, for each model, from ROOT (default /scratch/$USER/7170):
    probes_<model>/probe_eval.csv, probe_eval_chunks3.csv        linear-probe metrics
    probes_<model>/probe_surprise.csv, probe_surprise_chunks3.csv paired surprise
    probes_<model>/probe_scores.csv, probe_scores_chunks3.csv     per-video scores
    cache_<model>/Main/cache_config.json, metadata.csv            setup, split sizes

Run on the cluster (pip install openpyxl into the venv first, if missing):
    ~/venvs/cs7170/bin/python scripts/ssl_baselines/make_results_sheet.py
    ~/venvs/cs7170/bin/python scripts/ssl_baselines/make_results_sheet.py --root /scratch/$USER/7170 --out ~/ssl_probe_results.xlsx

Physion++ results (probes_<model>_physionpp/, cache_<model>/PhysionPP; README step 5):
    ~/venvs/cs7170/bin/python scripts/ssl_baselines/make_results_sheet.py --dataset physionpp

Or on a laptop, after copying the probes_* folders and the cache_*/Main folders
(only cache_config.json and metadata.csv are read) into one directory:
    python make_results_sheet.py --root ./results

A model whose files are missing is skipped with a warning, so it also works
while one model is still running.
"""

import argparse
import datetime as dt
import getpass
import json
import os
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# (display name, probes folder, cache folder)
MODELS = [
    ("VideoMAEv2", "probes_videomae", "cache_videomaev2"),
    ("V-JEPA 1", "probes_vjepa1", "cache_vjepa1"),
]
# --dataset: probe folder suffix, cache split, label for titles, README lines that differ
DATASETS = {
    "intphys2": dict(suffix="", split="Main", label="IntPhys2 (Main)",
                     label_def="label: 1 = possible, 0 = impossible. score = logit(possible) - logit(impossible); surprise = -score.",
                     split_def="Split: by scene with split_seed 42 and train fraction 0.7, the same as the CogVideoX probes, so "
                               "all models are tested on the same scenes."),
    "physionpp": dict(suffix="_physionpp", split="PhysionPP", label="Physion++",
                      label_def="label: 1 = the target touches the zone ('1_Possible' in metadata), 0 = it doesn't. Encoders "
                                "see only frames 0 .. start_frame_for_prediction - 1 (Physion++ protocol). condition = scenario. "
                                "Pairs (SceneIndex T<n>) are the official copy0/copy1 trials with opposite outcomes; pair_accuracy = "
                                "the no-contact video gets the higher 'surprise' (lower contact score).",
                      split_def="Split: fixed, as in Physion++: probe fit on the 800 readout trials, tested on the official test "
                                "list (testdata_v1/physionpp-*_merge_*.csv)."),
}
DS = DATASETS["intphys2"]

# (display name, file suffix)
POOLINGS = [("mean", ""), ("chunks (3)", "_chunks3")]

# Probe and split settings used by scripts/ssl_baselines/run_ssl_baselines.sbatch (from
# models/<model>/probe.py main(); the sbatch overrides only paths, mode,
# feature_pooling and pair_by).
PROBE_SETTINGS = [
    ("Probe", "linear (one per layer), cross-entropy"),
    ("Optimizer", "Adam, lr 0.001, batch 32, 200 epochs"),
    ("Feature standardization", "train mean/std"),
    ("Probe seed", "0"),
    ("Train/test split", "by scene, train_subset_fraction 0.7, split_seed 42 (same as the CogVideoX probes)"),
    ("Pooling: mean", "average over all tokens"),
    ("Pooling: chunks (3)", "spatial mean per temporal slice, 3 contiguous groups of slices averaged and concatenated"),
    ("Paired surprise grouping", "pair_by = SceneIndex"),
    ("Surprise", "logit(impossible) - logit(possible); score = -surprise"),
]

FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="1F3864")
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF")
TITLE_FONT = Font(name=FONT, bold=True, size=14)
BOLD = Font(name=FONT, bold=True)
BODY = Font(name=FONT)
NOTE = Font(name=FONT, italic=True, color="595959")
THIN = Side(style="thin", color="BFBFBF")
METRIC_FORMAT = "0.000"


def warn(message: str):
    print(f"WARNING: {message}", file=sys.stderr)


def read_csv(path: Path):
    if not path.is_file():
        return None
    return pd.read_csv(path)


def load_model(root: Path, name: str, probes_dir: str, cache_dir: str):
    """Everything the workbook needs for one model, or None if nothing is there."""
    probes = root / f"{probes_dir}{DS['suffix']}"
    cache = root / cache_dir / DS["split"]

    config_path = cache / "cache_config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    if not config:
        warn(f"{config_path} not found: {name} setup details will be blank.")
    n_layers = len(config.get("layers", [])) or None

    metadata = read_csv(cache / "metadata.csv")

    metrics, surprise, scores = [], [], []
    for pooling, suffix in POOLINGS:
        ev = read_csv(probes / f"probe_eval{suffix}.csv")
        su = read_csv(probes / f"probe_surprise{suffix}.csv")
        sc = read_csv(probes / f"probe_scores{suffix}.csv")
        if ev is None:
            warn(f"{probes / f'probe_eval{suffix}.csv'} not found: skipping {name}, {pooling}.")
            continue
        # One noise seed (the encoders have none): keep the per-probe rows.
        ev = ev[(ev["statistic"] == "value") & (ev["setting"] == "same_seed")]
        ev = ev.drop(columns=["timestep", "setting", "statistic", "train_seed", "test_seed"], errors="ignore")
        metrics.append(ev.assign(model=name, pooling=pooling))
        if su is not None:
            su = su[su["train_seed"] == su["test_seed"]]
            su = su.drop(columns=["timestep", "train_seed", "test_seed"], errors="ignore")
            surprise.append(su.assign(model=name, pooling=pooling))
        else:
            warn(f"probe_surprise{suffix}.csv missing for {name}.")
        if sc is not None:
            sc = sc.drop(columns=["timestep", "train_seed", "test_seed"], errors="ignore")
            scores.append(sc.assign(model=name, pooling=pooling))

    if not metrics:
        return None

    metrics = pd.concat(metrics, ignore_index=True)
    if n_layers is None:
        n_layers = int(metrics["layer"].max()) + 1
    metrics["n_layers"] = n_layers
    surprise = pd.concat(surprise, ignore_index=True) if surprise else None
    scores = pd.concat(scores, ignore_index=True) if scores else None

    split = {}
    if scores is not None:
        test_names = set(scores["name"])
        split["Test videos"] = len(test_names)
        split["Test scenes"] = scores.drop_duplicates("name")["scene"].nunique()
        if metadata is not None:
            train = metadata[~metadata["name"].isin(test_names)]
            split["Train videos"] = len(train)
            split["Train scenes"] = train["scene"].nunique()
            split["Total videos"] = len(metadata)
    return dict(name=name, config=config, n_layers=n_layers, metrics=metrics,
                surprise=surprise, scores=scores, split=split)


def ordered(df: pd.DataFrame, first, tail_prefixes=()):
    """Put the given columns first and condition columns (acc_*, auroc_*, ...) last, sorted."""
    tail = sorted(c for c in df.columns if c.startswith(tail_prefixes) and c not in first)
    middle = [c for c in df.columns if c not in first and c not in tail]
    return df[first + middle + tail]


def style_header(ws, row: int, ncols: int, start_col: int = 1):
    for col in range(start_col, start_col + ncols):
        cell = ws.cell(row=row, column=col)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(bottom=THIN)
    ws.row_dimensions[row].height = 32


def write_table(ws, df: pd.DataFrame, formats: dict, start_row: int = 1):
    """Write df with a styled header; formats maps column name -> number format."""
    for j, col in enumerate(df.columns, start=1):
        ws.cell(row=start_row, column=j, value=col)
    style_header(ws, start_row, len(df.columns))
    for i, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for j, value in enumerate(row, start=1):
            if isinstance(value, float) and pd.isna(value):
                value = None
            elif hasattr(value, "item"):
                value = value.item()
            cell = ws.cell(row=i, column=j, value=value)
            cell.font = BODY
            fmt = formats.get(df.columns[j - 1])
            if fmt:
                cell.number_format = fmt
    for j, col in enumerate(df.columns, start=1):
        width = max(len(str(col)), *(len(f"{v:.3f}" if isinstance(v, float) else str(v)) for v in df.iloc[:200, j - 1]))
        ws.column_dimensions[get_column_letter(j)].width = min(max(10, width + 2), 45)
    ws.freeze_panes = ws.cell(row=start_row + 1, column=3)
    ws.auto_filter.ref = f"A{start_row}:{get_column_letter(len(df.columns))}{start_row + len(df)}"


def build(models, out: Path, root: Path):
    wb = Workbook()
    readme = wb.active
    readme.title = "README"
    summary_ws = wb.create_sheet("Summary")
    metrics_ws = wb.create_sheet("Probe metrics")
    surprise_ws = wb.create_sheet("Paired surprise")
    setup_ws = wb.create_sheet("Setup")
    scores_ws = wb.create_sheet("Per-video scores")

    # ---------------- Probe metrics (data) ----------------
    metrics = pd.concat([m["metrics"] for m in models], ignore_index=True)
    metrics["relative_depth"] = (metrics["layer"] + 1) / metrics["n_layers"]
    metrics = metrics.sort_values(["model", "pooling", "layer"], kind="stable")
    metrics = ordered(metrics, ["model", "pooling", "layer", "n_layers", "relative_depth",
                                "accuracy", "auroc", "loss"], ("acc_", "auroc_"))
    metric_formats = {c: METRIC_FORMAT for c in metrics.columns
                      if c in ("accuracy", "auroc", "loss") or c.startswith(("acc_", "auroc_"))}
    metric_formats["relative_depth"] = "0.0%"
    write_table(metrics_ws, metrics, metric_formats)
    m_rows = len(metrics) + 1
    m_col = {c: get_column_letter(i) for i, c in enumerate(metrics.columns, start=1)}

    # ---------------- Paired surprise (data) ----------------
    surprise = [m["surprise"] for m in models if m["surprise"] is not None]
    s_col, s_rows = None, 0
    if surprise:
        surprise = pd.concat(surprise, ignore_index=True)
        n_layers = {m["name"]: m["n_layers"] for m in models}
        surprise["relative_depth"] = (surprise["layer"] + 1) / surprise["model"].map(n_layers)
        surprise = surprise.sort_values(["model", "pooling", "layer"], kind="stable")
        surprise = ordered(surprise, ["model", "pooling", "layer", "relative_depth", "pair_accuracy",
                                      "group_accuracy", "mean_surprise_gap", "pairs", "groups",
                                      "skipped_groups"], ("pair_acc_",))
        s_formats = {c: METRIC_FORMAT for c in surprise.columns
                     if c in ("pair_accuracy", "group_accuracy", "mean_surprise_gap") or c.startswith("pair_acc_")}
        s_formats["relative_depth"] = "0.0%"
        write_table(surprise_ws, surprise, s_formats)
        s_rows = len(surprise) + 1
        s_col = {c: get_column_letter(i) for i, c in enumerate(surprise.columns, start=1)}
    else:
        surprise_ws["A1"] = "No probe_surprise*.csv files found."

    # ---------------- Per-video scores (data) ----------------
    scores = [m["scores"] for m in models if m["scores"] is not None]
    if scores:
        scores = pd.concat(scores, ignore_index=True)
        scores = scores.sort_values(["model", "pooling", "layer", "SceneIndex", "name"], kind="stable")
        scores = ordered(scores, ["model", "pooling", "layer", "name", "SceneIndex", "scene",
                                  "condition", "label", "score", "surprise"])
        write_table(scores_ws, scores, {"score": "0.0000", "surprise": "0.0000"})
        scores_ws.column_dimensions["D"].width = 18
    else:
        scores_ws["A1"] = "No probe_scores*.csv files found."

    # ---------------- Summary (formulas over the data sheets) ----------------
    ws = summary_ws
    ws["A1"] = f"{DS['label']} linear-probe results: SSL baselines"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = ("Formulas over the 'Probe metrics' and 'Paired surprise' sheets. Chance = 0.5 for "
                "accuracy, AUROC and pair accuracy. One probe per layer; single seed, so no error bars.")
    ws["A2"].font = NOTE
    headers = ["Model", "Pooling", "Layers", "Best AUROC", "Layer (best AUROC)", "Relative depth",
               "Accuracy at that layer", "Mean AUROC over layers", "Best accuracy",
               "Best pair accuracy", "Layer (best pair acc.)"]
    hr = 4
    for j, h in enumerate(headers, start=1):
        ws.cell(row=hr, column=j, value=h)
    style_header(ws, hr, len(headers))

    def rng(col):  # absolute range over the data rows of 'Probe metrics'
        return f"'Probe metrics'!${m_col[col]}$2:${m_col[col]}${m_rows}"

    def srng(col):
        return f"'Paired surprise'!${s_col[col]}$2:${s_col[col]}${s_rows}"

    r = hr + 1
    combos = [(m["name"], m["n_layers"], p) for m in models for p, _ in POOLINGS
              if ((metrics["model"] == m["name"]) & (metrics["pooling"] == p)).any()]
    for name, n_layers, pooling in combos:
        crit = f'{rng("model")},$A{r},{rng("pooling")},$B{r}'
        ws.cell(row=r, column=1, value=name)
        ws.cell(row=r, column=2, value=pooling)
        ws.cell(row=r, column=3, value=n_layers)
        ws.cell(row=r, column=4, value=f"=_xlfn.MAXIFS({rng('auroc')},{crit})")
        # Shallowest layer reaching the best AUROC (MINIFS handles ties).
        ws.cell(row=r, column=5, value=f"=_xlfn.MINIFS({rng('layer')},{crit},{rng('auroc')},$D{r})")
        ws.cell(row=r, column=6, value=f"=($E{r}+1)/$C{r}")
        ws.cell(row=r, column=7, value=f"=AVERAGEIFS({rng('accuracy')},{crit},{rng('layer')},$E{r})")
        ws.cell(row=r, column=8, value=f"=AVERAGEIFS({rng('auroc')},{crit})")
        ws.cell(row=r, column=9, value=f"=_xlfn.MAXIFS({rng('accuracy')},{crit})")
        if s_col:
            scrit = f'{srng("model")},$A{r},{srng("pooling")},$B{r}'
            ws.cell(row=r, column=10, value=f"=IFERROR(_xlfn.MAXIFS({srng('pair_accuracy')},{scrit}),\"\")")
            ws.cell(row=r, column=11, value=f"=IFERROR(_xlfn.MINIFS({srng('layer')},{scrit},{srng('pair_accuracy')},$J{r}),\"\")")
        for j in range(1, len(headers) + 1):
            c = ws.cell(row=r, column=j)
            c.font = BODY
            c.border = Border(bottom=THIN)
        for j in (4, 7, 8, 9, 10):
            ws.cell(row=r, column=j).number_format = METRIC_FORMAT
        ws.cell(row=r, column=6).number_format = "0.0%"
        r += 1
    last_summary_row = r - 1
    widths = [14, 13, 8, 11, 12, 11, 13, 14, 11, 12, 13]
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A5"
    ws.cell(row=hr, column=5).comment = Comment(
        "Encoder block index, 0-based. If several layers tie, the shallowest is shown.", "results script")
    ws.cell(row=hr, column=6).comment = Comment(
        "(layer + 1) / number of blocks: compares the 12-block VideoMAEv2 with the 24-block V-JEPA.",
        "results script")

    # Chart: AUROC by relative depth, one line per model x pooling (data blocks are contiguous).
    chart = ScatterChart()
    chart.title = f"Probe AUROC by relative layer depth ({DS['label']})"
    chart.style = 13
    chart.x_axis.title = "Relative depth (layer + 1) / blocks"
    chart.y_axis.title = "Test AUROC"
    chart.x_axis.number_format = "0%"
    chart.x_axis.scaling.min = 0
    chart.x_axis.scaling.max = 1
    chart.y_axis.scaling.min = 0.4
    chart.height, chart.width = 9, 18
    x_idx = list(metrics.columns).index("relative_depth") + 1
    y_idx = list(metrics.columns).index("auroc") + 1
    row0 = 2
    for (name, pooling), block in metrics.groupby(["model", "pooling"], sort=False):
        start, end = row0, row0 + len(block) - 1
        xs = Reference(metrics_ws, min_col=x_idx, min_row=start, max_row=end)
        ys = Reference(metrics_ws, min_col=y_idx, min_row=start, max_row=end)
        series = Series(ys, xs, title=f"{name}, {pooling}")
        series.marker.symbol = "circle"
        series.marker.size = 5
        chart.series.append(series)
        row0 = end + 1
    chart.roundedCorners = False
    chart.legend.position = "b"
    chart.legend.overlay = False
    chart.title.overlay = False
    chart.x_axis.title.overlay = False
    chart.y_axis.title.overlay = False
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    ws.add_chart(chart, f"A{last_summary_row + 3}")

    # ---------------- Setup ----------------
    ws = setup_ws
    ws["A1"] = "Model and probe setup"
    ws["A1"].font = TITLE_FONT
    keys = [("Checkpoint", "checkpoint_path"), ("Architecture", "arch"), ("Checkpoint key", "checkpoint_key"),
            ("Frames sampled", "num_frames"), ("Encoder frames", "encoder_frames"),
            ("Drop first frame", "drop_first_frame"), ("Height (px)", "height"), ("Width (px)", "width"),
            ("Resize mode", "resize_mode"), ("Model dtype", "model_dtype"), ("Cache dtype", "dtype"),
            ("Layers cached", "layers"), ("Cache pooling", "pooling")]
    split_keys = ["Train videos", "Train scenes", "Test videos", "Test scenes", "Total videos"]
    ws.cell(row=3, column=1, value="Setting")
    for j, m in enumerate(models, start=2):
        ws.cell(row=3, column=j, value=m["name"])
    style_header(ws, 3, len(models) + 1)
    r = 4
    for label, key in keys:
        ws.cell(row=r, column=1, value=label).font = BOLD
        for j, m in enumerate(models, start=2):
            v = m["config"].get(key, "")
            if key == "checkpoint_path" and v:
                v = Path(v).name
            if isinstance(v, list):
                v = f"{min(v)}-{max(v)} ({len(v)} blocks)" if v and all(isinstance(x, int) for x in v) else str(v)
            ws.cell(row=r, column=j, value=v if not isinstance(v, bool) else str(v)).font = BODY
        r += 1
    for label in split_keys:
        ws.cell(row=r, column=1, value=label).font = BOLD
        for j, m in enumerate(models, start=2):
            ws.cell(row=r, column=j, value=m["split"].get(label, "")).font = BODY
        r += 1
    r += 1
    ws.cell(row=r, column=1, value="Probe settings (both models)").font = BOLD
    r += 1
    for label, value in PROBE_SETTINGS:
        if label == "Train/test split" and DS["split"] == "PhysionPP":
            value = "fixed: fit on the 800 readout trials, test on the official test list (768)"
        ws.cell(row=r, column=1, value=label).font = BOLD
        ws.cell(row=r, column=2, value=value).font = BODY
        r += 1
    r += 1
    ws.cell(row=r, column=1, value=(f"Source: cache_config.json and metadata.csv in cache_<model>/{DS['split']}; probe "
                                    "settings from models/<model>/probe.py as run by scripts/ssl_baselines/run_ssl_baselines.sbatch.")).font = NOTE
    ws.column_dimensions["A"].width = 28
    for j in range(2, len(models) + 2):
        ws.column_dimensions[get_column_letter(j)].width = 40

    # ---------------- README ----------------
    ws = readme
    lines = [
        (f"{DS['label']} linear-probe results: SSL baselines (VideoMAEv2, V-JEPA 1)", TITLE_FONT),
        (f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} from {root}", NOTE),
        ("", None),
        ("Sheets", BOLD),
        ("Summary: best and mean AUROC per model and pooling, best pair accuracy, and an AUROC-by-depth chart. "
         "All values are formulas over the data sheets.", BODY),
        ("Probe metrics: one row per model x pooling x layer. Test accuracy, AUROC and cross-entropy "
         "(loss), overall and per condition (acc_<condition>, auroc_<condition>).", BODY),
        ("Paired surprise: per layer, the fraction of matched possible/impossible pairs (grouped by "
         "SceneIndex) where the impossible video gets the higher surprise (pair_accuracy), the same per "
         "group (group_accuracy) and per condition (pair_acc_<condition>).", BODY),
        ("Setup: input protocol per model, train/test split sizes, probe settings.", BODY),
        ("Per-video scores: every test video's probe score and surprise, per model, pooling and layer "
         "(for further analysis or significance tests).", BODY),
        ("", None),
        ("Definitions", BOLD),
        (DS["label_def"], BODY),
        ("Pooling 'mean': average of all tokens. 'chunks (3)': time-pooled features split into 3 contiguous "
         "chunks, averaged within each and concatenated (V-JEPA: 8 slices -> 3/3/2; VideoMAEv2: 24 -> 8/8/8).", BODY),
        ("relative_depth = (layer + 1) / number of encoder blocks (VideoMAEv2 12, V-JEPA 24).", BODY),
        ("", None),
        ("Caveats for the report", BOLD),
        ("Single probe seed and no noise seeds (the encoders see clean video), so there are no error bars; "
         "the 'cross seed' results of the CogVideoX pipeline don't apply.", BODY),
        ("VideoMAEv2 here is VideoREPA's teacher (vit_b_k710_dl_from_giant): MAE-pretrained, then "
         "supervised-fine-tuned on Kinetics-710 and distilled; not a purely self-supervised model.", BODY),
        ("V-JEPA sees 16 frames sampled over the whole clip, so brief violations can fall between "
         "sampled frames; VideoMAEv2 sees 48 frames (CogVideoX frames 1-48).", BODY),
        ("The V-JEPA 3/3/2 chunk split is provisional (to be agreed with the CogVideoX probes).", BODY),
        (DS["split_def"], BODY),
    ]
    for i, (text, font) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=text)
        if font:
            c.font = font
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 120

    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)


def main():
    default_root = Path("/scratch") / os.environ.get("USER", getpass.getuser()) / "7170"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=default_root,
                        help=f"folder holding probes_* and cache_* (default {default_root})")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="intphys2",
                        help="intphys2 (probes_<model>/, cache_<model>/Main) or physionpp "
                             "(probes_<model>_physionpp/, cache_<model>/PhysionPP)")
    parser.add_argument("--out", type=Path, default=None,
                        help="default ~/ssl_probe_results[_physionpp]_<date>.xlsx")
    args = parser.parse_args()
    global DS
    DS = DATASETS[args.dataset]
    if args.out is None:
        args.out = Path.home() / f"ssl_probe_results{DS['suffix']}_{dt.date.today()}.xlsx"

    models = [m for m in (load_model(args.root, *spec) for spec in MODELS) if m is not None]
    if not models:
        sys.exit(f"No probe results found under {args.root} (expected probes_videomae{DS['suffix']}/, probes_vjepa1{DS['suffix']}/).")
    build(models, args.out, args.root)
    print(f"Wrote {args.out}  ({', '.join(m['name'] for m in models)})")


if __name__ == "__main__":
    main()
