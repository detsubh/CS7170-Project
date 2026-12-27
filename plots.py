"""Probe-result tables and figures for the four feature extractors on both benchmarks.

Models: CogVideoX-2B and VideoREPA-2B (DiTs; forward- and inverse-noised caches), VideoMAEv2 and
V-JEPA (clean-video encoders). Benchmarks: IntPhys 2 (phys2) and Physion++ (physion_pp).

Inputs: the probe.py CSVs, as paths relative to <root_dir>/<benchmark>/ (see `args` in main()).
`all_plots_feature_type` picks the probe set used by every figure and table 1: a feature type
(temporal = spatial_mean pooling, collapsed = mean pooling) and, for the DiTs, a noising
(forward_noised / inverse_noised). `probe_aggregation` ('mean' or 'median', <agg> below) is how
probes are aggregated wherever they are summarized, with ±1 std (mean) or the interquartile range
(median) as the spread; the best probe (max) is always reported alongside.

Tables, each as .csv and as a captioned LaTeX table (.tex), in <root_dir>/<table_out_dir>/:
    T1_category_performance    <agg> and best probe per category, all four models, both benchmarks,
                               with an average row per benchmark
    T2_forward_vs_inverse      best probe of the DiTs, forward vs inverse noising
    T3_temporal_vs_collapsed   best probe of all four models, temporal vs collapsed features

Figures, in <root_dir>/<plot_out_dir>/ (no titles on the images; each file's caption is written
to <plot_out_dir>/captions.txt as "<file name>: <caption>"):
    heatmap_<metric>_<benchmark>.png            both DiTs side by side: layer x noise level
    <agg>_bars_<metric>.png                     <agg> probe of every model on both benchmarks (spread bars)
    matched_probes_<metric>.png                 CogVideoX vs VideoREPA, matched probes, a panel per benchmark
    noise_layer_profile_<metric>_<benchmark>.png  DiTs: metric vs noise level and vs block (<agg>, spread)
    forward_vs_inverse_<metric>_<benchmark>.png   DiTs: forward vs inverse noising per noise level (<agg>, spread)
    layerwise_<agg>_<metric>.png                <agg> probe per layer vs relative depth, all models,
                                                one panel per benchmark
    layerwise_surprise_phys2.png                <agg> relative surprise per layer, all models

    python plots.py        # set the `args` dict in main() first
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BENCHMARKS = {"phys2": "IntPhys 2", "physion_pp": "Physion++"}
FEATURE_NAMES = {"mean": "collapsed", "spatial_mean": "temporal"}
FEATURES = ["temporal", "collapsed"]
NOISINGS = ["forward", "inverse"]

# key -> (model value in the CSVs, display name, short name, is a DiT)
MODELS = {
    "cogx": ("CogVideoX-2b", "CogVideoX-2B", "CogX", True),
    "repa": ("Video-repa-2b", "VideoREPA-2B", "REPA", True),
    "mae2": ("VideoMAEv2", "VideoMAEv2", "MAE2", False),
    "vjepa": ("VJEPA1", "V-JEPA", "VJEPA", False),
}
DITS = [k for k, m in MODELS.items() if m[3]]
MODEL_COLORS = {"cogx": "C0", "repa": "C3", "mae2": "C2", "vjepa": "C4"}
MODEL_MARKERS = {"cogx": "o", "repa": "s", "mae2": "^", "vjepa": "D"}
NOISING_COLORS = {"forward": "C3", "inverse": "C0"}

# args key of each probe-metrics file -> model key (and noising for the DiTs)
METRIC_FILES = {"cog_fw": ("cogx", "forward"), "cog_inv": ("cogx", "inverse"),
                "repa_fw": ("repa", "forward"), "repa_inv": ("repa", "inverse"),
                "videomae": ("mae2", None), "vjepa": ("vjepa", None)}
SURPRISE_FILES = {"surprise_cog_inv": ("cogx", "inverse"), "surprise_repa_inv": ("repa", "inverse"),
                  "surprise_videomae": ("mae2", None), "surprise_vjepa": ("vjepa", None)}

CATEGORY_NAMES = {
    "continuity": "Continuity", "immutability": "Immutability", "permanence": "Permanence",
    "solidity": "Solidity",
    "bouncy_platform_pp": "Bouncy platform", "bouncy_wall_pp": "Bouncy wall",
    "deform_clothhang_pp": "Cloth-hang", "deform_clothhit_pp": "Cloth-hit",
    "friction_cloth_pp": "Friction cloth", "friction_collision_pp": "Friction collision",
    "friction_platform_pp": "Friction platform", "mass_collision_pp": "Mass collision",
    "mass_dominoes_pp": "Dominoes", "mass_waterpush_pp": "Water-push",
}
AGG_LABELS = {"median": "Median probes", "max": "Best probes", "mean": "Mean probes"}
# probe_aggregation: how probes are summarized wherever a figure or table aggregates them; the best
# probe (max) is reported separately and always.
CENTRAL_AGGREGATIONS = ("mean", "median")
# The spread shown around each: ±1 std around the mean, the interquartile range around the median.
SPREAD_TEXT = {"mean": "±1 std", "median": "the interquartile range (25th-75th percentile)"}


# ---------------------------------------------------------------------------- helpers

def _metric_label(metric):
    return {"test_auroc": "AUROC", "test_accuracy": "accuracy", "test_f1": "F1"}.get(
        metric, metric.replace("test_", ""))


def _metric_short(metric):
    return metric.replace("test_", "")


def _category_name(cat):
    return CATEGORY_NAMES.get(cat, (cat[:-3] if cat.endswith("_pp") else cat).replace("_", " ").capitalize())


def _parse_selection(values):
    """(feature, noising) from all_plots_feature_type, e.g. ['temporal', 'inverse_noised']."""
    feature, noising = "temporal", "inverse"
    for v in values or []:
        v = str(v).strip().lower()
        if v in FEATURES:
            feature = v
        elif v in ("forward", "forward_noised", "fw_noised", "fw"):
            noising = "forward"
        elif v in ("inverse", "inverse_noised", "inv_noised", "inv"):
            noising = "inverse"
        else:
            raise ValueError(f"Unknown all_plots_feature_type entry {v!r}; use temporal/collapsed and "
                             f"forward_noised/inverse_noised.")
    return feature, noising


def _load_files(root_dir, datasets, files, file_keys):
    """One frame of every given CSV over the benchmarks, with benchmark, model_key and noising."""
    frames = []
    for bench in datasets:
        for arg, (key, noising) in file_keys.items():
            name = files.get(arg)
            if not name:
                continue
            path = os.path.join(root_dir, bench, name)
            if not os.path.exists(path):
                print(f"Missing {path}; skipping it.")
                continue
            d = pd.read_csv(path)
            d = d[d["model"] == MODELS[key][0]].copy()
            d["benchmark"], d["model_key"], d["noising"] = bench, key, noising
            if noising is not None and "noise_level" in d:
                # forward files store the timestep (0..900), inverse files the step (0..90): both -> %
                scale = 10.0 if d["noise_level"].max() > 100 else 1.0
                d["noise_pct"] = (d["noise_level"] / scale).round().astype(int)
            else:
                d["noise_pct"] = np.nan
            frames.append(d)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["feature"] = df["pooling"].map(FEATURE_NAMES)
    return df


def _add_depth(df, blocks):
    df["blocks"] = df["model_key"].map(blocks)
    df["depth"] = df["layer"] / (df["blocks"] - 1)
    return df


def _select(df, feature, noising):
    """The DiT rows of one noising plus every encoder row, for one feature type."""
    keep = (df["feature"] == feature) & (df["noising"].isna() | (df["noising"] == noising))
    return df[keep]


def _categories(df, metric, bench):
    """Per-category column suffixes of one benchmark, in CATEGORY_NAMES order where known."""
    prefix = f"{metric}_"
    d = df[df.benchmark == bench].dropna(axis=1, how="all")
    cats = [c[len(prefix):] for c in d.columns
            if c.startswith(prefix) and not c.endswith("_std") and c != f"{prefix}std"]
    order = list(CATEGORY_NAMES)
    return sorted(cats, key=lambda c: (order.index(c) if c in order else len(order), c))


def _parse_aggregation(value):
    """
    The central aggregation of probe_aggregation: 'mean' or 'median' (a string, or a list holding one
    of them; 'max' may be listed too and is ignored, since the best probe is always reported).
    """
    values = [value] if isinstance(value, str) else list(value or [])
    values = [str(v).strip().lower() for v in values]
    unknown = [v for v in values if v not in (*CENTRAL_AGGREGATIONS, "max")]
    central = [v for v in values if v in CENTRAL_AGGREGATIONS]
    if unknown or len(set(central)) > 1:
        raise ValueError(f"probe_aggregation must be 'mean' or 'median', got {value!r}.")
    return central[0] if central else "median"


def _agg(values, how):
    """values (a Series or a GroupBy) aggregated by how: mean, median or max."""
    return {"median": values.median, "max": values.max, "mean": values.mean}[how]()


def _band(values, agg):
    """(lo, hi) spread around _agg(values, agg): ±1 std for the mean, the IQR for the median."""
    if agg == "median":
        return values.quantile(0.25), values.quantile(0.75)
    center, std = values.mean(), values.std()
    return center - std, center + std


def _fmt(v, std=None, bold=False):
    if pd.isna(v):
        return "--"
    t = f"{v:.3f}" + (f" $\\pm$ {std:.3f}" if std is not None and not pd.isna(std) else "")
    return f"\\textbf{{{t}}}" if bold else t


def _write_table(table_dir, name, frame, tabular, caption, label, resize=True):
    frame.to_csv(os.path.join(table_dir, f"{name}.csv"), index=False)
    body = "\n".join(tabular)
    if resize:
        body = "\\resizebox{\\linewidth}{!}{%\n" + body + "\n}"
    tex = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", body,
           "\\end{table}"]
    with open(os.path.join(table_dir, f"{name}.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")


class _Figures:
    """Saves figures and collects their captions for captions.txt."""

    def __init__(self, plot_dir, captions_file):
        self.plot_dir, self.captions_file, self.captions = plot_dir, captions_file, []

    def save(self, fig, name, caption):
        fig.savefig(os.path.join(self.plot_dir, f"{name}.png"), dpi=200)
        plt.close(fig)
        self.captions.append((f"{name}.png", caption))

    def write_captions(self):
        with open(os.path.join(self.plot_dir, self.captions_file), "w", encoding="utf-8") as f:
            for name, caption in self.captions:
                f.write(f"{name}: {caption}\n")


def _best(d, metric):
    return d.loc[d[metric].idxmax()]


def _probe_location(r):
    if MODELS[r.model_key][3]:
        return f"L{int(r.layer)}, {int(r.noise_pct)}\\%"
    return f"L{int(r.layer)}/{int(r.blocks)}"


def _std(r, metric):
    return r.get(f"{metric}_std", np.nan)


# ---------------------------------------------------------------------------- tables

def table_categories(df, datasets, feature, noising, metric, aggregations, table_dir):
    """
    T1: every model per category, aggregated over its probes by each of aggregations (the mean or
    median probe, and the best probe), with an average row per benchmark.
    """
    sel = _select(df, feature, noising)
    rows = []
    for bench in datasets:
        cats = _categories(sel, metric, bench)
        block = []
        for cat in cats:
            row = {"benchmark": BENCHMARKS[bench], "category": _category_name(cat)}
            for how in aggregations:
                for key in MODELS:
                    v = sel[(sel.benchmark == bench) & (sel.model_key == key)][f"{metric}_{cat}"].dropna()
                    row[f"{how}_{key}"] = _agg(v, how) if len(v) else np.nan
            block.append(row)
        if block:
            avg = {"benchmark": BENCHMARKS[bench], "category": "Average"}
            avg.update(pd.DataFrame(block).drop(columns=["benchmark", "category"]).mean().to_dict())
            rows.extend(block + [avg])
    frame = pd.DataFrame(rows)

    n = len(MODELS)
    lines = ["\\begin{tabular}{ll" + ("c" * n) * len(aggregations) + "}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{{n}}}{{c}}{{{AGG_LABELS.get(h, h)}}}" for h in aggregations)
             + "\\\\",
             " ".join(f"\\cmidrule(lr){{{3 + i * n}-{2 + (i + 1) * n}}}" for i in range(len(aggregations))),
             "Dataset & Condition & " + " & ".join(m[2] for _ in aggregations for m in MODELS.values()) + "\\\\",
             "\\midrule"]
    for bi, bench in enumerate([b for b in datasets if BENCHMARKS[b] in set(frame.get("benchmark", []))]):
        block = frame[frame.benchmark == BENCHMARKS[bench]]
        for i, r in enumerate(block.itertuples(index=False)):
            r = r._asdict()
            if r["category"] == "Average":
                lines.append("\\cmidrule(l){2-" + str(2 + n * len(aggregations)) + "}")
            first = BENCHMARKS[bench] if i == 0 else ""
            cells = []
            for how in aggregations:
                vals = [r[f"{how}_{k}"] for k in MODELS]
                top = np.nanmax(vals) if not all(pd.isna(vals)) else np.nan
                cells += [_fmt(v, bold=(v == top)) for v in vals]
            lines.append(f"{first} & {r['category']} & " + " & ".join(cells) + "\\\\")
        if bi < len(datasets) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]

    label = _metric_label(metric)
    noising_txt = f"{noising}-noised DiT activations" if noising else "DiT activations"
    caption = (f"Linear-probe test {label} per physics condition for every model ({feature} features; "
               f"{noising_txt}). " + "; ".join(
                   f"{AGG_LABELS.get(h, h)}: the {'best probe' if h == 'max' else h} over all probes "
                   f"(all layers, and all noise levels for the DiTs)" for h in aggregations)
               + ". Average rows give the mean over the benchmark's conditions; the best model per row "
                 "and group is in bold.")
    _write_table(table_dir, "T1_category_performance", frame, lines, caption, "tab:category_performance")
    return frame


def _best_probe_table(rows_spec, sel_of, datasets, select_metric):
    """Rows of best-probe results: rows_spec = [(label columns dict, model_key, selection)]."""
    out = []
    for labels, key, selection in rows_spec:
        row, best = dict(labels), {}
        for bench in datasets:
            d = sel_of(selection)
            d = d[(d.benchmark == bench) & (d.model_key == key)].dropna(subset=[select_metric])
            if d.empty:
                continue
            b = _best(d, select_metric)
            best[bench] = b
            row.update({f"{bench}_accuracy": b.test_accuracy, f"{bench}_accuracy_std": _std(b, "test_accuracy"),
                        f"{bench}_auroc": b.test_auroc, f"{bench}_auroc_std": _std(b, "test_auroc"),
                        f"{bench}_layer": int(b.layer), f"{bench}_blocks": int(b.blocks),
                        f"{bench}_noise_pct": b.noise_pct})
        out.append((row, best))
    return out


def _best_probe_tabular(results, datasets, label_headers):
    nl = len(label_headers)
    lines = ["\\begin{tabular}{" + "l" * nl + "ccc" * len(datasets) + "}", "\\toprule",
             " & " * (nl - 1) + " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{BENCHMARKS[b]}}}" for b in datasets)
             + "\\\\",
             " ".join(f"\\cmidrule(lr){{{nl + 1 + 3 * i}-{nl + 3 + 3 * i}}}" for i in range(len(datasets))),
             " & ".join(label_headers) + " & " + " & ".join("Accuracy & AUROC & Probe" for _ in datasets) + "\\\\",
             "\\midrule"]
    tops = {}
    for bench in datasets:
        for m in ("accuracy", "auroc"):
            vals = [row.get(f"{bench}_{m}", np.nan) for row, _ in results]
            tops[(bench, m)] = np.nanmax(vals) if not all(pd.isna(vals)) else np.nan
    prev = None
    for row, best in results:
        labels = [row[h] for h in label_headers]
        shown = [("" if prev is not None and labels[0] == prev else labels[0])] + labels[1:]
        prev = labels[0]
        cells = []
        for bench in datasets:
            if bench not in best:
                cells += ["--"] * 3
                continue
            b = best[bench]
            cells += [_fmt(row[f"{bench}_accuracy"], row[f"{bench}_accuracy_std"],
                           row[f"{bench}_accuracy"] == tops[(bench, "accuracy")]),
                      _fmt(row[f"{bench}_auroc"], row[f"{bench}_auroc_std"],
                           row[f"{bench}_auroc"] == tops[(bench, "auroc")]),
                      _probe_location(b)]
        lines.append(" & ".join(shown) + " & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return lines


def table_forward_inverse(df, datasets, feature, select_metric, table_dir):
    """T2: best probe of the DiTs under forward vs inverse noising."""
    spec = [({"Model": MODELS[k][1], "Mode": n.capitalize()}, k, n) for k in DITS for n in NOISINGS]
    results = _best_probe_table(spec, lambda n: _select(df, feature, n), datasets, select_metric)
    lines = _best_probe_tabular(results, datasets, ["Model", "Mode"])
    caption = (f"Best linear probe of the video DiTs with forward (Gaussian) vs inverse (DDIM) noising "
               f"({feature} features), selected by test {_metric_label(select_metric)}. Probe = DiT block "
               f"and noise level of the best probe; IntPhys 2 values are mean $\\pm$ std over the "
               f"cross-validation folds. The best value per column is in bold.")
    _write_table(table_dir, "T2_forward_vs_inverse", pd.DataFrame([r for r, _ in results]), lines,
                 caption, "tab:forward_vs_inverse")


def table_temporal_collapsed(df, datasets, noising, select_metric, table_dir):
    """T3: best probe of every model with temporal vs collapsed features."""
    spec = [({"Model": MODELS[k][1], "Feature": f.capitalize()}, k, f) for k in MODELS for f in FEATURES]
    results = _best_probe_table(spec, lambda f: _select(df, f, noising), datasets, select_metric)
    lines = _best_probe_tabular(results, datasets, ["Model", "Feature"])
    caption = (f"Best linear probe of every model with temporal (spatial mean per temporal chunk) vs "
               f"collapsed (mean over all tokens) features, selected by test {_metric_label(select_metric)}; "
               f"the DiTs use {noising}-noised activations. Probe = block and noise level (DiTs) or "
               f"block/number of blocks (encoders); IntPhys 2 values are mean $\\pm$ std over the "
               f"cross-validation folds. The best value per column is in bold.")
    _write_table(table_dir, "T3_temporal_vs_collapsed", pd.DataFrame([r for r, _ in results]), lines,
                 caption, "tab:temporal_vs_collapsed")


# ---------------------------------------------------------------------------- figures

def fig_heatmaps(df, datasets, feature, noising, metric, select_metric, figs):
    """Layer x noise-level heatmaps of both DiTs, one image per benchmark (one panel per DiT)."""
    sel = _select(df, feature, noising)
    label = _metric_label(metric)
    for bench in datasets:
        db = sel[(sel.benchmark == bench) & sel.model_key.isin(DITS)]
        keys = [k for k in DITS if (db.model_key == k).any()]
        if not keys:
            continue
        vmax = max(abs(db[metric] - 0.5).max(), 0.05)          # one color scale for both DiTs
        fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 3.8), sharey=True,
                                 constrained_layout=True, squeeze=False)
        bests = []
        for j, (ax, key) in enumerate(zip(axes[0], keys)):
            d = db[db.model_key == key]
            g = d.pivot_table(index="noise_pct", columns="layer", values=metric)
            im = ax.imshow(g.values, cmap="RdBu_r", vmin=0.5 - vmax, vmax=0.5 + vmax, aspect="auto",
                           origin="lower")
            ax.set_xticks(range(0, g.shape[1], 2)); ax.set_xticklabels(g.columns[::2])
            ax.set_yticks(range(g.shape[0])); ax.set_yticklabels([f"{int(n)}%" for n in g.index])
            ax.set_xlabel("DiT block")
            if j == 0:
                ax.set_ylabel("noise level")
            ax.set_title(MODELS[key][1], fontsize=10)
            b = _best(d, select_metric)
            r, c = list(g.index).index(b.noise_pct), list(g.columns).index(b.layer)
            ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fill=False, ec="k", lw=2.5))
            bests.append(f"{MODELS[key][1]} block {int(b.layer)}, {int(b.noise_pct)}% noise "
                         f"({label} {b[metric]:.3f})")
        fig.colorbar(im, ax=axes[0].tolist(), label=f"test {label}")
        figs.save(fig, f"heatmap_{_metric_short(metric)}_{bench}",
                  f"{BENCHMARKS[bench]}: test {label} of linear probes on "
                  f"{' (left) and '.join(MODELS[k][1] for k in keys)} (right) by DiT block (x) and noise "
                  f"level (y), {noising} noising, {feature} features, on a shared color scale. Red is above "
                  f"chance (0.5), blue below. Boxes mark each model's best probe by test "
                  f"{_metric_label(select_metric)}: " + "; ".join(bests) + ".")


def fig_aggregate_bars(df, datasets, feature, noising, metric, agg, figs):
    """Mean or median probe (agg) of every model on both benchmarks."""
    sel = _select(df, feature, noising)
    label = _metric_label(metric)
    keys = list(MODELS)
    x, w = np.arange(len(datasets)), 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(3 + 2.2 * len(datasets), 4.2), constrained_layout=True)
    summary, top = [], 0.5
    for k, key in enumerate(keys):
        groups = [sel[(sel.benchmark == b) & (sel.model_key == key)][metric].dropna() for b in datasets]
        vals = [_agg(g, agg) for g in groups]
        bands = [_band(g, agg) for g in groups]
        q1 = [lo for lo, _ in bands]
        q3 = [hi for _, hi in bands]
        # whiskers: ±1 std around the mean, or the interquartile range around the median
        err = np.array([[v - lo for v, lo in zip(vals, q1)], [hi - v for v, hi in zip(vals, q3)]])
        pos = x + (k - (len(keys) - 1) / 2) * w
        bars = ax.bar(pos, vals, w, yerr=err, capsize=3, error_kw=dict(lw=0.8), color=MODEL_COLORS[key],
                      edgecolor="k", lw=0.5, label=MODELS[key][1])
        for bb, v, hi in zip(bars, vals, q3):
            if not pd.isna(v):
                ax.text(bb.get_x() + bb.get_width() / 2, hi + 0.003, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=7.5)
        top = np.nanmax([top] + q3)
        summary.append(f"{MODELS[key][1]} " + "/".join(
            "--" if pd.isna(v) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(vals, q1, q3)))
    ax.axhline(0.5, c="k", lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([BENCHMARKS[b] for b in datasets])
    all_vals = sel[metric].dropna()
    ax.set_ylim(min(0.45, all_vals.min() if len(all_vals) else 0.45), top + 0.045)
    ax.set_ylabel(f"{agg} test {label}")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    spread = "IQR" if agg == "median" else "±1 std"
    figs.save(fig, f"{agg}_bars_{_metric_short(metric)}",
              f"{agg.capitalize()} test {label} over all linear probes of each model on "
              f"{' and '.join(BENCHMARKS[b] for b in datasets)} ({feature} features; DiTs: all blocks and "
              f"noise levels, {noising} noising; encoders: all blocks). Error bars span {SPREAD_TEXT[agg]} "
              f"of the probes. Dotted line: chance (0.5). {agg.capitalize()} [{spread}] "
              f"({' / '.join(BENCHMARKS[b] for b in datasets)}): " + "; ".join(summary) + ".")


def fig_matched_probes(df, datasets, feature, noising, metric, agg, figs):
    """CogVideoX vs VideoREPA over matched probes (same noise level and layer), one panel per benchmark."""
    base, other = DITS[0], DITS[-1]
    label = _metric_label(metric)
    keys = ["noise_pct", "layer"]
    pairs = {}
    for bench in datasets:
        d = df[(df.benchmark == bench) & (df.feature == feature) & (df.noising == noising)]
        p = d[d.model_key == base][keys + [metric]].merge(
            d[d.model_key == other][keys + [metric]], on=keys, suffixes=("_base", "_other"))
        if not p.empty:
            p["diff"] = p[f"{metric}_other"] - p[f"{metric}_base"]
            pairs[bench] = p
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.8 * len(pairs), 4.9), constrained_layout=True,
                             squeeze=False)
    stats_txt = []
    for j, (bench, p) in enumerate(pairs.items()):
        ax = axes[0, j]
        vals = p[[f"{metric}_base", f"{metric}_other"]]
        lo, hi = vals.min().min(), vals.max().max()
        pad = 0.03 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        ax.scatter(p[f"{metric}_base"], p[f"{metric}_other"], s=9, alpha=0.45, edgecolors="none",
                   color=NOISING_COLORS[noising])
        ax.plot([lo, hi], [lo, hi], c="k", lw=0.8)
        ax.axhline(0.5, c="k", lw=0.6, ls=":"); ax.axvline(0.5, c="k", lw=0.6, ls=":")
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel=f"{MODELS[base][1]} test {label}")
        ax.set_title(BENCHMARKS[bench], fontsize=10)
        if j == 0:
            ax.set_ylabel(f"{MODELS[other][1]} test {label}")
        rr = np.corrcoef(p[f"{metric}_base"], p[f"{metric}_other"])[0, 1]
        wins, losses, n = int((p["diff"] > 0).sum()), int((p["diff"] < 0).sum()), len(p)
        ties = n - wins - losses
        stats_txt.append(f"{BENCHMARKS[bench]}: {MODELS[other][1]} win rate {wins / n:.1%} ({wins}/{n} "
                         f"matched probes), {MODELS[base][1]} {losses / n:.1%} ({losses}/{n})"
                         + (f", ties {ties}" if ties else "")
                         + f"; r = {rr:.2f}, {agg} difference {_agg(p['diff'], agg):+.3f}")
    figs.save(fig, f"matched_probes_{_metric_short(metric)}",
              f"Test {label} of {MODELS[other][1]} vs {MODELS[base][1]} over matched probes (same noise "
              f"level and DiT block), {noising} noising, {feature} features; one panel per benchmark. Points "
              f"above the diagonal favour {MODELS[other][1]}; dotted lines: chance (0.5). "
              + "; ".join(stats_txt) + ".")


def _aggregate_line(ax, d, xcol, metric, agg, color, marker, label, ls="--"):
    """
    metric per xcol value aggregated by agg (mean or median) over the other axis, with its band
    (±1 std, or the interquartile range).
    """
    g = d.groupby(xcol)[metric]
    m = _agg(g, agg)
    lo, hi = _band(g, agg)
    ax.plot(m.index, m.values, ls, marker=marker, ms=3.5, color=color, label=label)
    ax.fill_between(m.index, lo, hi, color=color, alpha=0.12, lw=0)
    return m


def fig_noise_layer_profiles(df, datasets, feature, noising, metric, agg, figs):
    """
    DiTs: metric vs noise level (aggregated over blocks) and vs DiT block (aggregated over noise
    levels) by agg (mean or median), per benchmark.
    """
    sel = _select(df, feature, noising)
    label = _metric_label(metric)
    for bench in datasets:
        db = sel[(sel.benchmark == bench) & sel.model_key.isin(DITS)]
        if db.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
        peaks = {}
        for ax, (xcol, xlabel, axis_name) in zip(
                axes, [("noise_pct", "noise level (%)", "noise level"), ("layer", "DiT block", "block")]):
            for key in DITS:
                d = db[db.model_key == key]
                if d.empty:
                    continue
                m = _aggregate_line(ax, d, xcol, metric, agg, MODEL_COLORS[key], MODEL_MARKERS[key],
                                    MODELS[key][1])
                unit = "%" if xcol == "noise_pct" else ""
                peaks.setdefault(key, []).append(f"{m.max():.3f} at {axis_name} {int(m.idxmax())}{unit}")
            ax.axhline(0.5, c="k", lw=0.8, ls=":")
            ax.set(xlabel=xlabel, ylabel=f"test {label}")
        axes[0].legend(fontsize=8)
        figs.save(fig, f"noise_layer_profile_{_metric_short(metric)}_{bench}",
                  f"{BENCHMARKS[bench]}, {noising} noising, {feature} features: test {label} of "
                  f"{' and '.join(MODELS[k][1] for k in DITS)}, {agg} over DiT blocks per noise level "
                  f"(left) and over noise levels per DiT block (right). Shading is {SPREAD_TEXT[agg]} over "
                  f"the aggregated axis; dotted line: chance (0.5). Peaks: "
                  + "; ".join(f"{MODELS[k][1]} {', '.join(v)}" for k, v in peaks.items()) + ".")


def fig_forward_vs_inverse(df, datasets, feature, metric, agg, figs):
    """DiTs: forward vs inverse noising, metric per noise level (agg over blocks), one panel per DiT."""
    label = _metric_label(metric)
    for bench in datasets:
        db = df[(df.benchmark == bench) & (df.feature == feature) & df.model_key.isin(DITS)]
        keys = [k for k in DITS if (db.model_key == k).any()]
        if not keys:
            continue
        fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4.2), sharey=True,
                                 constrained_layout=True, squeeze=False)
        notes = []
        for j, (ax, key) in enumerate(zip(axes[0], keys)):
            for noising in NOISINGS:
                d = db[(db.model_key == key) & (db.noising == noising)]
                if d.empty:
                    continue
                m = _aggregate_line(ax, d, "noise_pct", metric, agg, NOISING_COLORS[noising], "o", noising)
                notes.append(f"{MODELS[key][1]} {noising}: peak {m.max():.3f} at {int(m.idxmax())}%")
            ax.axhline(0.5, c="k", lw=0.8, ls=":")
            ax.set(xlabel="noise level (%)", title=MODELS[key][1])
            if j == 0:
                ax.set_ylabel(f"test {label} ({agg} over blocks)")
            ax.legend(fontsize=8)
        figs.save(fig, f"forward_vs_inverse_{_metric_short(metric)}_{bench}",
                  f"{BENCHMARKS[bench]}, {feature} features: forward (Gaussian) vs inverse (DDIM) noising, test "
                  f"{label}, {agg} over DiT blocks per noise level, one panel per model. Shading is "
                  f"{SPREAD_TEXT[agg]} over blocks; dotted line: chance (0.5). " + "; ".join(notes) + ".")


def _layer_aggregates(sel, value, agg):
    """
    {model key: per-layer frame with depth, v (value aggregated by agg, mean or median; over noise
    levels for the DiTs), and the band lo / hi}. DiTs: ±1 std (mean) or the interquartile range
    (median) over noise levels. Encoders (one probe per layer): v +- the std over cross-validation
    folds (<value>_std), or no band without folds (NaN).
    """
    out = {}
    for key in MODELS:
        d = sel[sel.model_key == key].dropna(subset=[value])
        if d.empty:
            continue
        g = d.groupby("layer").agg(depth=("depth", "first"), v=(value, agg))
        if MODELS[key][3]:
            g["lo"], g["hi"] = _band(d.groupby("layer")[value], agg)
        else:
            sd = d.groupby("layer")[f"{value}_std"].median() if f"{value}_std" in d else np.nan
            g["lo"], g["hi"] = g.v - sd, g.v + sd
        out[key] = g
    return out


def _plot_layer_lines(ax, meds, agg):
    """Aggregate (mean or median) line, deviation band and best-block star of every model; returns the
    peak notes and the caption text describing the bands."""
    peaks, std_models = [], []
    for key, g in meds.items():
        color = MODEL_COLORS[key]
        ax.plot(g.depth, g.v, "-", marker=MODEL_MARKERS[key], ms=3.5, color=color, label=MODELS[key][1])
        if g[["lo", "hi"]].notna().all().all():
            ax.fill_between(g.depth, g.lo, g.hi, color=color, alpha=0.12, lw=0)
            if not MODELS[key][3]:
                std_models.append(MODELS[key][1])
        p = g.v.idxmax()
        ax.plot(g.depth[p], g.v[p], "*", ms=13, color=color, mec="k", mew=0.6)
        peaks.append(f"{MODELS[key][1]} block {p} ({g.v[p]:.3f})")
    dits = [MODELS[k][1] for k in meds if MODELS[k][3]]
    enc = [MODELS[k][1] for k in meds if not MODELS[k][3]]
    bands = []
    if dits:
        bands.append(f"for {' and '.join(dits)} {SPREAD_TEXT[agg]} over noise levels")
    if std_models:
        bands.append(f"for {' and '.join(std_models)} (one probe per block) ±1 std over the "
                     f"cross-validation folds")
    no_band = [m for m in enc if m not in std_models]
    text = "Shading: " + "; ".join(bands) + "." if bands else ""
    if no_band:
        text += (f" {' and '.join(no_band)} have one probe per block and a single train/test split, so "
                 f"no band is drawn for them.")
    return peaks, text


def fig_layerwise(df, datasets, feature, noising, metric, agg, figs):
    """Mean or median (agg) probe per layer vs relative depth, all four models; one panel per benchmark."""
    sel = _select(df, feature, noising)
    label = _metric_label(metric)
    panels = {b: m for b in datasets if (m := _layer_aggregates(sel[sel.benchmark == b], metric, agg))}
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.3), sharey=True,
                             constrained_layout=True, squeeze=False)
    notes = []
    for j, (bench, meds) in enumerate(panels.items()):
        ax = axes[0, j]
        peaks, band_text = _plot_layer_lines(ax, meds, agg)
        ax.axhline(0.5, c="k", lw=0.8, ls=":")
        ax.set(xlabel="relative depth (block / (blocks − 1))", xlim=(-0.02, 1.02))
        ax.set_title(BENCHMARKS[bench], fontsize=10)
        if j == 0:
            ax.set_ylabel(f"{agg} test {label}")
            ax.legend(fontsize=8)
        notes.append(f"{BENCHMARKS[bench]} (" + ("left" if j == 0 else "right") + "): best blocks "
                     + "; ".join(peaks) + f". {band_text}")
    figs.save(fig, f"layerwise_{agg}_{_metric_short(metric)}",
              f"{agg.capitalize()} test {label} of the linear probes per block, against relative depth so that "
              f"models with different numbers of blocks align ({feature} features; DiTs: {agg} over noise "
              f"levels, {noising} noising; encoders: one probe per block), one panel per benchmark on a shared "
              f"y axis. Stars mark each model's best block. Dotted line: chance (0.5). " + " ".join(notes))


def fig_layerwise_surprise(sur, feature, noising, agg, figs):
    """Mean or median (agg) relative surprise per layer vs relative depth, all four models (IntPhys 2)."""
    sel = _select(sur[sur.benchmark == "phys2"], feature, noising)
    meds = _layer_aggregates(sel, "rel_surprise_logit", agg)
    if not meds:
        print("No relative-surprise rows for the selected feature / noising; skipping the surprise figure.")
        return
    fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    peaks, band_text = _plot_layer_lines(ax, meds, agg)
    ax.axhline(0, c="k", lw=0.8, ls=":")
    ax.set(xlabel="relative depth (block / (blocks − 1))",
           ylabel=f"{agg} relative surprise (logit)\nimpossible − possible", xlim=(-0.02, 1.02))
    ax.legend(fontsize=8)
    missing = [MODELS[k][1] for k in MODELS if k not in meds]
    figs.save(fig, "layerwise_surprise_phys2",
              f"IntPhys 2: {agg} relative surprise per block, against relative depth ({feature} features; "
              f"DiTs: {agg} over noise levels, {noising} noising). Relative surprise of a scene = "
              f"z(impossible) − z(possible), with z the probe's log-odds that a video is impossible, averaged "
              f"over the scene's held-out pairs; > 0 means the impossible video is more surprising. Stars "
              f"mark each model's peak: " + "; ".join(peaks) + f". {band_text}"
              + (f" Not available: {', '.join(missing)}." if missing else ""))


# ---------------------------------------------------------------------------- driver

def make_probe_report(root_dir, datasets=("phys2", "physion_pp"), plot_out_dir="plots", table_out_dir="tables",
                      captions_file="captions.txt", heatmap_metric="test_auroc", select_metric="test_auroc",
                      line_plot_metrics=None, all_plots_feature_type=("temporal", "inverse_noised"),
                      probe_aggregation="median", **files):
    """Create the three tables and the figures (see the module docstring).

    root_dir          : holds one folder of probe CSVs per benchmark (<root_dir>/<benchmark>/); the tables
                        and figures go to <root_dir>/<table_out_dir> and <root_dir>/<plot_out_dir>.
    probe_aggregation : 'mean' or 'median': how probes are aggregated in table 1 (next to the best probe)
                        and in every figure that aggregates probes; its spread is ±1 std or the IQR.
    files             : CSV paths relative to <root_dir>/<benchmark>/, keyed as in METRIC_FILES and
                        SURPRISE_FILES (cog_fw, cog_inv, repa_fw, repa_inv, videomae, vjepa, surprise_*).
    """
    datasets = [d for d in datasets if d in BENCHMARKS]
    feature, noising = _parse_selection(all_plots_feature_type)
    agg = _parse_aggregation(probe_aggregation)
    aggregations = [agg, "max"]
    line_plot_metrics = list(line_plot_metrics or [heatmap_metric])
    plot_dir = os.path.join(root_dir, plot_out_dir)
    table_dir = os.path.join(root_dir, table_out_dir)
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(table_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    df = _load_files(root_dir, datasets, files, METRIC_FILES)
    if df.empty:
        raise FileNotFoundError(f"No probe CSVs found under {root_dir} for {datasets}.")
    blocks = (df.groupby("model_key")["layer"].max() + 1).to_dict()
    df = _add_depth(df, blocks)
    sur = _load_files(root_dir, ["phys2"] if "phys2" in datasets else [], files, SURPRISE_FILES)
    if not sur.empty:
        sur = _add_depth(sur, blocks)

    # tables
    t1 = table_categories(df, datasets, feature, noising, select_metric, aggregations, table_dir)
    table_forward_inverse(df, datasets, feature, select_metric, table_dir)
    table_temporal_collapsed(df, datasets, noising, select_metric, table_dir)

    # figures
    figs = _Figures(plot_dir, captions_file)
    fig_heatmaps(df, datasets, feature, noising, heatmap_metric, select_metric, figs)
    for lm in line_plot_metrics:
        fig_aggregate_bars(df, datasets, feature, noising, lm, agg, figs)
        fig_matched_probes(df, datasets, feature, noising, lm, agg, figs)
        fig_noise_layer_profiles(df, datasets, feature, noising, lm, agg, figs)
        fig_forward_vs_inverse(df, datasets, feature, lm, agg, figs)
        fig_layerwise(df, datasets, feature, noising, lm, agg, figs)
    if sur.empty:
        print("No relative-surprise files for IntPhys 2; skipping the surprise figure.")
    else:
        fig_layerwise_surprise(sur, feature, noising, agg, figs)
    figs.write_captions()

    # warn about mismatched splits, which make cross-file comparisons unfair
    sizes = df.groupby(["benchmark", "model_key", "noising"], dropna=False)[["num_train", "num_test"]].first()
    if sizes.groupby("benchmark").nunique().max().max() > 1:
        print("WARNING: train/test sizes differ across files:\n", sizes)
    print(f"Tables in {table_dir}; figures and {captions_file} in {plot_dir}.")
    return {"probes": df, "surprise": sur, "categories": t1}


def main():
    root_dir = r"D:\Studies\northeastern\Semester Materials\Fall 26\Multimodal Video\project\items\probe_results"

    args = {
        "root_dir": root_dir,
        "datasets": ["phys2", "physion_pp"],
        # probe-metrics CSVs, relative to <root_dir>/<benchmark>/
        "cog_fw": "DiTs/probe_metrics_CogVideoX-2b_fw_noised.csv",
        "cog_inv": "DiTs/probe_metrics_CogVideoX-2b_inv_noised.csv",
        "repa_fw": "DiTs/probe_metrics_Video-repa-2b_fw_noised.csv",
        "repa_inv": "DiTs/probe_metrics_Video-repa-2b_inv_noised.csv",
        "videomae": "probe_metrics_VideoMAEv2.csv",
        "vjepa": "probe_metrics_VJEPA1.csv",

        # relative surprise (IntPhys 2 only), relative to <root_dir>/phys2/; None to skip a model
        "surprise_cog_inv": "DiTs/relative_surprise_CogVideoX-2b_inv_noised.csv",
        "surprise_repa_inv": "DiTs/relative_surprise_Video-repa-2b_inv_noised.csv",
        "surprise_videomae": "relative_surprise_VideoMAEv2.csv",
        "surprise_vjepa": "relative_surprise_VJEPA1.csv",

        "plot_out_dir": "plots",                 # figures + captions.txt -> <root_dir>/plots
        "table_out_dir": "tables",               # tables (.csv, .tex) -> <root_dir>/tables
        "captions_file": "captions.txt",
        "heatmap_metric": "test_auroc",          # "test_auroc" or "test_accuracy"
        "select_metric": "test_auroc",           # picks the best probe; also the metric of table 1
        "line_plot_metrics": ["test_auroc"],     # bar, matched-probe and layer-wise figures
        # probe set of every figure and table 1: feature (temporal / collapsed) and DiT noising
        # (forward_noised / inverse_noised)
        "all_plots_feature_type": ["temporal", "inverse_noised"],
        # 'mean' (band: ±1 std) or 'median' (band: IQR) over probes, in table 1 and the figures; the best
        # probe (max) is always reported too (table 1, tables 2-3, heatmap boxes, peak stars)
        "probe_aggregation": 'median',
    }
    make_probe_report(**args)


if __name__ == "__main__":
    main()
