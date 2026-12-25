"""Probe-result figures and tables for CogVideoX-2b vs VideoREPA-2b, forward vs inverse noising.

Reads probe CSVs from <root_dir>/<dataset>/ (dataset = phys2 or physion_pp); for phys2 the
inverse-noising surprise_* files add figs 12-14 and table T6. Figures are written to
<out_dir>/figures/.

    python plots.py        # set the `args` dict in main() first
    # or: make_probe_report(root_dir, cog_fw, cog_inv, repa_fw, repa_inv, dataset="phys2", ...)
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats

# dataset name the user passes -> value in the CSV `dataset` column
SUPPORTED_DATASETS = {"intphys2": "phys2", "phys2": "phys2", "physionpp": "physion_pp"}
FEATURE_NAMES = {"mean": "collapsed", "spatial_mean": "temporal"}
FEATURES = ["collapsed", "temporal"]
NOISINGS = ["forward", "inverse"]
NOISING_COLORS = {"forward": "C3", "inverse": "C0"}
FEATURE_STYLES = {"collapsed": "-", "temporal": "--"}
FEATURE_MARKERS = {"collapsed": "o", "temporal": "s"}
FEATURE_COLORS = {"collapsed": "C2", "temporal": "C1"}
PAIR_KEYS = ["noising", "noise_pct", "layer", "feature"]      # one probe of a model
X_AXES = [("noise_pct", "noise level (%)", "layers"), ("layer", "DiT block", "noise levels")]
# per-category (scenario) column suffix in the CSVs -> display name, per dataset;
# None = every category found in the CSV columns (see _discover_categories)
DATASET_CATEGORIES = {
    "physion_pp": None,
    "phys2": {c: c for c in ["continuity", "immutability", "permanence", "solidity"]},
}


def _discover_categories(df):
    """{column suffix: display name} of every per-category column set in the probe CSVs.

    probe.py writes test_loss_<category> for every condition, so those columns list the categories
    (e.g. deform_clothhit_pp -> "deform clothhit").
    """
    prefix = "test_loss_"
    cats = sorted(c[len(prefix):] for c in df.columns
                  if c.startswith(prefix) and c != f"{prefix}std" and not c.endswith("_std"))
    return {c: (c[:-3] if c.endswith("_pp") else c).replace("_", " ") for c in cats}


def _load(paths, dataset_key):
    dfs = []
    for p in paths:
        d = pd.read_csv(p)
        d = d[d["dataset"] == dataset_key].copy()
        if d.empty:
            raise ValueError(f"{p} has no rows for dataset '{dataset_key}'")
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df["feature"] = df["pooling"].map(FEATURE_NAMES)
    # Put both noising types on one 0-90 % axis: inverse files store a percentage
    # (0..90), forward files store the timestep (0..900).
    df["noise_pct"] = df["noise_level"].astype(float)
    big = df.groupby("noising")["noise_level"].transform("max") > 100
    df.loc[big, "noise_pct"] = df.loc[big, "noise_level"] / 10.0
    df["noise_pct"] = df["noise_pct"].round().astype(int)
    return df


def _best(d, metric="test_auroc"):
    return d.loc[d[metric].idxmax()]


def _save(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, "figures", f"{name}.png"), dpi=200)
    plt.close(fig)


def _std_col(d, metric):
    c = f"{metric}_std"
    return d[c] if c in d else pd.Series(np.nan, index=d.index)


def _metric_label(metric):
    return metric.replace("test_", "test ").replace("auroc", "AUROC")


def _metric_short(metric):
    return metric.replace("test_", "")     # for file names, e.g. "accuracy"


def _chance_halfwidth(metric, n):
    """95 % half-width of a chance-level score on n balanced test videos (NaN if not known)."""
    if metric.endswith("accuracy"):
        return 1.96 * np.sqrt(0.25 / n)
    if metric.endswith("auroc"):                    # null std of AUROC (Mann-Whitney), n/2 per class
        n1 = n0 = n / 2
        return 1.96 * np.sqrt((n1 + n0 + 1) / (12 * n1 * n0))
    return np.nan


def _contrast_report(df, models, metric, dataset, out_dir):
    """Figs 5-8 and table T4 for one metric: model and noising contrasts.

    fig5  heatmap of (second model - first model) per layer x noise level
    fig6  scatter of the two models' scores over matched probes
    fig7  inverse - forward difference vs noise level and vs layer (one figure per feature type)
    fig8  layer profile, collapsed vs temporal features
    T4    distribution summary per model x noising x feature
    """
    label, short = _metric_label(metric), _metric_short(metric)
    base, other = models[0], models[-1]

    # matched probes: same noising, noise level, layer and feature type in both models
    paired = df[df.model == base][PAIR_KEYS + [metric]].merge(
        df[df.model == other][PAIR_KEYS + [metric]], on=PAIR_KEYS, suffixes=("_base", "_other"))
    paired["diff"] = paired[f"{metric}_other"] - paired[f"{metric}_base"]

    def panel_stats(d):
        return (f"mean Δ {d['diff'].mean():+.3f}, {other} wins {(d['diff'] > 0).mean():.0%}, "
                f"ties {(d['diff'] == 0).mean():.0%}")

    # ------------------------------------------------------------------ 5. model-difference heatmaps
    vmax = max(paired["diff"].abs().max(), 0.01)
    fig, axes = plt.subplots(len(NOISINGS), len(FEATURES), figsize=(14, 3.6 * len(NOISINGS)),
                             constrained_layout=True, squeeze=False)
    for i, noising in enumerate(NOISINGS):
        for j, feat in enumerate(FEATURES):
            ax = axes[i, j]
            d = paired[(paired.noising == noising) & (paired.feature == feat)]
            g = d.pivot_table(index="noise_pct", columns="layer", values="diff")
            im = ax.imshow(g.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", origin="lower")
            ax.set_xticks(range(0, g.shape[1], 2)); ax.set_xticklabels(g.columns[::2])
            ax.set_yticks(range(g.shape[0])); ax.set_yticklabels([f"{n}%" for n in g.index])
            ax.set_xlabel("DiT block"); ax.set_ylabel("noise level")
            ax.set_title(f"{noising} · {feat}  ({panel_stats(d)})", fontsize=9.5)
            fig.colorbar(im, ax=ax, label=f"Δ {label}")
    fig.suptitle(f"{dataset}: {label} difference {other} − {base} by layer × noise level "
                 f"(red = {other} better, blue = {base} better)")
    _save(fig, out_dir, f"fig5_model_diff_heatmap_{short}")

    # ------------------------------------------------------------------ 6. model-vs-model scatter
    # temporal features only, one panel per noising type
    feat = "temporal"
    tp = paired[paired.feature == feat]
    vals = tp[[f"{metric}_base", f"{metric}_other"]]
    lo, hi = vals.min().min(), vals.max().max()
    pad = 0.03 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    fig, axes = plt.subplots(1, len(NOISINGS), figsize=(5 * len(NOISINGS), 5.4), sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)
    for j, noising in enumerate(NOISINGS):
        ax = axes[0, j]
        d = tp[tp.noising == noising]
        ax.scatter(d[f"{metric}_base"], d[f"{metric}_other"], s=9, alpha=0.4, edgecolors="none",
                   color=NOISING_COLORS[noising], marker=FEATURE_MARKERS[feat])
        ax.plot([lo, hi], [lo, hi], c="k", lw=0.8)
        ax.axhline(0.5, c="k", lw=0.6, ls=":"); ax.axvline(0.5, c="k", lw=0.6, ls=":")
        r = np.corrcoef(d[f"{metric}_base"], d[f"{metric}_other"])[0, 1]
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel=f"{base} {label}")
        ax.set_title(f"{noising} noising  (r = {r:.2f})\n{panel_stats(d)}", fontsize=9)
        if j == 0:
            ax.set_ylabel(f"{other} {label}")
    fig.suptitle(f"{dataset} — temporal features: {label} of matched probes (same layer, noise level)\n"
                 f"above the diagonal = {other} better")
    _save(fig, out_dir, f"fig6_model_scatter_{short}")

    # ------------------------------------------------------------------ 7. inverse - forward difference
    cols = ["model", "noise_pct", "layer", "feature", metric]
    nd = df[df.noising == "inverse"][cols].merge(df[df.noising == "forward"][cols],
                                                 on=cols[:-1], suffixes=("_inv", "_fw"))
    nd["diff"] = nd[f"{metric}_inv"] - nd[f"{metric}_fw"]
    for feat in FEATURES:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True, constrained_layout=True)
        for ax, (xcol, xlabel, avg_over) in zip(
                axes, [("noise_pct", "noise level (%)", "layers"), ("layer", "DiT block", "noise levels")]):
            for mi, model in enumerate(models):
                g = nd[(nd.model == model) & (nd.feature == feat)].groupby(xcol)["diff"]
                m, s = g.mean(), g.std()
                ax.plot(m.index, m.values, FEATURE_STYLES[feat], marker=FEATURE_MARKERS[feat], ms=3.5,
                        color=f"C{mi}", label=model)
                ax.fill_between(m.index, m - s, m + s, color=f"C{mi}", alpha=0.08)
            ax.axhline(0, c="k", lw=0.8, ls=":")
            ax.set(xlabel=xlabel, title=f"vs {xlabel.split(' (')[0]} (averaged over {avg_over})")
        axes[0].set_ylabel(f"Δ {label} (inverse − forward)")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{dataset} — {feat} features: inverse − forward noising {label} "
                     f"(> 0 = inverse better; shading = ±1 std across the averaged axis)")
        _save(fig, out_dir, f"fig7_inverse_minus_forward_{short}_{feat}")

    # ------------------------------------------------------------------ 8. layer profile, collapsed vs temporal
    fig, axes = plt.subplots(len(NOISINGS), len(models), figsize=(6.5 * len(models), 3.8 * len(NOISINGS)),
                             sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for i, noising in enumerate(NOISINGS):
        for j, model in enumerate(models):
            ax = axes[i, j]
            for feat in FEATURES:
                g = df[(df.model == model) & (df.noising == noising) & (df.feature == feat)] \
                    .groupby("layer")[metric]
                m, s = g.mean(), g.std()
                peak = m.idxmax()
                ax.plot(m.index, m.values, FEATURE_STYLES[feat], marker=FEATURE_MARKERS[feat], ms=3.5,
                        color=FEATURE_COLORS[feat], label=f"{feat} (peak L{peak}: {m[peak]:.3f})")
                ax.fill_between(m.index, m - s, m + s, color=FEATURE_COLORS[feat], alpha=0.1)
                ax.plot(peak, m[peak], "*", ms=12, color=FEATURE_COLORS[feat], mec="k", mew=0.6)
            ax.axhline(0.5, c="k", lw=0.8, ls=":")
            ax.set_title(f"{model} · {noising} noising")
            ax.legend(fontsize=8)
            if i == len(NOISINGS) - 1:
                ax.set_xlabel("DiT block")
            if j == 0:
                ax.set_ylabel(f"{label} (mean over noise levels)")
    fig.suptitle(f"{dataset}: {label} by layer, collapsed vs temporal features "
                 f"(shading = ±1 std across noise levels, ★ = peak layer)")
    _save(fig, out_dir, f"fig8_layer_profile_{short}")

    # ------------------------------------------------------------------ T4. distribution summary
    rows = []
    for model in models:
        for noising in NOISINGS:
            for feat in FEATURES:
                d = df[(df.model == model) & (df.noising == noising) & (df.feature == feat)]
                v = d[metric]
                # scores are means over CV folds, each testing different videos: use all test videos
                n_eval = int(d["num_test"].iloc[0] * d["num_folds"].iloc[0])
                hw = _chance_halfwidth(metric, n_eval)
                rows.append(dict(model=model, noising=noising, feature=feat, n_probes=len(v),
                                 mean=v.mean(), std=v.std(), median=v.median(), max=v.max(),
                                 top5_mean=v.nlargest(5).mean(),
                                 frac_above_0_5=(v > 0.5).mean(),
                                 chance_band_95=hw,
                                 frac_above_band=(v > 0.5 + hw).mean() if not np.isnan(hw) else np.nan))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, "tables", f"T4_summary_{short}.csv"), index=False)

    def pct(x):
        return "--" if pd.isna(x) else f"{100 * x:.0f}\\%"

    lines = ["\\begin{tabular}{lllcccccc}\\toprule",
             f"Model & Noising & Feature & Mean $\\pm$ std & Median & Max & Top-5 mean & "
             f"$>0.5$ & $>0.5+{summ.chance_band_95.iloc[0]:.3f}$\\\\\\midrule"
             if not summ.chance_band_95.isna().all() else
             "Model & Noising & Feature & Mean $\\pm$ std & Median & Max & Top-5 mean & $>0.5$ & --\\\\\\midrule"]
    for r in summ.itertuples():
        lines.append(f"{r.model} & {r.noising} & {r.feature} & {r.mean:.3f} $\\pm$ {r.std:.3f} & "
                     f"{r.median:.3f} & {r.max:.3f} & {r.top5_mean:.3f} & "
                     f"{pct(r.frac_above_0_5)} & {pct(r.frac_above_band)}\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    open(os.path.join(out_dir, "tables", f"T4_summary_{short}.tex"), "w").write("\n".join(lines))
    return summ


def _infer_n_test(df, cat):
    """Number of test videos of one category, read off the accuracy granularity (k / n).

    Only possible with a single split (num_folds == 1); NaN otherwise.
    """
    col = f"test_accuracy_{cat}"
    if col not in df or (df["num_folds"] > 1).any():
        return np.nan
    v = df[col].dropna().to_numpy()
    for n in range(2, int(df["num_test"].max()) + 1):
        if np.all(np.abs(v * n - np.round(v * n)) < 1e-3):
            return n
    return np.nan


def _category_report(df, models, metric, dataset, out_dir, categories, n_test=None):
    """Figs 9-11 and table T5 for one metric, per dataset category (scenario); inverse noising only.

    n_test : optional {category: number of test videos}, for the chance band; otherwise inferred from
             the accuracy granularity (single split only, see _infer_n_test).

    fig9   metric vs noise level and vs layer per category, one line per model (one figure per feature type)
    fig10  bar plot of the absolute metric per category, model and feature: mean over probes and best probe
    fig11  layer profile per category and model, collapsed vs temporal features
    T5     distribution summary per category x model x feature (backs fig10)
    """
    label, short = _metric_label(metric), _metric_short(metric)
    cats = {c: name for c, name in categories.items() if f"{metric}_{c}" in df}
    if not cats:
        print(f"No per-category columns for {metric}; skipping the category plots.")
        return None
    inv = df[df.noising == "inverse"]
    ccol = {c: f"{metric}_{c}" for c in cats}
    n_cat = {c: (n_test or {}).get(c, _infer_n_test(inv, c)) for c in cats}
    hw_cat = {c: _chance_halfwidth(metric, n_cat[c]) for c in cats}
    nrow = len(cats)

    def cat_title(c):
        return f"{cats[c]} (n = {n_cat[c]})" if not np.isnan(n_cat[c]) else cats[c]

    def chance(ax, c):
        ax.axhline(0.5, c="k", lw=0.8, ls=":")
        if not np.isnan(hw_cat[c]):
            ax.axhspan(0.5 - hw_cat[c], 0.5 + hw_cat[c], color="0.6", alpha=0.15, lw=0, zorder=0)

    band_note = "grey band = 95 % chance range" if not all(np.isnan(h) for h in hw_cat.values()) else ""

    # ------------------------------------------------------------------ 9. per-category line plots
    for feat in FEATURES:
        fig, axes = plt.subplots(nrow, 2, figsize=(13, 3.6 * nrow), sharey=True,
                                 constrained_layout=True, squeeze=False)
        for i, c in enumerate(cats):
            for j, (xcol, xlabel, avg_over) in enumerate(X_AXES):
                ax = axes[i, j]
                for mi, model in enumerate(models):
                    g = inv[(inv.model == model) & (inv.feature == feat)].groupby(xcol)[ccol[c]]
                    m, s = g.mean(), g.std()
                    ax.plot(m.index, m.values, FEATURE_STYLES[feat], marker=FEATURE_MARKERS[feat], ms=3,
                            color=f"C{mi}", label=model)
                    ax.fill_between(m.index, m - s, m + s, color=f"C{mi}", alpha=0.08)
                chance(ax, c)
                ax.set_title(f"{cat_title(c)}: vs {xlabel.split(' (')[0]} (averaged over {avg_over})")
                if i == nrow - 1:
                    ax.set_xlabel(xlabel)
                if j == 0:
                    ax.set_ylabel(label)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"{dataset} — inverse noising, {feat} features: {label} per scenario\n"
                     f"(shading = ±1 std across the averaged axis; {band_note})")
        _save(fig, out_dir, f"fig9_category_{short}_{feat}")

    # ------------------------------------------------------------------ T5. per-category summary
    rows = []
    for c in cats:
        for model in models:
            for feat in FEATURES:
                d = inv[(inv.model == model) & (inv.feature == feat)]
                v = d[ccol[c]]
                b = d.loc[v.idxmax()]
                hw = hw_cat[c]
                rows.append(dict(category=cats[c], model=model, feature=feat,
                                 n_test=n_cat[c], n_probes=len(v), mean=v.mean(), std=v.std(),
                                 median=v.median(), max=v.max(), best_layer=int(b.layer),
                                 best_noise_pct=int(b.noise_pct), top5_mean=v.nlargest(5).mean(),
                                 frac_above_0_5=(v > 0.5).mean(), chance_band_95=hw,
                                 frac_above_band=(v > 0.5 + hw).mean() if not np.isnan(hw) else np.nan))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, "tables", f"T5_category_summary_{short}.csv"), index=False)

    def pct(x):
        return "--" if pd.isna(x) else f"{100 * x:.0f}\\%"

    lines = ["\\begin{tabular}{lllccccc}\\toprule",
             "Scenario & Model & Feature & Mean $\\pm$ std & Max (layer, noise) & Top-5 mean & "
             "$>0.5$ & $>$ chance band\\\\\\midrule"]
    for r in summ.itertuples():
        lines.append(f"{r.category} & {r.model} & {r.feature} & {r.mean:.3f} $\\pm$ {r.std:.3f} & "
                     f"{r.max:.3f} (L{r.best_layer}, {r.best_noise_pct}\\%) & {r.top5_mean:.3f} & "
                     f"{pct(r.frac_above_0_5)} & {pct(r.frac_above_band)}\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    open(os.path.join(out_dir, "tables", f"T5_category_summary_{short}.tex"), "w").write("\n".join(lines))

    # ------------------------------------------------------------------ 10. absolute metric bar plots
    # temporal features only
    bar_summ = summ[summ.feature == "temporal"]
    groups = [(model, f"C{mi}") for mi, model in enumerate(models)]
    x, w = np.arange(nrow), 0.8 / len(groups)
    many = nrow > 4                    # many scenarios: stack the two panels, slant the labels
    if many:
        fig, axes = plt.subplots(2, 1, figsize=(max(10, 1.3 * nrow), 10), sharey=True, constrained_layout=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(7 + 1.6 * nrow, 4.8), sharey=True, constrained_layout=True)
    for ax, (stat, title) in zip(axes, [("mean", "mean over all probes (±1 std)"),
                                        ("max", "best probe (label: layer, noise level)")]):
        for k, (model, color) in enumerate(groups):
            sub = bar_summ[bar_summ.model == model].set_index("category").loc[[cats[c] for c in cats]]
            pos = x + (k - (len(groups) - 1) / 2) * w
            bars = ax.bar(pos, sub[stat], w, yerr=sub["std"] if stat == "mean" else None, capsize=3,
                          color=color, edgecolor="k", lw=0.5, label=model, error_kw=dict(lw=0.8))
            for bb, r in zip(bars, sub.itertuples()):
                top = r.mean + r.std if stat == "mean" else r.max
                txt = f"{r.mean:.3f}" if stat == "mean" else f"{r.max:.3f}\nL{r.best_layer}, {r.best_noise_pct}%"
                ax.text(bb.get_x() + bb.get_width() / 2, top + 0.004, txt, ha="center", va="bottom", fontsize=7)
        for i, c in enumerate(cats):                       # per-scenario chance band
            if not np.isnan(hw_cat[c]):
                ax.fill_between([i - 0.45, i + 0.45], 0.5 - hw_cat[c], 0.5 + hw_cat[c], color="0.6",
                                alpha=0.2, lw=0, zorder=0)
        ax.axhline(0.5, c="k", lw=0.8, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels([cats[c] for c in cats], rotation=25 if many else 0, ha="right" if many else "center")
        ax.set_title(title)
    lo = min([(bar_summ["mean"] - bar_summ["std"]).min()] + [0.5 - h for h in hw_cat.values() if not np.isnan(h)])
    axes[0].set_ylim(lo - 0.03, bar_summ["max"].max() + 0.06)
    for ax in (axes if many else axes[:1]):
        ax.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(groups), fontsize=8)
    fig.suptitle(f"{dataset} — inverse noising, temporal features: {label} per scenario"
                 + (f" ({band_note})" if band_note else ""))
    _save(fig, out_dir, f"fig10_category_bars_{short}")

    # ------------------------------------------------------------------ 11. per-category layer profile
    fig, axes = plt.subplots(nrow, len(models), figsize=(6.5 * len(models), 3.6 * nrow), sharex=True,
                             sharey=True, constrained_layout=True, squeeze=False)
    for i, c in enumerate(cats):
        for j, model in enumerate(models):
            ax = axes[i, j]
            for feat in FEATURES:
                g = inv[(inv.model == model) & (inv.feature == feat)].groupby("layer")[ccol[c]]
                m, s = g.mean(), g.std()
                peak = m.idxmax()
                ax.plot(m.index, m.values, FEATURE_STYLES[feat], marker=FEATURE_MARKERS[feat], ms=3,
                        color=FEATURE_COLORS[feat], label=f"{feat} (peak L{peak}: {m[peak]:.3f})")
                ax.fill_between(m.index, m - s, m + s, color=FEATURE_COLORS[feat], alpha=0.1)
            chance(ax, c)
            ax.set_title(f"{cat_title(c)} · {model}")
            ax.legend(fontsize=7)
            if i == nrow - 1:
                ax.set_xlabel("DiT block")
            if j == 0:
                ax.set_ylabel(f"{label} (mean over noise levels)")
    fig.suptitle(f"{dataset} — inverse noising: {label} by layer per scenario, collapsed vs temporal features\n"
                 f"(shading = ±1 std across noise levels" + (f"; {band_note})" if band_note else ")"))
    _save(fig, out_dir, f"fig11_category_layer_profile_{short}")
    return {"summary": summ}


def _bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


def _surprise_report(sum_paths, scene_paths, dataset_key, dataset, out_dir):
    """Relative surprise (IntPhys2), inverse noising only: figs 12-14 and table T6.

    Relative surprise of a scene = z(impossible) - z(possible), z = the probe's log-odds that a video is
    impossible (rel_surprise_logit; rel_surprise_sigmoid is the same on the probability scale). > 0 means
    the probe finds the impossible video more surprising.
    sum_paths   : per-probe summary CSVs (relative_surprise_<model>_inv_noised.csv)
    scene_paths : per-scene CSVs (relative_surprise_scenes_<model>_inv_noised.csv)

    fig12  relative surprise vs layer, one line per model (panels: collapsed / temporal features)
    fig13  relative surprise vs layer per physics condition (panels: feature x model)
    fig14  per-scene relative surprise, first vs second model (temporal features)
    T6     summary per model x feature: mean surprise, share of probes > 0 and significant (paired t-test
           over scenes, BH-FDR q < 0.05 over all inverse probes), share of scenes > 0, best probe, and
           mean surprise per condition
    """
    s = _load(sum_paths, dataset_key)
    sc = _load(scene_paths, dataset_key)
    s, sc = s[s.noising == "inverse"], sc[sc.noising == "inverse"]
    models = list(dict.fromkeys(s["model"]))
    conds = [c for c in DATASET_CATEGORIES["phys2"] if f"rel_surprise_logit_{c}" in s]
    n_scene_cond = sc.groupby("condition")["SceneIndex"].nunique()
    cond_colors = {c: plt.cm.tab10(i + 2) for i, c in enumerate(conds)}
    ylabel = "relative surprise (logit)\nimpossible − possible"

    # one row per probe, from the scene file: paired t-test of the scenes' relative surprise against 0
    k = ["model", "noise_pct", "layer", "feature"]
    pp = sc.groupby(k).agg(rel_logit=("rel_surprise_logit", "mean"), sd=("rel_surprise_logit", "std"),
                           n=("rel_surprise_logit", "size"),
                           frac_scenes_pos=("rel_surprise_logit", lambda v: (v > 0).mean())).reset_index()
    pp["t"] = pp["rel_logit"] / (pp["sd"] / np.sqrt(pp["n"]))
    pp["q"] = _bh_fdr(2 * stats.t.sf(pp["t"].abs(), pp["n"] - 1))
    n_scenes = int(pp["n"].iloc[0])

    # ------------------------------------------------------------------ 12. relative surprise vs layer
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(13, 4.4), sharey=True, constrained_layout=True)
    for ax, feat in zip(axes, FEATURES):
        for mi, model in enumerate(models):
            g = s[(s.model == model) & (s.feature == feat)].groupby("layer")["rel_surprise_logit"]
            m, sd = g.mean(), g.std()
            ax.plot(m.index, m.values, FEATURE_STYLES[feat], marker=FEATURE_MARKERS[feat], ms=3,
                    color=f"C{mi}", label=model)
            ax.fill_between(m.index, m - sd, m + sd, color=f"C{mi}", alpha=0.1)
        ax.axhline(0, c="k", lw=0.8, ls=":")
        ax.set(title=f"{feat} features", xlabel="DiT block")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{dataset} — inverse noising: relative surprise by layer ({n_scenes} scenes; "
                 f"mean over noise levels, shading = ±1 std)")
    _save(fig, out_dir, "fig12_surprise_by_layer")

    # ------------------------------------------------------------------ 13. per physics condition
    fig, axes = plt.subplots(len(FEATURES), len(models), figsize=(6.5 * len(models), 3.8 * len(FEATURES)),
                             sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for i, feat in enumerate(FEATURES):
        for j, model in enumerate(models):
            ax = axes[i, j]
            d = s[(s.model == model) & (s.feature == feat)]
            for c in conds:
                m = d.groupby("layer")[f"rel_surprise_logit_{c}"].mean()
                ax.plot(m.index, m.values, FEATURE_STYLES[feat], marker=FEATURE_MARKERS[feat], ms=3,
                        color=cond_colors[c], label=f"{c} ({n_scene_cond.get(c, '?')} scenes)")
            ax.axhline(0, c="k", lw=0.8, ls=":")
            ax.set_title(f"{model} · {feat} features")
            if i == len(FEATURES) - 1:
                ax.set_xlabel("DiT block")
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{dataset} — inverse noising: relative surprise by layer per physics condition "
                 f"(mean over noise levels)")
    _save(fig, out_dir, "fig13_surprise_conditions_by_layer")

    # ------------------------------------------------------------------ 14. per-scene agreement of the models
    base, other = models[0], models[-1]
    per_scene = sc[sc.feature == "temporal"].groupby(["SceneIndex", "condition", "model"])["rel_surprise_logit"] \
        .mean().unstack("model").reset_index()
    r = np.corrcoef(per_scene[base], per_scene[other])[0, 1]
    lo, hi = per_scene[[base, other]].min().min(), per_scene[[base, other]].max().max()
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    fig, ax = plt.subplots(figsize=(6.8, 6.6), constrained_layout=True)
    for c in conds:
        e = per_scene[per_scene.condition == c]
        ax.scatter(e[base], e[other], s=16, alpha=0.75, color=cond_colors[c], edgecolors="none", label=c)
    ax.plot([lo, hi], [lo, hi], c="k", lw=0.8)
    ax.axhline(0, c="k", lw=0.6, ls=":"); ax.axvline(0, c="k", lw=0.6, ls=":")
    ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal",
           xlabel=f"{base}: relative surprise (logit)", ylabel=f"{other}: relative surprise (logit)")
    ax.set_title(f"r = {r:.3f};  scenes with surprise > 0: {base} {(per_scene[base] > 0).mean():.0%}, "
                 f"{other} {(per_scene[other] > 0).mean():.0%}", fontsize=9)
    ax.legend(fontsize=8, title="condition", title_fontsize=8)
    fig.suptitle(f"{dataset} — inverse noising, temporal features: per-scene relative surprise\n"
                 f"(mean over all layers and noise levels)", fontsize=10)
    _save(fig, out_dir, "fig14_surprise_scene_agreement")

    # ------------------------------------------------------------------ T6. summary table
    rows = []
    for model in models:
        for feat in FEATURES:
            d = s[(s.model == model) & (s.feature == feat)]
            dp = pp[(pp.model == model) & (pp.feature == feat)]
            b = dp.loc[dp["rel_logit"].idxmax()]
            row = dict(model=model, feature=feat, n_probes=len(d),
                       mean_rel_logit=d.rel_surprise_logit.mean(), mean_rel_sigmoid=d.rel_surprise_sigmoid.mean(),
                       mean_fold_std=d.rel_surprise_logit_std.mean() if "rel_surprise_logit_std" in d else np.nan,
                       frac_probes_pos=(d.rel_surprise_logit > 0).mean(),
                       frac_probes_sig=((dp.q < 0.05) & (dp.t > 0)).mean(),
                       frac_scenes_pos=dp.frac_scenes_pos.mean(),
                       best_layer=int(b.layer), best_noise_pct=int(b.noise_pct),
                       best_rel_logit=b.rel_logit, best_t=b.t)
            row.update({f"rel_logit_{c}": d[f"rel_surprise_logit_{c}"].mean() for c in conds})
            rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, "tables", "T6_surprise_summary.csv"), index=False)

    lines = ["% inverse noising; significance: paired t-test over scenes, BH-FDR q < 0.05 over all probes;",
             "% best probe is picked on the same scenes it is scored on (optimistic).",
             "\\begin{tabular}{ll" + "c" * (6 + len(conds)) + "}\\toprule",
             "Model & Feature & Rel.\\ surprise & $\\Delta P$ & Probes $>0$ & Sig.\\ probes & Scenes $>0$ & "
             "Best (layer, noise) & " + " & ".join(c.capitalize() for c in conds) + "\\\\\\midrule"]
    for r_ in summ.itertuples():
        cond_cells = " & ".join(f"{getattr(r_, f'rel_logit_{c}'):.3f}" for c in conds)
        lines.append(f"{r_.model} & {r_.feature} & {r_.mean_rel_logit:.3f} & {r_.mean_rel_sigmoid:.3f} & "
                     f"{100 * r_.frac_probes_pos:.0f}\\% & {100 * r_.frac_probes_sig:.0f}\\% & "
                     f"{100 * r_.frac_scenes_pos:.1f}\\% & {r_.best_rel_logit:.3f} (L{r_.best_layer}, "
                     f"{r_.best_noise_pct}\\%) & {cond_cells}\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    open(os.path.join(out_dir, "tables", "T6_surprise_summary.tex"), "w").write("\n".join(lines))
    return {"summary": summ, "per_probe": pp,
            "n_test_per_condition": {c: 4 * int(n) for c, n in n_scene_cond.items()}}


def make_probe_report(root_dir, cog_fw, cog_inv, repa_fw, repa_inv, dataset="intphys2",
                      out_dir="plots", heatmap_metric="test_auroc", select_metric="test_auroc",
                      line_plot_metrics=None, surprise_cog_inv=None, surprise_repa_inv=None,
                      surprise_scenes_cog_inv=None, surprise_scenes_repa_inv=None):
    """Create all plots and tables.

    root_dir          : folder holding one subfolder of probe CSVs per dataset (<root_dir>/<dataset>/);
                        results go to <root_dir>/<out_dir>/<dataset>/.
    cog_fw / cog_inv / repa_fw / repa_inv : CSV file names inside <root_dir>/<dataset>/.
    dataset           : dataset name: phys2 (IntPhys2) or physion_pp.
    out_dir           : name of the plot folder inside root_dir.
    heatmap_metric    : metric shown in the layer x noise heatmaps.
    select_metric     : metric used to pick the best probe (test AUROC).
    line_plot_metrics : list of metrics for the line plots (figs 3 & 4; one figure per metric and
                        per feature type), the contrast figures 5-8 and table T4 (see
                        _contrast_report), and the per-category (scenario) figures 9-11 and
                        table T5, inverse noising only (see _category_report). Defaults to [heatmap_metric].
    surprise_cog_inv / surprise_repa_inv : phys2 only: per-probe relative-surprise CSVs (inverse noising),
                        inside <root_dir>/<dataset>/.
    surprise_scenes_cog_inv / surprise_scenes_repa_inv : phys2 only: per-scene relative-surprise CSVs
                        (inverse noising). With all four: figs 12-14 and table T6 (see _surprise_report),
                        and the per-condition chance band of figs 9-11 / T5. None skips them.
    """
    line_plot_metrics = list(line_plot_metrics or [heatmap_metric])
    key = dataset.lower().replace("-", "").replace("_", "")
    if key not in SUPPORTED_DATASETS:
        raise NotImplementedError(f"Unsupported dataset '{dataset}'; use phys2 or physion_pp.")
    data_dir = os.path.join(root_dir, dataset)
    out_dir = os.path.join(root_dir, out_dir, dataset)
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)

    csv_paths = [os.path.join(data_dir, f) for f in (cog_fw, cog_inv, repa_fw, repa_inv)]
    df = _load(csv_paths, SUPPORTED_DATASETS[key])
    models = list(dict.fromkeys(df["model"]))          # keeps CogVideoX first
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    metric_label = _metric_label(heatmap_metric)

    # ------------------------------------------------------------------ 1. heatmaps
    heat_rows = []
    for noising in NOISINGS:
        dn = df[df.noising == noising]
        vmax = max(abs(dn[heatmap_metric] - 0.5).max(), 0.05)
        best_overall = _best(dn, select_metric)
        fig, axes = plt.subplots(len(models), len(FEATURES), figsize=(14, 3.6 * len(models)),
                                 constrained_layout=True, squeeze=False)
        for i, model in enumerate(models):
            for j, feat in enumerate(FEATURES):
                ax = axes[i, j]
                d = dn[(dn.model == model) & (dn.feature == feat)]
                g = d.pivot_table(index="noise_pct", columns="layer", values=heatmap_metric)
                im = ax.imshow(g.values, cmap="RdBu_r", vmin=0.5 - vmax, vmax=0.5 + vmax,
                               aspect="auto", origin="lower")
                ax.set_xticks(range(0, g.shape[1], 2)); ax.set_xticklabels(g.columns[::2])
                ax.set_yticks(range(g.shape[0])); ax.set_yticklabels([f"{n}%" for n in g.index])
                ax.set_xlabel("DiT block"); ax.set_ylabel("noise level")
                b = _best(d, select_metric)
                r, c = list(g.index).index(b.noise_pct), list(g.columns).index(b.layer)
                is_global = (model == best_overall.model) and (feat == best_overall.feature)
                ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fill=False,
                                       ec="gold" if is_global else "k", lw=2.5))
                if is_global:
                    ax.text(c, r, "★", ha="center", va="center", color="gold", fontsize=13)
                ax.set_title(f"{model} · {feat}  (best L{b.layer}, {b.noise_pct}%: "
                             f"AUROC {b.test_auroc:.3f}, acc {b.test_accuracy:.3f})",
                             fontsize=9.5, fontweight="bold" if is_global else "normal")
                fig.colorbar(im, ax=ax, label=metric_label)
                heat_rows.append(dict(noising=noising, model=model, feature=feat, layer=int(b.layer),
                                      noise_pct=int(b.noise_pct), timestep=int(b.timestep),
                                      test_auroc=b.test_auroc, test_auroc_std=b.get("test_auroc_std", np.nan),
                                      test_accuracy=b.test_accuracy,
                                      test_accuracy_std=b.get("test_accuracy_std", np.nan),
                                      best_in_noising=is_global))
        fig.suptitle(f"{dataset} — {noising} noising: {metric_label} by layer × noise level "
                     f"(box = best per panel, ★ = best for {noising} noising; selected by {select_metric})")
        _save(fig, out_dir, f"fig1_heatmap_{noising}")
    heat_tab = pd.DataFrame(heat_rows)

    # ------------------------------------------------------------------ 2. bar plot of best probes
    best_rows = []
    for model in models:
        for noising in NOISINGS:
            b = _best(df[(df.model == model) & (df.noising == noising)], select_metric)
            best_rows.append(dict(model=model, noising=noising, feature=b.feature, layer=int(b.layer),
                                  noise_pct=int(b.noise_pct), timestep=int(b.timestep),
                                  test_accuracy=b.test_accuracy, test_accuracy_std=b.get("test_accuracy_std", np.nan),
                                  test_auroc=b.test_auroc, test_auroc_std=b.get("test_auroc_std", np.nan),
                                  train_auroc=b.train_auroc, num_test=b.num_test))
    best_tab = pd.DataFrame(best_rows)

    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.5), sharey=True,
                             constrained_layout=True, squeeze=False)
    metrics = [("test_accuracy", "Accuracy"), ("test_auroc", "AUROC")]
    width, x = 0.36, np.arange(len(metrics))
    global_best = best_tab.loc[best_tab.test_auroc.idxmax()]
    for ax, model in zip(axes[0], models):
        for k, noising in enumerate(NOISINGS):
            r = best_tab[(best_tab.model == model) & (best_tab.noising == noising)].iloc[0]
            vals = [r[m] for m, _ in metrics]
            errs = [r[f"{m}_std"] for m, _ in metrics]
            pos = x + (k - 0.5) * width
            is_g = (model == global_best.model) and (noising == global_best.noising)
            bars = ax.bar(pos, vals, width, yerr=errs, capsize=4, color=NOISING_COLORS[noising],
                          edgecolor="gold" if is_g else "k", linewidth=2.5 if is_g else 0.6,
                          label=f"{noising}: {r.feature}, L{r.layer}, {r.noise_pct}%")
            for bb, v, e in zip(bars, vals, errs):
                ax.text(bb.get_x() + bb.get_width() / 2, v + (0 if np.isnan(e) else e) + 0.005,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.axhline(0.5, c="k", lw=0.8, ls=":")
        ax.set_xticks(x); ax.set_xticklabels([n for _, n in metrics])
        ax.set_ylim(0.4, max(best_tab[["test_accuracy", "test_auroc"]].max()) + 0.08)
        ax.set_title(model); ax.legend(fontsize=8, loc="upper left")
    has_std = best_tab[["test_accuracy_std", "test_auroc_std"]].notna().any().any()
    axes[0, 0].set_ylabel("test score (mean ± std over folds)" if has_std else "test score")
    fig.suptitle(f"{dataset}: best probe per noising type (selected by {select_metric}; gold edge = overall best)")
    _save(fig, out_dir, "fig2_best_probe_bars")

    # ------------------------------------------------------------------ 3 & 4. line plots
    # one figure per metric in line_plot_metrics and per feature type (collapsed / temporal)
    inv = df[df.noising == "inverse"]
    layer_avg = {}
    for lm in line_plot_metrics:
        lm_label, lm_short = _metric_label(lm), _metric_short(lm)

        # 3. inverse-noise metric, model comparison
        for feat in FEATURES:
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
            for ax, (xcol, xlabel, avg_over) in zip(
                    axes, [("noise_pct", "noise level (%)", "layers"), ("layer", "DiT block", "noise levels")]):
                for mi, model in enumerate(models):
                    g = inv[(inv.model == model) & (inv.feature == feat)].groupby(xcol)[lm]
                    m, s = g.mean(), g.std()
                    ax.plot(m.index, m.values, FEATURE_STYLES[feat], marker=FEATURE_MARKERS[feat], ms=3.5,
                            color=f"C{mi}", label=model)
                    ax.fill_between(m.index, m - s, m + s, color=f"C{mi}", alpha=0.08)
                ax.axhline(0.5, c="k", lw=0.8, ls=":")
                ax.set(xlabel=xlabel, ylabel=lm_label,
                       title=f"{lm_label} vs {xlabel.split(' (')[0]} (averaged over {avg_over})")
            axes[0].legend(fontsize=8)
            fig.suptitle(f"{dataset} — inverse noising, {feat} features: model comparison "
                         f"(shading = ±1 std across the averaged axis)")
            _save(fig, out_dir, f"fig3_inverse_{lm_short}_model_comparison_{feat}")

        # 4. forward vs inverse metric vs noise level
        fw_inv_rows = []
        for feat in FEATURES:
            fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.2), sharey=True,
                                     constrained_layout=True, squeeze=False)
            for ax, model in zip(axes[0], models):
                for noising in NOISINGS:
                    g = df[(df.model == model) & (df.noising == noising) & (df.feature == feat)] \
                        .groupby("noise_pct")[lm]
                    m, s = g.mean(), g.std()
                    ax.plot(m.index, m.values, FEATURE_STYLES[feat], marker=FEATURE_MARKERS[feat], ms=3.5,
                            color=NOISING_COLORS[noising], label=noising)
                    ax.fill_between(m.index, m - s, m + s, color=NOISING_COLORS[noising], alpha=0.06)
                    for nl, v in m.items():
                        fw_inv_rows.append({"model": model, "noising": noising, "feature": feat,
                                            "noise_pct": nl, f"mean_{lm}": v})
                ax.axhline(0.5, c="k", lw=0.8, ls=":")
                ax.set(title=model, xlabel="noise level (%)")
                ax.legend(fontsize=8)
            axes[0, 0].set_ylabel(f"{lm_label} (mean over layers)")
            fig.suptitle(f"{dataset} — {feat} features: forward vs inverse noising {lm_label} across noise levels")
            _save(fig, out_dir, f"fig4_forward_vs_inverse_{lm_short}_{feat}")

        # T3: layer-averaged metric per noise level (backs figs 3 & 4)
        layer_avg[lm] = pd.DataFrame(fw_inv_rows).pivot_table(
            index="noise_pct", columns=["model", "noising", "feature"], values=f"mean_{lm}")
        layer_avg[lm].to_csv(os.path.join(out_dir, "tables", f"T3_layer_avg_{lm_short}_by_noise.csv"))

    # ------------------------------------------------------------------ 5-8 & T4. model / noising contrasts
    summary = {lm: _contrast_report(df, models, lm, dataset, out_dir) for lm in line_plot_metrics}

    # ------------------------------------------------------------------ 12-14 & T6. relative surprise (phys2)
    surprise_res = None
    s_files = [surprise_cog_inv, surprise_repa_inv, surprise_scenes_cog_inv, surprise_scenes_repa_inv]
    if SUPPORTED_DATASETS[key] == "phys2":
        s_paths = [os.path.join(data_dir, f) for f in s_files if f]
        missing = [p for p in s_paths if not os.path.exists(p)]
        if len(s_paths) < len(s_files):
            print("Skipping the relative-surprise plots: pass all four surprise_* files.")
        elif missing:
            print("Skipping the relative-surprise plots; missing:\n  " + "\n  ".join(missing))
        else:
            surprise_res = _surprise_report(s_paths[:2], s_paths[2:], SUPPORTED_DATASETS[key], dataset, out_dir)
    elif any(s_files):
        print(f"Relative surprise is only available for phys2; ignoring the surprise_* files for {dataset}.")

    # ------------------------------------------------------------------ 9-11 & T5. per-category (scenario), inverse only
    categories = DATASET_CATEGORIES.get(SUPPORTED_DATASETS[key], {})
    if categories is None:
        categories = _discover_categories(df)
    n_test = surprise_res["n_test_per_condition"] if surprise_res else None
    category = {lm: _category_report(df, models, lm, dataset, out_dir, categories, n_test)
                for lm in line_plot_metrics} if categories else {}

    # ------------------------------------------------------------------ tables
    def fmt(v, s=None, bold=False):
        t = f"{v:.3f}" + (f" $\\pm$ {s:.3f}" if s is not None and not pd.isna(s) else "")
        return f"\\textbf{{{t}}}" if bold else t

    # T1: best probe per model x noising (backs fig 2); overall best in bold
    best_tab.to_csv(os.path.join(out_dir, "tables", "T1_best_probe_per_model_noising.csv"), index=False)
    lines = ["\\begin{tabular}{llcccccc}\\toprule",
             "Model & Noising & Feature & Layer & Noise & $t$ & Test Acc & Test AUROC\\\\\\midrule"]
    for r in best_tab.itertuples():
        g = (r.model == global_best.model) and (r.noising == global_best.noising)
        lines.append(f"{r.model} & {r.noising} & {r.feature} & {r.layer} & {r.noise_pct}\\% & {r.timestep} & "
                     f"{fmt(r.test_accuracy, r.test_accuracy_std, g)} & {fmt(r.test_auroc, r.test_auroc_std, g)}\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    open(os.path.join(out_dir, "tables", "T1_best_probe_per_model_noising.tex"), "w").write("\n".join(lines))

    # T2: best cell of every heatmap panel (backs fig 1)
    heat_tab.to_csv(os.path.join(out_dir, "tables", "T2_heatmap_best_cells.csv"), index=False)
    lines = ["\\begin{tabular}{lllccccc}\\toprule",
             "Noising & Model & Feature & Layer & Noise & $t$ & Test Acc & Test AUROC\\\\\\midrule"]
    for r in heat_tab.itertuples():
        lines.append(f"{r.noising} & {r.model} & {r.feature} & {r.layer} & {r.noise_pct}\\% & {r.timestep} & "
                     f"{fmt(r.test_accuracy, r.test_accuracy_std, r.best_in_noising)} & "
                     f"{fmt(r.test_auroc, r.test_auroc_std, r.best_in_noising)}\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    open(os.path.join(out_dir, "tables", "T2_heatmap_best_cells.tex"), "w").write("\n".join(lines))

    # warn about mismatched splits, which make cross-file comparisons unfair
    sizes = df.groupby(["model", "noising"])[["num_train", "num_test"]].first()
    if sizes.nunique().max() > 1:
        print("WARNING: train/test sizes differ across files:\n", sizes)

    return {"best_probes": best_tab, "heatmap_best": heat_tab, "layer_avg": layer_avg, "summary": summary,
            "category": category, "surprise": surprise_res}


def main():
    root_dir = r"D:\Studies\northeastern\Semester Materials\Fall 26\Multimodal Video\project\items\probe_results"

    args = {
        "root_dir": root_dir,
        "dataset": "physion_pp", # can be phys2 or physion_pp
        "cog_fw": "probe_metrics_CogVideoX-2b_fw_noised.csv",
        "cog_inv": "probe_metrics_CogVideoX-2b_inv_noised.csv",
        "repa_fw": "probe_metrics_Video-repa-2b_fw_noised.csv",
        "repa_inv": "probe_metrics_Video-repa-2b_inv_noised.csv",
        # relative surprise, inverse noising: only for IntPhys2 (phys2); None to skip
        "surprise_cog_inv": "relative_surprise_CogVideoX-2b_inv_noised.csv",
        "surprise_repa_inv": "relative_surprise_Video-repa-2b_inv_noised.csv",
        "surprise_scenes_cog_inv": "relative_surprise_scenes_CogVideoX-2b_inv_noised.csv",
        "surprise_scenes_repa_inv": "relative_surprise_scenes_Video-repa-2b_inv_noised.csv",
        "out_dir": "plots",                 # results -> <root_dir>/plots/<dataset>/
        "heatmap_metric": "test_auroc",     # "test_auroc" or "test_accuracy"
        "select_metric": "test_auroc",
        'line_plot_metrics': ['test_auroc']
    }
    res = make_probe_report(**args)
    #print(res["best_probes"].to_string(index=False))


if __name__ == "__main__":
    main()