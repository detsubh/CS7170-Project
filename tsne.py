#!/usr/bin/env python3
"""
t-SNE of IntPhys2 possible vs impossible videos, plus t-SNE of the
(impossible - possible) embedding differences, for one (layer, noise level)
of a cache_data.py activation cache. Temporal features only (cache pooling
"spatial_mean", (3, 1920) flattened to (5760,), as in probe.py).

Put this file in the codebase root next to data.py. Set the run configuration
in the `args` dict at the bottom of this file, then run:

    python tsne.py

noise_level is the value from the probe_metrics CSV, i.e. the cache's
noise_level_steps value (inverse) or noise_timesteps value (forward).

Outputs, in out_dir:
    tsne_videos.png            t-SNE of every video, coloured possible/impossible,
                               marker = condition, thin lines join matched pairs
    tsne_differences.png       pair differences coloured by condition: t-SNE (left) and
                               an uncentred linear projection (right) whose origin is
                               "no difference"; x = mean-difference direction,
                               y = top orthogonal direction
    videos_embedding.csv       per-video t-SNE coordinates + metadata
    pairs_embedding.csv        per-pair t-SNE and projection coordinates + metadata
    summary.json               settings and difference-consistency statistics
"""

import json
import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import METADATA_FILE, CachedNoisedActivationDataset, load_cache_metadata  # noqa: E402

SPLIT = "Main"                 # IntPhys2 split used by probe.py
TEMPORAL_POOLING = "spatial_mean"
NOISING_MODE = {"inverse": "inv_noised", "forward": "fw_noised"}
LABEL_NAMES = {1: "possible", 0: "impossible"}
LABEL_COLORS = {1: "#2a7ab9", 0: "#d6463a"}
CONDITION_MARKERS = ["o", "s", "^", "D", "v", "P"]


# --------------------------------------------------------------------------- loading
def find_cache_dir(data_root: Union[str, Path], model: str, noising: str) -> Path:
    """<model>_<mode> folder holding a complete Main split, searched like probe.find_cache_root."""
    root, name = Path(data_root), f"{model}_{NOISING_MODE[noising]}"
    if not root.is_dir():
        raise FileNotFoundError(f"Data root {root} does not exist.")
    if root.name.lower() == name.lower():
        candidates = [root]
    elif (root / name).is_dir():
        candidates = [root / name]
    else:
        candidates = sorted(p for p in root.rglob("*") if p.is_dir() and p.name.lower() == name.lower())
    complete = [p for p in candidates if (p / SPLIT / METADATA_FILE).is_file()]
    if len(complete) != 1:
        raise FileNotFoundError(
            f"Expected exactly one complete {name}/{SPLIT} cache under {root}, found "
            f"{[str(p) for p in complete] or 'none'}."
        )
    return complete[0]


def load_temporal_features(cache_dir: Path, layer: int, noise_level: int):
    """(N, 5760) float32 features and the metadata of every cached IntPhys2 video."""
    df, config = load_cache_metadata(cache_dir, SPLIT)
    if config.get("dataset", "phys2") != "phys2":
        raise ValueError(f"{cache_dir} is a {config.get('dataset')} cache; only IntPhys2 is supported.")
    ds = CachedNoisedActivationDataset(df, config, level=noise_level, layer=layer, pooling=TEMPORAL_POOLING)
    feats = np.stack([ds[i][0].float().reshape(-1).numpy() for i in range(len(ds))])
    return feats, ds.metadata.copy(), config


# --------------------------------------------------------------------------- pairing
def make_pairs(meta: pd.DataFrame) -> pd.DataFrame:
    """
    Match each impossible video with its possible counterpart. IntPhys2 types are
    {1,2}_Possible / {1,2}_Impossible within a SceneIndex, so k_Impossible is paired
    with k_Possible of the same SceneIndex. A SceneIndex whose prefixes do not match
    falls back to every possible x impossible combination within it.
    """
    meta = meta.assign(prefix=meta["type"].str.split("_", n=1).str[0])
    rows = []
    for scene_index, g in meta.groupby("SceneIndex", sort=False):
        pos, imp = g[g.label == 1], g[g.label == 0]
        if pos.empty or imp.empty:
            continue
        matched = imp.merge(pos, on="prefix", suffixes=("_imp", "_pos"))
        how = "prefix"
        if matched.empty:
            matched = imp.merge(pos, how="cross", suffixes=("_imp", "_pos"))
            how = "all_combinations"
        for r in matched.itertuples():
            rows.append(dict(name_imp=r.name_imp, name_pos=r.name_pos, SceneIndex=scene_index,
                             scene=r.scene_imp, condition=r.condition_imp, pairing=how))
    if not rows:
        raise ValueError("No possible/impossible pairs found within any SceneIndex.")
    pairs = pd.DataFrame(rows)
    pos_of = {n: i for i, n in enumerate(meta["name"])}
    pairs["i_imp"] = pairs["name_imp"].map(pos_of)
    pairs["i_pos"] = pairs["name_pos"].map(pos_of)
    return pairs


# --------------------------------------------------------------------------- main function
def tsne_possible_impossible(
    layer: int,
    noise_level: int,
    data_root: Union[str, Path],
    model: str = "Video-repa-2b",
    noising: str = "inverse",
    out_dir: Optional[Union[str, Path]] = None,
    pca_dim: int = 50,
    perplexity: float = 30.0,
    draw_pair_lines: bool = True,
    seed: int = 0,
):
    """
    layer, noise_level : configuration to visualise (noise_level = CSV value).
    data_root          : directory containing the <model>_<inv|fw>_noised cache.
    Returns a dict with the video embedding, pair embedding, and summary.
    """
    if noising not in NOISING_MODE:
        raise ValueError(f"noising must be one of {list(NOISING_MODE)}, got {noising!r}.")
    cache_dir = find_cache_dir(data_root, model, noising)
    out_dir = Path(out_dir or f"tsne_{model}_{noising}_L{layer}_n{noise_level}")
    out_dir.mkdir(parents=True, exist_ok=True)

    X, meta, config = load_temporal_features(cache_dir, layer, noise_level)
    n, d = X.shape
    print(f"{model} | {noising} | layer {layer} | noise {noise_level}: {n} videos, {d}-dim temporal features")

    # standardize across videos (as probe.py does), PCA, t-SNE
    Xs = StandardScaler().fit_transform(X)
    k_pca = min(pca_dim, n - 1, d)
    pca = PCA(n_components=k_pca, random_state=seed)
    Z = pca.fit_transform(Xs)
    perp = min(perplexity, (n - 1) / 3)
    Y = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto",
             random_state=seed).fit_transform(Z)
    meta = meta.reset_index(drop=True)
    meta["tsne_x"], meta["tsne_y"] = Y[:, 0], Y[:, 1]
    conditions = sorted(meta["condition"].unique())
    marker_of = {c: CONDITION_MARKERS[i % len(CONDITION_MARKERS)] for i, c in enumerate(conditions)}

    pairs = make_pairs(meta)
    title_cfg = f"{model} · {noising} noising · layer {layer} · noise level {noise_level} · temporal"

    # ---- figure 1: videos
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    if draw_pair_lines:
        for r in pairs.itertuples():
            ax.plot(Y[[r.i_pos, r.i_imp], 0], Y[[r.i_pos, r.i_imp], 1], c="grey", lw=0.4, alpha=0.35, zorder=1)
    for lab in (1, 0):
        for c in conditions:
            m = (meta.label == lab) & (meta.condition == c)
            ax.scatter(Y[m, 0], Y[m, 1], s=22, c=LABEL_COLORS[lab], marker=marker_of[c],
                       edgecolors="white", linewidths=0.4, alpha=0.85, zorder=2)
    handles = [plt.Line2D([], [], ls="", marker="o", c=LABEL_COLORS[l], label=LABEL_NAMES[l]) for l in (1, 0)]
    handles += [plt.Line2D([], [], ls="", marker=marker_of[c], c="k", mfc="none", label=c) for c in conditions]
    if draw_pair_lines:
        handles.append(plt.Line2D([], [], c="grey", lw=0.8, label="matched pair"))
    ax.legend(handles=handles, fontsize=8, loc="best")
    ax.set(title=f"t-SNE of videos\n{title_cfg}", xticks=[], yticks=[])
    fig.savefig(out_dir / "tsne_videos.png", dpi=200)
    plt.close(fig)

    # ---- differences: impossible - possible, in standardized feature space
    D = Xs[pairs.i_imp.to_numpy()] - Xs[pairs.i_pos.to_numpy()]
    n_pairs = len(D)
    k_pca_d = min(pca_dim, n_pairs - 1, D.shape[1])
    Dz = PCA(n_components=k_pca_d, random_state=seed).fit_transform(D)

    perp_d = min(perplexity, (n_pairs - 1) / 3)
    Yd = TSNE(n_components=2, perplexity=perp_d, init="pca", learning_rate="auto",
              random_state=seed).fit_transform(Dz)
    pairs["tsne_x"], pairs["tsne_y"] = Yd[:, 0], Yd[:, 1]

    # consistency of the violation direction: leave-one-out cosine to the mean difference
    norms = np.linalg.norm(D, axis=1, keepdims=True) + 1e-8
    total = D.sum(0)
    loo_mean = (total[None, :] - D) / max(n_pairs - 1, 1)
    loo_cos = (D * loo_mean).sum(1) / (norms[:, 0] * (np.linalg.norm(loo_mean, axis=1) + 1e-8))
    pairs["loo_cosine_to_mean_diff"] = loo_cos

    # ---- origin-anchored projection: linear, no centring, so a zero difference maps to (0, 0)
    # x = projection on the unit mean-difference direction (the average violation direction)
    # y = projection on the strongest direction of what remains, orthogonal to x
    mean_diff = D.mean(0)
    u1 = mean_diff / (np.linalg.norm(mean_diff) + 1e-8)
    x_proj = D @ u1
    R = D - np.outer(x_proj, u1)
    u2 = np.linalg.svd(R, full_matrices=False)[2][0]  # uncentred SVD keeps the origin fixed
    y_proj = D @ u2
    if np.median(y_proj) < 0:                          # SVD sign is arbitrary; fix it for reproducibility
        u2, y_proj = -u2, -y_proj
    pairs["proj_mean_dir"], pairs["proj_orth_dir"] = x_proj, y_proj
    # share of the differences' squared norm the two axes capture (how much of each |d| the plot shows)
    captured = float((x_proj ** 2 + y_proj ** 2).sum() / ((D ** 2).sum() + 1e-8))

    # ---- figure 2: differences coloured by condition; t-SNE (left), origin-anchored projection (right)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    cmap = plt.get_cmap("tab10")
    for ax, (px, py) in zip(axes, [(Yd[:, 0], Yd[:, 1]), (x_proj, y_proj)]):
        ax.grid(True, ls="--", lw=0.5, alpha=0.5, zorder=0)
        for i, c in enumerate(conditions):
            m = (pairs.condition == c).to_numpy()
            ax.scatter(px[m], py[m], s=40, color=cmap(i % 10), marker=marker_of[c], label=f"{c} (n={m.sum()})",
                       edgecolors="white", linewidths=0.5, zorder=2)
    ax = axes[1]
    ax.axhline(0, c="k", lw=0.9, alpha=0.7, zorder=1)
    ax.axvline(0, c="k", lw=0.9, alpha=0.7, zorder=1)
    ax.scatter([0], [0], s=120, c="k", marker="X", zorder=3, label="no difference (origin)")
    ax.set_aspect("equal", adjustable="datalim")
    axes[0].set(xlabel="t-SNE 1", ylabel="t-SNE 2", title="t-SNE (axes and origin have no meaning)")
    axes[1].set(xlabel="projection on mean difference direction",
                ylabel="projection on top orthogonal direction",
                title=f"Linear projection, origin = no difference  ({captured:.1%} of ‖d‖² shown)")
    for ax in axes:
        ax.legend(fontsize=9, markerscale=1.5, loc="best")
    fig.suptitle(f"Pair differences (impossible − possible)\n{title_cfg}")
    fig.savefig(out_dir / "tsne_differences.png", dpi=200)
    plt.close(fig)

    # ---- save tables + summary
    meta.drop(columns=["cache_path"], errors="ignore").to_csv(out_dir / "videos_embedding.csv", index=False)
    pairs.to_csv(out_dir / "pairs_embedding.csv", index=False)
    summary = dict(
        model=model, noising=noising, layer=layer, noise_level=noise_level, pooling="temporal (spatial_mean)",
        cache_dir=str(cache_dir), num_videos=int(n), feature_dim=int(d),
        num_pairs=int(n_pairs), pairing_fallback_scenes=int(
            pairs.loc[pairs.pairing == "all_combinations", "SceneIndex"].nunique()),
        pca_dim_videos=int(k_pca), pca_explained_variance_videos=float(pca.explained_variance_ratio_.sum()),
        perplexity_videos=float(perp), perplexity_pairs=float(perp_d),
        loo_cosine_mean=float(loo_cos.mean()),
        loo_cosine_frac_positive=float((loo_cos > 0).mean()),
        loo_cosine_by_condition={c: float(v) for c, v in pairs.groupby("condition").loo_cosine_to_mean_diff.mean().items()},
        mean_diff_norm=float(np.linalg.norm(mean_diff)),
        projection_captured_sq_norm=captured,
        projection_frac_positive_mean_dir=float((x_proj > 0).mean()),
        seed=seed,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("num_pairs", "loo_cosine_mean", "loo_cosine_frac_positive")},
                     indent=2))
    return dict(videos=meta, pairs=pairs, summary=summary)


if __name__ == "__main__":
    # Edit these values to configure the run.
    args = dict(
        layer=9,                     # transformer layer to visualise
        noise_level=40,              # noise level value from the probe_metrics CSV
        # directory containing the <model>_<inv|fw>_noised cache
        data_root="/courses/CS7170.202710/students/de.t/code/cached_data/phys2/Video-repa-2b_inv_noised/", 
        model="Video-repa-2b",       # "CogVideoX-2b" or "Video-repa-2b"
        noising="inverse",           # "inverse" or "forward"
        out_dir="/courses/CS7170.202710/students/de.t/code/plots/",                # None -> tsne_<model>_<noising>_L<layer>_n<noise_level>
        pca_dim=50,
        perplexity=30.0,
        draw_pair_lines=True,
        seed=0,
    )
    tsne_possible_impossible(**args)