"""Encoder baselines: test AUROC vs relative depth, IntPhys2 and Physion++ (from the results workbooks)."""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ip2, ppp, out = sys.argv[1:4]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"VideoMAEv2": "tab:green", "V-JEPA 1": "tab:purple"}
LABEL = {"VideoMAEv2": "VideoMAEv2 (ViT-B, 12 blocks)", "V-JEPA 1": "V-JEPA (ViT-L, 24 blocks)"}
STYLE = {"chunks (3)": ("s", "--", "temporal"), "mean": ("o", ":", "collapsed")}

def band(n):  # 95% chance band of AUROC, balanced classes
    return 1.96 * np.sqrt((n + 1) / (3 * n * n))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, path, n, title, dit in (
    (axes[0], ip2, 320, "IntPhys 2 (320 test videos)", [("CogVideoX-2B best", 0.614, "tab:blue"), ("VideoREPA-2B best", 0.625, "tab:orange")]),
    (axes[1], ppp, 768, "Physion++, all 10 scenarios (768 test videos)", []),
):
    pm = pd.read_excel(path, "Probe metrics")
    for (m, p), g in pm.groupby(["model", "pooling"]):
        g = g.sort_values("relative_depth")
        mk, ls, feat = STYLE[p]
        ax.plot(g.relative_depth, g.auroc, ls, marker=mk, ms=4.5, color=COLORS[m], label=f"{LABEL[m]}, {feat}")
    ax.axhspan(0.5 - band(n), 0.5 + band(n), color="0.85", alpha=0.6, lw=0, label="95% chance band")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    for lab, v, c in dit:
        ax.axhline(v, color=c, ls="-.", lw=1.3, label=f"{lab} (DiT, inverse noising)")
    ax.set_title(title); ax.set_xlabel("relative depth (block + 1) / #blocks"); ax.set_ylabel("test AUROC")
    ax.set_xlim(0, 1.02)
axes[0].legend(fontsize=8.5, loc="lower right", frameon=True)
fig.suptitle("Encoder baselines: linear-probe test AUROC by relative depth (temporal = 3 chunks, collapsed = mean)", fontsize=12)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("wrote", out)
