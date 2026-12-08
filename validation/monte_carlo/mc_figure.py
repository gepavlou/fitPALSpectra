"""Figure for the Monte Carlo study: normalised bias and 1-sigma coverage per parameter.

Usage: python3 -I mc_figure.py <summary.csv> <out_basename>
"""
import csv
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CONFIGS = [  # (scenario, statistic, label, color, marker, filled)
    ("A", "poisson", "Poisson likelihood, Table 1 counts", "#257de0", "o", True),
    ("A", "neyman", "χ² with data weights, Table 1 counts", "#f47230", "s", True),
    ("B", "poisson", "Poisson likelihood, 10× fewer counts", "#257de0", "o", False),
    ("B", "neyman", "χ² with data weights, 10× fewer counts", "#f47230", "s", False),
]
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
params = []
for r in rows:
    if r["param"] not in params:
        params.append(r["param"])
get = {(r["scenario"], r["statistic"], r["param"]): r for r in rows}
n = max(int(r["n"]) for r in rows)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.titlecolor": INK,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold"})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 4.3), sharey=True)
ypos = {p: len(params) - 1 - i for i, p in enumerate(params)}
offsets = [-0.27, -0.09, 0.09, 0.27]

se_bias = 1 / math.sqrt(n)
ax1.axvspan(-2 * se_bias, 2 * se_bias, color=GRID, zorder=0)
ax1.axvline(0, color=INK2, linewidth=1.0, linestyle="--", zorder=1)
cov, se_cov = 0.682689, math.sqrt(0.682689 * (1 - 0.682689) / n)
ax2.axvspan(100 * (cov - 2 * se_cov), 100 * (cov + 2 * se_cov), color=GRID, zorder=0)
ax2.axvline(100 * cov, color=INK2, linewidth=1.0, linestyle="--", zorder=1)

for (scen, stat, label, color, marker, filled), off in zip(CONFIGS, offsets):
    ys = [ypos[p] + off for p in params if (scen, stat, p) in get]
    b = [float(get[(scen, stat, p)]["bias_over_sd"]) for p in params if (scen, stat, p) in get]
    c = [100 * float(get[(scen, stat, p)]["cov1"]) for p in params if (scen, stat, p) in get]
    kw = dict(marker=marker, s=34, linewidths=1.2, zorder=3, edgecolors=color,
              facecolors=color if filled else "white", label=label)
    ax1.scatter(b, ys, **kw)
    ax2.scatter(c, ys, **kw)

for ax in (ax1, ax2):
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels(list(reversed(params)))
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
ax1.set_title("Bias / scatter of fitted values", loc="left")
ax1.set_xlabel("(mean fit − truth) / standard deviation of fits")
ax2.set_title("1σ coverage of reported uncertainty", loc="left")
ax2.set_xlabel("Realisations with |fit − truth| ≤ σ (%)")
ax2.set_xlim(0, 100)
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8.3,
           bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.87))
fig.savefig(sys.argv[2] + ".png", dpi=200)
fig.savefig(sys.argv[2] + ".pdf")
print("saved", sys.argv[2])
