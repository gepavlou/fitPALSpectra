"""Fig. C.1 of fitPALSpectra_manuscript.tex: Monte Carlo bias and 1-sigma coverage per parameter (1000 realizations per scenario).

    python3 fig_mc.py <mc_final_summary.csv> <output.pdf>
"""
import csv
import math
import sys

import matplotlib.pyplot as plt

from paper_style import CHI2, GRID, INK, INK2, POISSON, grid, setup

CONFIGS = [  # scenario, statistic, label, color, marker, filled
    ("A", "poisson", r"Poisson, $2\times10^6$ counts, $B=100$", POISSON, "o", True),
    ("A", "neyman", r"$\chi^2$ (data weights), $2\times10^6$ counts, $B=100$", CHI2, "s", True),
    ("B", "poisson", r"Poisson, $2\times10^5$ counts, $B=10$", POISSON, "o", False),
    ("B", "neyman", r"$\chi^2$ (data weights), $2\times10^5$ counts, $B=10$", CHI2, "s", False),
]
LABELS = {"τ1 (ps)": r"$\tau_1$", "τ2 (ps)": r"$\tau_2$", "I1 (sample)": r"$I_1$ (sample)", "I2 (sample)": r"$I_2$ (sample)",
          "I1 (source)": r"$I_1$ (source)", "I2 (source)": r"$I_2$ (source)", "Prompt shift (ps)": r"shift $\Delta_1$",
          "IRF FWHM (ps)": r"FWHM$_1$", "Background": r"background $B$"}

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
params = []
for r in rows:
    if r["param"] not in params:
        params.append(r["param"])
get = {(r["scenario"], r["statistic"], r["param"]): r for r in rows}
n = max(int(r["n"]) for r in rows)

setup()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
ypos = {p: len(params) - 1 - i for i, p in enumerate(params)}
offsets = [-0.27, -0.09, 0.09, 0.27]
se = 1 / math.sqrt(n)
ax1.axvspan(-2 * se, 2 * se, color=GRID, zorder=0)
ax1.axvline(0, color=INK2, linewidth=0.9, linestyle="--", zorder=1)
cov = 0.682689
se_cov = math.sqrt(cov * (1 - cov) / n)
ax2.axvspan(100 * (cov - 2 * se_cov), 100 * (cov + 2 * se_cov), color=GRID, zorder=0)
ax2.axvline(100 * cov, color=INK2, linewidth=0.9, linestyle="--", zorder=1)
for (scen, stat, label, color, marker, filled), off in zip(CONFIGS, offsets):
    ps = [p for p in params if (scen, stat, p) in get]
    ys = [ypos[p] + off for p in ps]
    kw = dict(marker=marker, s=26, linewidths=1.1, zorder=3, edgecolors=color,
              facecolors=color if filled else "white", label=label)
    ax1.scatter([float(get[(scen, stat, p)]["bias_over_sd"]) for p in ps], ys, **kw)
    ax2.scatter([100 * float(get[(scen, stat, p)]["cov1"]) for p in ps], ys, **kw)
for ax in (ax1, ax2):
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([LABELS.get(p, p) for p in reversed(params)], color=INK)
    grid(ax, "x")
ax1.set_title("(a) Bias of the fitted values", loc="left")
ax1.set_xlabel("(mean fit $-$ truth) / standard deviation of the fits")
ax2.set_title("(b) Coverage of the reported uncertainty", loc="left")
ax2.set_xlabel(r"fits with $|$fit $-$ truth$|\leq\sigma$ (%)")
ax2.set_xlim(-2, 100)
h, l = ax1.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.87))
fig.savefig(sys.argv[2])
fig.savefig(sys.argv[2].replace(".pdf", ".png"), dpi=200)
print("saved", sys.argv[2])
