"""Fig. D.1 of fitPALSpectra_manuscript.tex: how often each optimizer reaches the lowest chi-square from random starts (or dual-annealing seeds),
with the bounds of the published examples and with wide bounds. A fit counts as successful when its chi-square
is within 1 of the lowest value found for that spectrum (no fit ended between 1 and 10 above it).

    python3 fig_optimizer.py <opt_outcomes.csv> <start_value_summary.csv> <output.pdf>
"""
import csv
import math
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from paper_style import GRID, INK, INK2, grid, setup

METHODS = [  # method, starts, label (NM = Nelder-Mead, DA = dual annealing, see the caption)
    ("trf", "physics", r"TRF, random $\tau$ and $I$"),
    ("trf", "all", "TRF, all random"),
    ("nm", "physics", r"NM + TRF, random $\tau$ and $I$"),
    ("nm", "all", "NM + TRF, all random"),
    ("da", "none", "DA + TRF, random seeds"),
]


def wilson(k, n, z=1.96):
    c = (k + z * z / 2) / (n + z * z)
    h = z / (n + z * z) * math.sqrt(k * (n - k) / n + z * z / 4)
    return 100 * k / n, 100 * (c - h), 100 * (c + h)


opt = {(r["bounds"], r["statistic"], r["case"], r["method"], r["starts"]): (int(r["within_1"]), int(r["runs"]))
       for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
tin = {}
for r in csv.DictReader(open(sys.argv[2], encoding="utf-8")):
    if r["statistic"] == "neyman":
        k, n = tin.get((r["method"], r["starts"]), (0, 0))
        tin[(r["method"], r["starts"])] = (k + int(r["found_minimum"]), n + int(r["fits"]))

PANELS = [("(a) Close lifetimes", r"$\tau$ = 0.11, 0.19, 0.35 ns", "close"),
          ("(b) Table 1 spectrum", r"$\tau$ = 0.15, 0.50 ns", "control"),
          ("(c) 12 tin spectra", r"$\tau\approx$ 0.19, 0.38, 3 ns", "tin")]
setup()
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.75), sharey=True)
y = {m[:2]: len(METHODS) - 1 - i for i, m in enumerate(METHODS)}
for ax, (title, sub, case) in zip(axes, PANELS):
    for m, s, _ in METHODS:
        series = [("wide", tin.get((m, s)) if case == "tin" else opt.get(("generic", "neyman", case, m, s)))]
        if case != "tin":
            series.append(("paper", opt.get(("paper", "neyman", case, m, s))))
        for bounds, kn in series:
            if kn is None:
                continue
            p, lo, hi = wilson(*kn)
            off = 0.13 if bounds == "paper" else -0.13
            if case == "tin":
                off = 0
            ax.errorbar(p, y[(m, s)] + off, xerr=[[p - lo], [hi - p]], fmt="o", markersize=5, color=INK,
                        mfc=INK if bounds == "paper" else "white", markeredgewidth=1.1, elinewidth=0.9, capsize=0,
                        zorder=3)
    ax.set_title(title + "\n", loc="left", fontsize=8.5)
    ax.text(0.0, 1.03, sub, transform=ax.transAxes, fontsize=7.6, color=INK2, va="bottom", ha="left")
    ax.set_xlim(40, 103)
    ax.set_xticks([40, 60, 80, 100])
    grid(ax, "x")
axes[0].set_yticks(range(len(METHODS)))
axes[0].set_yticklabels([lab for *_, lab in reversed(METHODS)], color=INK, fontsize=8)
axes[1].set_xlabel(r"fits that reached the lowest $\chi^2$ (%)")
handles = [Line2D([], [], marker="o", color=INK, linestyle="none", markersize=5,
                  label="bounds of the published examples"),
           Line2D([], [], marker="o", color=INK, mfc="white", markeredgewidth=1.1, linestyle="none", markersize=5,
                  label="wide bounds")]
fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.6, 1.02), labelcolor=INK,
           columnspacing=1.5, handletextpad=0.3)
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
fig.savefig(sys.argv[3])
fig.savefig(sys.argv[3].replace(".pdf", ".png"), dpi=200)
print("saved", sys.argv[3])
print("tin chi2:", tin)
