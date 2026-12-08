"""Figure for R2: fraction of fits reaching the lowest chi2, and run time, per optimizer.

Usage: python3 -I r2_figure.py <r2_summary.csv> <out_basename>
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ROWS = [("trf", "physics", "TRF only\n(random τ, I)"), ("trf", "all", "TRF only\n(all random)"),
        ("nm", "physics", "Nelder–Mead + TRF\n(random τ, I)"), ("nm", "all", "Nelder–Mead + TRF\n(all random)"),
        ("da", "none", "Dual annealing + TRF\n(no start needed)")]
CASES = [("close", "Close lifetimes 110/190/350 ps", "#257de0", "o", True),
         ("control", "Table 1 spectrum (150/500 ps)", "#666666", "s", False)]

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
get = {(r["case"], r["method"], r["starts"]): r for r in rows}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.titlecolor": INK, "axes.titlesize": 9.5, "axes.titleweight": "bold"})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
ypos = {(m, s): len(ROWS) - 1 - i for i, (m, s, _) in enumerate(ROWS)}
for (case, label, color, marker, filled), off in zip(CASES, (0.13, -0.13)):
    ys, xs, lo, hi, ts = [], [], [], [], []
    for m, s, _ in ROWS:
        r = get.get((case, m, s))
        if r is None:
            continue
        ys.append(ypos[(m, s)] + off)
        xs.append(100 * float(r["rate"]))
        lo.append(max(0.0, 100 * (float(r["rate"]) - float(r["ci_lo"]))))
        hi.append(max(0.0, 100 * (float(r["ci_hi"]) - float(r["rate"]))))
        ts.append(float(r["median_runtime_s"]))
    kw = dict(fmt=marker, color=color, markersize=6, elinewidth=1.1, capsize=0,
              markerfacecolor=color if filled else "white", markeredgewidth=1.2, label=label, zorder=3)
    ax1.errorbar(xs, ys, xerr=[lo, hi], **kw)
    ax2.errorbar(ts, ys, **kw)
ax1.set_title("Fits reaching the lowest χ² (%)", loc="left")
ax1.set_xlabel("Δχ² ≤ 0.1 from the best fit found; bars: 95% interval")
ax1.set_xlim(70, 101)
ax2.set_title("Median time per fit (s)", loc="left")
ax2.set_xscale("log")
ax2.set_xlabel("seconds, one core (log scale)")
for ax in (ax1, ax2):
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([lab for _, _, lab in reversed(ROWS)])
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
h, l = ax1.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(sys.argv[2] + ".png", dpi=200)
fig.savefig(sys.argv[2] + ".pdf")
print("saved", sys.argv[2])
