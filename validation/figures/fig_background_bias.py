"""Fig. C.2 of fitPALSpectra_manuscript.tex: bias of the fitted background against the background level, for the three conventions.

Lines: estimate of a flat Poisson background B from many channels, with data weights max(y, 1) (chi-square),
by Poisson maximum likelihood, and from the non-empty channels only (mean of the non-empty channels, LT10).
Points: fits of whole spectra, Monte Carlo (Table 1 spectrum, 1000 realizations each, standard error of the
mean) and the six simulated tin spectra of Petschke et al. (fit uncertainty).

    python3 fig_background_bias.py <mc_final_summary.csv> <tin_fits.csv> <lt10_comparison.csv> <output.pdf>
"""
import csv
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import poisson

from paper_style import CHI2, INK, INK2, LT10, POISSON, grid, setup


def data_weighted(B):
    y = np.arange(0, int(B + 20 * math.sqrt(B) + 50))
    p = poisson.pmf(y, B)
    w = np.maximum(y, 1)
    return np.sum(p * y / w) / np.sum(p / w) - B


mc_csv, tin_csv, lt_csv, out = sys.argv[1:5]
mc = {(r["scenario"], r["statistic"]): r for r in csv.DictReader(open(mc_csv, encoding="utf-8")) if r["param"] == "Background"}
tin = [r for r in csv.DictReader(open(tin_csv, encoding="utf-8")) if r["kind"] == "sim"]
lt = list(csv.DictReader(open(lt_csv, encoding="utf-8")))
truth = {r["level"]: float(r["BG"]) for r in lt if r["kind"] == "sim" and r["source"] == "true" and r["BG"]}
lt10 = [r for r in lt if r["kind"] == "sim" and r["source"] == "LT10"]

setup()
fig, ax = plt.subplots(figsize=(6.2, 3.6))
B = np.logspace(np.log10(0.8), np.log10(150), 300)
ax.axhline(0, color=POISSON, linewidth=1.6, label="Poisson maximum likelihood")
ax.plot(B, [data_weighted(b) for b in B], color=CHI2, linewidth=1.6, label=r"$\chi^2$ with data weights $\max(y_i,1)$")
ax.plot(B, B / (1 - np.exp(-B)) - B, color=LT10, linewidth=1.6, label="non-empty channels only")

# Monte Carlo: mean bias of 1000 fits, standard error of the mean
for (scen, stat), r in sorted(mc.items()):
    color, marker = (POISSON, "o") if stat == "poisson" else (CHI2, "s")
    ax.errorbar(float(r["truth"]), float(r["bias"]), yerr=float(r["sd"]) / math.sqrt(float(r["n"])), fmt=marker,
                color=color, markersize=5.5, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
# simulated tin spectra: single fits with their uncertainties
for r in tin:
    color, marker = (POISSON, "o") if r["statistic"] == "poisson" else (CHI2, "s")
    ax.errorbar(truth[r["level"]], float(r["BG"]) - truth[r["level"]], yerr=float(r["dBG"]), fmt=marker, mfc="white",
                color=color, markersize=5, markeredgewidth=1.1, zorder=4)
for r in lt10:
    ax.errorbar(truth[r["level"]], float(r["BG"]) - truth[r["level"]], yerr=float(r["dBG"]), fmt="^", mfc="white",
                color=LT10, markersize=5.5, markeredgewidth=1.1, zorder=4)

ax.set_xscale("log")
ax.set_xlim(0.8, 150)
ax.set_ylim(-1.45, 0.65)
ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
ax.set_xlabel("true background $B$ (counts per channel)")
ax.set_ylabel("fitted $-$ true background (counts per channel)")
grid(ax)
from matplotlib.lines import Line2D
extra = [Line2D([], [], color=INK2, marker="s", linestyle="none", markersize=5, markeredgecolor="white", label="Monte Carlo, Table 1 spectrum (filled)"),
         Line2D([], [], color=INK2, marker="s", linestyle="none", mfc="white", markersize=5, label="simulated tin spectra (open)"),
         Line2D([], [], color=LT10, marker="^", linestyle="none", mfc="white", markersize=5.5, label="LT10, simulated tin spectra")]
h, l = ax.get_legend_handles_labels()
ax.legend(h + extra, l + [e.get_label() for e in extra], loc="upper right", fontsize=7.4, labelcolor=INK, ncol=1, borderaxespad=0.2)
fig.tight_layout()
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("saved", out)
