"""Figure: recovery of known parameters from the Petschke et al. (2019) simulated tin spectra.

Usage: python3 -I make_figure.py <tin_fits.csv> <out_basename>
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = ["500k", "1000k", "1500k", "2000k", "2500k", "2800k"]
T11 = {  # DQuickLTFit, Table 11: (tau1, s), (tau3, s), (I3, s)  [ps, ps, fraction]
    "500k": [(194.6, 2.8), (2954, 528), (0.0036, 0.0003)],
    "1000k": [(192.4, 2.0), (2858, 259), (0.0046, 0.0003)],
    "1500k": [(192.7, 1.7), (3083, 207), (0.0049, 0.0003)],
    "2000k": [(192.3, 1.4), (3096, 175), (0.0049, 0.0003)],
    "2500k": [(191.5, 1.3), (3022, 151), (0.0050, 0.0003)],
    "2800k": [(190.3, 1.3), (2883, 133), (0.0052, 0.0003)],
}
INPUT = {"tau1": 192.0, "tau3": 3.05, "I3": 0.5}

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = [  # fixed categorical order: slot 1, 2, 3
    ("poisson", "fitPALSpectra, Poisson likelihood", "#257de0", "o"),
    ("neyman", "fitPALSpectra, χ² with data weights", "#f47230", "s"),
    ("dquick", "DQuickLTFit (Petschke et al., Table 11)", "#00b894", "^"),
]

rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if r["kind"] == "sim"]
by = {(r["level"], r["statistic"]): r for r in rows}
M = {lv: int(by[(lv, "neyman")]["total_counts"]) / 1e6 for lv in LEVELS}
dodge = {"poisson": -0.035, "neyman": 0.0, "dquick": 0.035}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold"})
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True)
panels = [
    (axs[0, 0], "bg", "Background: fitted / measured level", None),
    (axs[0, 1], "I3", "Long-lived intensity $I_3$ (%)", INPUT["I3"]),
    (axs[1, 0], "tau3", "Long-lived lifetime $\\tau_3$ (ns)", INPUT["tau3"]),
    (axs[1, 1], "tau1", "Bulk lifetime $\\tau_1$ (ps)", INPUT["tau1"]),
]
for ax, key, title, ref in panels:
    ax.set_title(title, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if key == "bg":
        ax.axhline(1.0, color=INK2, linewidth=1.0, linestyle="--", zorder=1)
    elif ref is not None:
        ax.axhline(ref, color=INK2, linewidth=1.0, linestyle="--", zorder=1)
    for sid, label, color, marker in SERIES:
        xs, ys, es = [], [], []
        for i, lv in enumerate(LEVELS):
            if sid == "dquick":
                if key == "bg":
                    continue
                t1, t3, i3 = T11[lv]
                v, e = {"tau1": t1, "tau3": (t3[0] / 1e3, t3[1] / 1e3), "I3": (i3[0] * 100, i3[1] * 100)}[key]
            else:
                r = by[(lv, sid)]
                if key == "bg":
                    v, e = float(r["BG"]) / float(r["bg_data_mean"]), float(r["dBG"]) / float(r["bg_data_mean"])
                elif key == "I3":
                    v, e = float(r["I3"]) * 100, float(r["dI3"]) * 100
                elif key == "tau3":
                    v, e = float(r["tau3"]), float(r["dtau3"])
                else:
                    v, e = float(r["tau1"]) * 1e3, float(r["dtau1"]) * 1e3
            xs.append(M[lv] + dodge[sid])
            ys.append(v)
            es.append(e)
        if xs:
            ax.errorbar(xs, ys, yerr=es, fmt=marker, color=color, markersize=5.5, elinewidth=1.0,
                        capsize=0, markeredgecolor="white", markeredgewidth=0.8, label=label, zorder=3)
for ax in axs[1]:
    ax.set_xlabel("Total counts in spectrum (millions)")
axs[0, 0].set_ylim(0.6, 1.1)

handles, labels = axs[0, 1].get_legend_handles_labels()
ref = plt.Line2D([], [], color=INK2, linestyle="--", linewidth=1.0)
fig.legend(handles + [ref], labels + ["Generator input (Table 10) / measured level"], loc="upper center",
           ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.90))
fig.savefig(sys.argv[2] + ".png", dpi=200)
fig.savefig(sys.argv[2] + ".pdf")
print("saved", sys.argv[2] + ".png/.pdf")
