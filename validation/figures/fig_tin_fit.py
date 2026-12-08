"""Fig. 2 of fitPALSpectra_manuscript.tex: Poisson fit of the measured 2.8M tin spectrum (Petschke et al. 2019)
with a two-Gaussian resolution function: spectrum and fit, the fitted resolution function, the residuals, and
their averages over 1 ns. (fig_tin.py makes the three-panel variant without the spectrum.)

    python3 fig_tin_fit.py <fit output directory (curve.json, fit.json)> <output.pdf>
"""
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper_style import CHI2, INK, INK2, POISSON, grid, setup

out_dir, out = Path(sys.argv[1]), sys.argv[2]
curve = json.load(open(out_dir / "curve.json"))
t, y, f = (np.array([row[i] for row in curve["data"]]) for i in range(3))
par = {p["name"]: p for p in json.load(open(out_dir / "fit.json"))["parameters"]}
res = (y - f) / np.sqrt(f)

setup()
fig = plt.figure(figsize=(7.0, 5.8))
outer = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.75], hspace=0.4)
top = outer[0].subgridspec(1, 2, width_ratios=[2.3, 1], wspace=0.28)
bottom = outer[1].subgridspec(2, 1, height_ratios=[0.85, 0.75], hspace=0.32)
ax1, ax2 = fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])
ax3 = fig.add_subplot(bottom[0])
ax4 = fig.add_subplot(bottom[1], sharex=ax3)

# (a) spectrum and fit
ax1.plot(t, y, ".", color="#9a9a9a", markersize=1.3, alpha=0.6, rasterized=True, label="measured")
ax1.plot(t, f, color=POISSON, linewidth=1.3, label="fit (Poisson)")
ax1.axhline(par["BG"]["value"], color=INK2, linewidth=0.8, linestyle=":", label=f"background {par['BG']['value']:.2f}")
ax1.set_yscale("log")
ax1.set_xlim(t.min(), t.max())
ax1.set_ylim(3, 6e4)
ax1.set_xlabel("time (ns)")
ax1.set_ylabel("counts per channel")
ax1.set_title("(a) Spectrum and fit", loc="left")
ax1.legend(loc="upper right", fontsize=7.6, markerscale=5)
grid(ax1)

# (b) fitted resolution function: two Gaussian components and their sum
tt = np.linspace(-0.9, 0.7, 600)
total = np.zeros_like(tt)
styles = [("--", "#4a4a4a"), (":", "#4a4a4a")]
order = sorted((1, 2), key=lambda p: -par[f"omega_p_{p}"]["value"])
for k, p in enumerate(order):
    w, fw, sh = par[f"omega_p_{p}"]["value"], par[f"FWHM_p_{p}"]["value"], par[f"Delta_p_{p}"]["value"]
    s = fw / (2 * math.sqrt(2 * math.log(2)))
    g = w * np.exp(-0.5 * ((tt - sh) / s) ** 2) / (s * math.sqrt(2 * math.pi))
    total += g
    ax2.plot(tt, g, linestyle=styles[k][0], color=styles[k][1], linewidth=1.1,
             label=f"FWHM {1000 * fw:.0f} ps, weight {100 * w:.1f}%")
ax2.plot(tt, total, color=POISSON, linewidth=1.4, label="sum")
ax2.set_xlim(tt.min(), tt.max())
ax2.set_yscale("log")
ax2.set_ylim(total.max() * 1e-3, total.max() * 8)
ax2.set_ylabel(r"density (ns$^{-1}$)")
ax2.set_xlabel("time (ns)")
ax2.set_title("(b) Resolution function", loc="left")
ax2.legend(loc="upper left", fontsize=6.6, handlelength=1.8, borderaxespad=0.1)
grid(ax2)

# (c) residuals per channel, (d) their means over 1 ns
ax3.plot(t, res, ".", color="#9a9a9a", markersize=1.0, alpha=0.5, rasterized=True)
edges = np.arange(math.floor(t.min()), math.ceil(t.max()) + 1, 1.0)
idx = np.digitize(t, edges)
centers, means, errs = [], [], []
for i in range(1, len(edges)):
    m = idx == i
    if m.sum() >= 50:
        centers.append(t[m].mean()); means.append(res[m].mean()); errs.append(1 / math.sqrt(m.sum()))
ax3.axhline(0, color=INK2, linewidth=0.8)
ax3.set_xlim(t.min(), t.max())
ax3.set_ylim(-4.5, 4.5)
ax3.set_ylabel(r"$(y_i-f_i)/\sqrt{f_i}$")
ax3.set_title("(c) Normalized residuals", loc="left")
ax3.tick_params(labelbottom=False)
grid(ax3)
ax4.errorbar(centers, means, yerr=errs, fmt="o", color=CHI2, markersize=3.2, elinewidth=0.9)
ax4.axhline(0, color=INK2, linewidth=0.8)
ax4.set_ylim(-0.75, 0.75)
ax4.set_xlabel("time (ns)")
ax4.set_ylabel("1 ns mean")
ax4.set_title("(d) Normalized residuals averaged over 1 ns", loc="left")
grid(ax4)
fig.savefig(out, dpi=300)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("saved", out)
print("1-ns means after 5 ns:", [(round(c, 1), round(m, 3)) for c, m in zip(centers, means) if c > 5][::3])
