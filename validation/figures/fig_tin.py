"""Fig. 2: diagnostics of the Poisson fit of the measured 2.8M tin spectrum (Petschke et al. 2019) with a
two-Gaussian resolution function: the fitted resolution function, the residuals and their 1 ns averages.
(The fit and its correlation matrix in Fig. 1 are fitPALSpectra's own fit.pdf and correlation_heatmap_active.pdf.)

    python3 fig_tin.py <fit output directory (curve.json, fit.json)> <output.pdf>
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
fig = plt.figure(figsize=(7.0, 4.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.4], height_ratios=[1, 0.9], hspace=0.45, wspace=0.25)
ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
ax4 = fig.add_subplot(gs[1, :])

# (a) fitted resolution function: two Gaussian components and their sum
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
             label=f"{1000 * fw:.0f} ps, {100 * w:.1f}%")
ax2.plot(tt, total, color=POISSON, linewidth=1.4, label="sum")
ax2.set_xlim(tt.min(), tt.max())
ax2.set_yscale("log")
ax2.set_ylim(total.max() * 1e-3, total.max() * 8)
ax2.set_ylabel(r"density (ns$^{-1}$)")
ax2.set_xlabel("time (ns)")
ax2.set_title("(a) Resolution function", loc="left")
ax2.legend(loc="upper left", fontsize=6.6, handlelength=1.8, borderaxespad=0.1)
grid(ax2)

# (b) residuals per channel, (c) their means over 1 ns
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
ax3.set_xlabel("time (ns)")
ax3.set_ylabel(r"$(y_i-f_i)/\sqrt{f_i}$")
ax3.set_title("(b) Normalized residuals", loc="left")
grid(ax3)
ax4.errorbar(centers, means, yerr=errs, fmt="o", color=CHI2, markersize=3.2, elinewidth=0.9)
ax4.axhline(0, color=INK2, linewidth=0.8)
ax4.set_xlim(t.min(), t.max())
ax4.set_ylim(-0.75, 0.75)
ax4.set_xlabel("time (ns)")
ax4.set_ylabel("1 ns mean")
ax4.set_title("(c) Normalized residuals averaged over 1 ns", loc="left")
grid(ax4)
fig.savefig(out, dpi=300)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("saved", out)
print("1-ns means after 5 ns:", [(round(c, 1), round(m, 3)) for c, m in zip(centers, means) if c > 5][::3])
