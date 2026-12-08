"""60Co prompt curve of Petschke et al., Data in Brief 22 (2019) 16-29 (mmc2/ED1/specExp_co60.dat): FWHM, and
fits with one and with two Gaussians. Section 5 of the paper compares its FWHM with that of the resolution
function fitted to the measured tin spectra.

    python3 -I co60_prompt_check.py <mmc2/ED1/specExp_co60.dat> [fit.json of a two-Gaussian tin fit]
"""
import json
import math
import sys
import numpy as np
from scipy.optimize import least_squares

co = np.loadtxt(sys.argv[1], comments="#", skiprows=5)
y = co[:, 1] if co.ndim == 2 else co
n = np.arange(len(y))
dt = 0.005
pk = int(np.argmax(y))
bg = np.median(np.r_[y[:200], y[-2000:]])
print("total", y.sum(), "peak channel", pk, "peak counts", y[pk], "background", bg)
yy = y - bg
half = yy[pk] / 2
l = pk
while yy[l] > half: l -= 1
r = pk
while yy[r] > half: r += 1
fl = l + (half - yy[l]) / (yy[l + 1] - yy[l])
fr = r - 1 + (yy[r - 1] - half) / (yy[r - 1] - yy[r])
print(f"FWHM from data (linear interpolation) {1000 * (fr - fl) * dt:.1f} ps")
win = slice(pk - 150, pk + 150)
t = (n[win] - pk) * dt
d = y[win]

def model(p, k):
    out = np.full_like(t, p[-1])
    for j in range(k):
        A, mu, fw = p[3 * j:3 * j + 3]
        s = fw / (2 * math.sqrt(2 * math.log(2)))
        out += A * np.exp(-0.5 * ((t - mu) / s) ** 2)
    return out

for k, p0 in ((1, [y[pk], 0, 0.2, bg]), (2, [0.9 * y[pk], 0, 0.2, 0.1 * y[pk], 0, 0.35, bg])):
    res = least_squares(lambda p: (model(p, k) - d) / np.sqrt(np.maximum(model(p, k), 1)), p0)
    chi2 = np.sum(res.fun ** 2); dof = len(d) - len(p0)
    p = res.x
    areas = [p[3 * j] * p[3 * j + 2] for j in range(k)]
    print(f"{k} Gaussian(s): chi2/dof = {chi2 / dof:.3f}; " + ", ".join(
        f"FWHM {1000 * p[3 * j + 2]:.1f} ps, shift {1000 * p[3 * j + 1]:+.1f} ps, weight {100 * areas[j] / sum(areas):.1f}%" for j in range(k)))

if len(sys.argv) > 2:
    par = {p["name"]: p["value"] for p in json.load(open(sys.argv[2], encoding="utf-8"))["parameters"]}
    tt = np.linspace(-1.5, 1.5, 30001)
    tot = np.zeros_like(tt)
    for p in (1, 2):
        w, fw, sh = par[f"omega_p_{p}"], par[f"FWHM_p_{p}"], par[f"Delta_p_{p}"]
        s = fw / (2 * math.sqrt(2 * math.log(2)))
        tot += w * np.exp(-0.5 * ((tt - sh) / s) ** 2) / s
    above = tt[tot >= tot.max() / 2]
    print(f"fitted resolution function: FWHM of the sum of its Gaussians {1000 * (above[-1] - above[0]):.1f} ps")
