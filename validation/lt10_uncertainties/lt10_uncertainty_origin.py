#!/usr/bin/env python3
"""
Where could LT10's small FWHM uncertainty come from (reviewer R12)? Curvature matrix of the Table 1 fit in
LT10's own parameters (tau1, tau2, sample I2, source I2, FWHM, shift, background, plus the area),
model-weighted, at LT10's original solution. Compared: the full covariance (the correct uncertainties),
each parameter alone (correlations ignored), and Levenberg-Marquardt damped matrices (J'WJ + lambda*diag)^-1,
against LT10's reported values (original run and refit a) and the scatter of 1000 Monte Carlo realisations.

Usage: python3 lt10_uncertainty_origin.py [path to fitPALSpectra]
"""
import sys, warnings
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
sys.path.insert(0, str(root / "src"))
from pals.preprocess import load_spectrum_file, prepare_fit_arrays
from pals.model import model_spectrum

_, counts, meta = load_spectrum_file(root / "data" / "simulated_spectrum_1.txt", use_header_metadata=True)
counts = np.asarray(counts, float); dt = float(meta["dt"])
t, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=2980, peak_channel=3000, end_channel=4500, min_dy=1.0)
SIG = 2.0 * np.sqrt(2.0 * np.log(2.0))

def model(th):
    tau1, tau2, i2, s2, fwhm, shift, bg, area = th
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shape, N = model_spectrum(time=t, dt=dt, y=np.ones_like(t), s_source=0.5, I_j_source=np.array([1 - s2, s2]),
                                  lifetime_source=np.array([0.5, 2.5]), k_s=2, s_sample=0.5, I_j=np.array([1 - i2, i2]),
                                  lifetime=np.array([tau1, tau2]), k_0=2, T_0=0.0, Delta_p=np.array([shift]),
                                  omega_p=np.array([1.0]), s_p=np.array([fwhm]) / SIG, k_g=1, BG=0.0)
    shape = np.asarray(shape) / N          # raw shape (model_spectrum returned N * shape)
    return bg + area * shape / shape.sum()

# LT10 original Table 1 solution; area from a linear least-squares step
th = np.array([0.15010856, 0.49893282, 0.3988584, 0.05084817, 0.27032239, -0.00989017, 99.6706, 1.0])
s = model(th) - th[6]; th[7] = np.sum((y - th[6]) * s) / np.sum(s * s)
f = model(th); w = 1.0 / f
names = ["tau1 (ps)", "tau2 (ps)", "sample I2 (%)", "source I2 (%)", "FWHM (ps)", "shift (ps)", "background", "area"]
scale = np.array([1e3, 1e3, 100, 100, 1e3, 1e3, 1, 1])
steps = np.array([1e-5, 1e-5, 1e-5, 1e-5, 1e-6, 1e-6, 1e-3, th[7] * 1e-6])
J = np.empty((len(y), len(th)))
for k in range(len(th)):
    a, b = th.copy(), th.copy(); a[k] += steps[k]; b[k] -= steps[k]
    J[:, k] = (model(a) - model(b)) / (2 * steps[k])
H = J.T @ (w[:, None] * J)
chi2 = np.sum(w * (y - f) ** 2); s2 = chi2 / (n - 8)
full = np.sqrt(np.diag(np.linalg.inv(H)) * s2) * scale
alone = np.sqrt(s2 / np.diag(H)) * scale
mc = [3.506, 8.720, 0.966, 0.207, 1.313, 0.779, 0.582, np.nan]
lt_orig = [1.272, 3.290, 0.910, 0.496, 0.058, 0.784, 0.551, np.nan]
lt_a = [0.801, 1.594, 0.552, 0.371, 0.683, 0.726, 0.401, np.nan]
print(f"{'':16s}{'MC scatter':>11s}{'full cov':>10s}{'alone':>9s}" + "".join(f"{'LM lam='+str(l):>13s}" for l in (0.01, 0.1, 1, 10, 100)) + f"{'LT10 orig':>11s}{'LT10 a':>9s}")
damped = {l: np.sqrt(np.diag(np.linalg.inv(H + l * np.diag(np.diag(H)))) * s2) * scale for l in (0.01, 0.1, 1, 10, 100)}
for i, nm in enumerate(names[:7]):
    print(f"{nm:16s}{mc[i]:11.3f}{full[i]:10.3f}{alone[i]:9.3f}" + "".join(f"{damped[l][i]:13.3f}" for l in damped) + f"{lt_orig[i]:11.3f}{lt_a[i]:9.3f}")
C = np.linalg.inv(H); d = np.sqrt(np.diag(C)); R = C / np.outer(d, d)
print("\ncorrelation of FWHM with:", ", ".join(f"{names[j].split()[0]} {R[4, j]:+.2f}" for j in range(8) if j != 4))
print("full/alone ratio:", ", ".join(f"{names[i].split()[0]} {full[i] / alone[i]:.1f}" for i in range(7)))
