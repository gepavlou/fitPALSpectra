#!/usr/bin/env python3
"""
What LT10 reports as "Fit" and why its background rises at low counts (reviewer points R4, R9).

LT10's help file (Reference.chm, "LT10 beta") gives only the residual plotted in its fit window,
D_i = (T_i - E_i)/sqrt(E_i), which has no value for a channel with E_i = 0, and calls the reported
number the "fit variance" (chi2 in the calculation log). This script evaluates candidate statistics
at LT10's own solutions (LT10 Excel exports in LT10_input/; our model, the same window; the
normalization, which LT10 does not export, is set to the value that minimizes each candidate) and
compares them with LT10's Fit value:

  data_weighted_nonempty   sum over E>0 of (T-E)^2/E      / (n_nonempty - p)   (sum of D_i^2)
  model_weighted_nonempty  sum over E>0 of (T-E)^2/T      / (n_nonempty - p)
  model_weighted_all       sum over all of (T-E)^2/T      / (n - p)
  deviance_nonempty        Poisson deviance over E>0      / (n_nonempty - p)
  deviance_all             Poisson deviance over all      / (n - p)

It also compares LT10's background on the simulated spectra (flat background B, taken as the mean of
the last 2000 channels) with B/(1 - exp(-B)), the mean of the non-empty channels, which is what a
model- or Poisson-weighted fit returns for a flat background when the empty channels are left out.

Writes lt10_fit_statistic.csv. Usage: python3 check_lt10_fit_statistic.py [path to fitPALSpectra]
(needs xlrd).
"""
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

WINDOW = (330, 9481)
BG_REGION = (7480, 9480)  # last 2000 channels (0-based slice), as in run_tin_benchmark.py
CANDIDATES = ["data_weighted_nonempty", "model_weighted_nonempty", "model_weighted_all",
              "deviance_nonempty", "deviance_all"]


def read_lt10(path):
    import xlrd
    v = {}
    for sh in xlrd.open_workbook(str(path)).sheets():
        hdr, row = sh.row_values(1), sh.row_values(2)
        for i, h in enumerate(hdr):
            if i >= 3 and h != "dev":
                v[f"{sh.name}.{h}"] = row[i]
        v["Fit"] = float(row[2])
    return v


def statistic(name, T, y):
    pos = y > 0
    if name == "data_weighted_nonempty":
        return np.sum((T[pos] - y[pos]) ** 2 / y[pos])
    if name == "model_weighted_nonempty":
        return np.sum((T[pos] - y[pos]) ** 2 / T[pos])
    if name == "model_weighted_all":
        return np.sum((T - y) ** 2 / T)
    ylogy = np.where(pos, y * np.log(np.where(pos, y, 1.0) / T), 0.0)
    if name == "deviance_nonempty":
        return 2 * np.sum((T - y + ylogy)[pos])
    if name == "deviance_all":
        return 2 * np.sum(T - y + ylogy)
    raise ValueError(name)


def main():
    from scipy.optimize import minimize_scalar
    from pals.config import load_config
    from pals.model import model_spectrum_from_params
    from pals.parameters import build_params_from_config
    from pals.preprocess import load_spectrum_file, prepare_fit_arrays

    rows = []
    for x in sorted((HERE / "LT10_input").glob("Sn_*.xls")):
        kind, level = x.stem.split("_")[1:3]
        v = read_lt10(x)
        cfg = load_config(HERE / ("pals_tin_measured_2gauss.ini" if kind == "exp" else "pals_tin_simulated_1gauss.ini"))
        _, counts, meta = load_spectrum_file(HERE / "LT10_input" / f"Sn_{kind}_{level}.txt", use_header_metadata=True)
        counts = np.asarray(counts, float)
        dt = float(meta["dt"])
        peak = int(np.argmax(counts)) + 1
        t, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=WINDOW[0], peak_channel=peak,
                                         end_channel=WINDOW[1], min_dy=1.0)
        params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
        lab = {l: i for i, l in enumerate(labels)}
        p = np.array(params, float)
        for j in range(3):
            p[lab[f"tau_sample_{j + 1}"]] = v[f"sample.t{j + 1}"]
            p[lab[f"I_sample_{j + 1}"]] = v[f"sample.int{j + 1}"] / 100
        d1 = v["prompt.shift1"] + (v["ranges.zero"] - peak) * dt      # LT10 counts channels from 1
        p[lab["FWHM_p_1"]], p[lab["Delta_p_1"]] = v["prompt.fwhm1"], d1
        if k_g == 2:                                                    # LT10's shift2 is relative to shift1
            p[lab["FWHM_p_2"]], p[lab["Delta_p_2"]] = v["prompt.fwhm2"], d1 + v["prompt.shift2"]
            p[lab["omega_p_2"]] = v["prompt.int2"] / 100
            p[lab["omega_p_1"]] = 1 - v["prompt.int2"] / 100
        B = v["ranges.background"]
        p[lab["BG"]] = B
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f, _, _ = model_spectrum_from_params(p, t, y, dt, k_s, k_0, k_g)
        # independent free parameters, as in LT10: the sample intensities (and the two Gaussian weights)
        # sum to one, so one of each group is not free (11 for the measured, 8 for the simulated spectra)
        npar = int(np.sum(np.asarray(ia))) - 1 - (1 if k_g == 2 else 0)
        npos = int(np.sum(y > 0))
        r = {"file": x.stem, "kind": kind, "level": level, "LT10_Fit": v["Fit"], "channels": n,
             "nonempty_channels": npos, "free_parameters": npar, "LT10_background": B}
        for name in CANDIDATES:
            s = minimize_scalar(lambda a: statistic(name, B + a * (f - B), y), bounds=(0.98, 1.02), method="bounded").x
            dof = (npos if "nonempty" in name else n) - npar
            r[name] = statistic(name, B + s * (f - B), y) / dof
        if kind == "sim":
            tail = float(counts[BG_REGION[0]:BG_REGION[1]].mean())
            r["tail_mean"] = tail
            r["mean_of_nonempty_B/(1-exp(-B))"] = tail / (1 - np.exp(-tail))
        rows.append(r)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / "lt10_fit_statistic.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.5g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})

    print(f"{'LT10 file':36s} {'Fit':>7s} " + " ".join(f"{c[:23]:>23s}" for c in CANDIDATES))
    for r in rows:
        print(f"{r['file']:36s} {r['LT10_Fit']:7.4f} " + " ".join(f"{r[c]:23.4f}" for c in CANDIDATES))
    print("\nlargest |candidate - Fit| over all LT10 fits:")
    for c in CANDIDATES:
        d = np.array([r[c] - r["LT10_Fit"] for r in rows])
        print(f"  {c:26s} {np.max(np.abs(d)):.4f}")
    print("\nsimulated spectra: LT10 background vs flat-background predictions")
    for r in rows:
        if r["kind"] == "sim":
            print(f"  {r['file']:20s} tail mean {r['tail_mean']:.3f}   B/(1-exp(-B)) {r['mean_of_nonempty_B/(1-exp(-B))']:.3f}"
                  f"   LT10 {r['LT10_background']:.3f}")


if __name__ == "__main__":
    main()
