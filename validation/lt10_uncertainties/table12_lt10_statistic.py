#!/usr/bin/env python3
"""
What LT10's "Fit" is on the Table 1 and Table 2 spectra (reviewer R9). These spectra have no empty
channels (background 100 per channel), so only the weighting matters. LT10's and fitPALSpectra's
published solutions (LT10_Results/*.xls, outputs/*/fit.json) are evaluated in the same model with the
data-weighted chi2 (fitPALSpectra's default), the model-weighted chi2 and the Poisson deviance, each
divided by the degrees of freedom counted as in LT10 (n - 7) and as in fitPALSpectra (n - 9).

Usage: python3 table12_lt10_statistic.py [path to fitPALSpectra]   (needs xlrd)
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
sys.path.insert(0, str(root / "src"))
import xlrd
from scipy.optimize import minimize_scalar
from pals.config import load_config
from pals.preprocess import load_spectrum_file, prepare_fit_arrays
from pals.parameters import build_params_from_config
from pals.model import model_spectrum_from_params

CASES = {"Table 1": ("simulated_spectrum_1", "simulated_spectrum_1_20260606_221015"),
         "Table 2": ("simulated_spectrum_W", "simulated_spectrum_W_20260607_024532")}

def lt10_values(path):
    v = {}
    for sh in xlrd.open_workbook(str(path)).sheets():
        h, r = sh.row_values(1), sh.row_values(2)
        for i, name in enumerate(h):
            if i >= 3 and name != "dev": v[f"{sh.name}.{name}"] = r[i]
        v["Fit"] = float(r[2])
    return v

for case, (spec, outdir) in CASES.items():
    cfg = load_config(root / "outputs" / outdir / "pals_used.ini")
    _, counts, meta = load_spectrum_file(root / "data" / f"{spec}.txt", use_header_metadata=True)
    counts = np.asarray(counts, float); dt = float(meta["dt"])
    t, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=2980, peak_channel=3000, end_channel=4500, min_dy=1.0)
    params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
    lab = {l: i for i, l in enumerate(labels)}
    ours = np.array(params, float)
    for p in json.load(open(root / "outputs" / outdir / "fit.json"))["parameters"]:
        ours[lab[p["name"]]] = p["value"]
    v = lt10_values(root / "LT10_Results" / f"{spec}.xls")
    lt = ours.copy()
    lt[lab["I_source_1"]], lt[lab["I_source_2"]] = v["source.int1"] / 100, v["source.int2"] / 100
    lt[lab["tau_source_1"]], lt[lab["tau_source_2"]] = v["source.t1"], v["source.t2"]
    lt[lab["s_source"]] = v["source.Contrib."] / 100
    if "s_sample" in lab: lt[lab["s_sample"]] = 1 - v["source.Contrib."] / 100
    for j in (1, 2):
        lt[lab[f"tau_sample_{j}"]], lt[lab[f"I_sample_{j}"]] = v[f"sample.t{j}"], v[f"sample.int{j}"] / 100
    lt[lab["FWHM_p_1"]] = v["prompt.fwhm1"]
    lt[lab["Delta_p_1"]] = v["prompt.shift1"] + (v["ranges.zero"] - 3000) * dt
    lt[lab["BG"]] = v["ranges.background"]
    print(f"\n{case} ({spec}): n = {n} channels, empty channels = {int(np.sum(y == 0))}, LT10 Fit = {v['Fit']}")
    for who, p in (("LT10 solution", lt), ("fitPALSpectra solution", ours)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f, N, _ = model_spectrum_from_params(p, t, y, dt, k_s, k_0, k_g)
        B = p[lab["BG"]]
        def stats(a):
            T = B + a * (f - B)
            ney = np.sum(((y - T) / np.maximum(np.sqrt(y), 1.0)) ** 2)
            pea = np.sum((y - T) ** 2 / T)
            dev = 2 * np.sum(T - y + np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / T), 0))
            return ney, pea, dev
        a_pea = minimize_scalar(lambda a: stats(a)[1], bounds=(0.98, 1.02), method="bounded").x
        ney, pea, dev = stats(1.0)
        _, pea_s, _ = stats(a_pea)
        for dof_name, dof in (("n-7 (LT10's free parameters)", n - 7), ("n-9 (fitPALSpectra's count)", n - 9)):
            print(f"  {who:24s} dof {dof_name:30s} data-weighted chi2/dof {ney/dof:.4f}   model-weighted {pea/dof:.4f} "
                  f"(scale refit {pea_s/dof:.4f})   deviance/dof {dev/dof:.4f}")
