#!/usr/bin/env python3
"""
LT10 refits of the Table 1 spectrum (reviewer R12): values, LT10's reported uncertainties and how far each
LT10 solution lies from the best fit, against the scatter of 1000 Monte Carlo realisations
(../monte_carlo/mc_final_summary.csv, scenario A) and the published fitPALSpectra and LT10 results.

Usage: python3 compare_table1_refits.py [path to fitPALSpectra]   (needs xlrd)
"""
import csv, sys, warnings
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
sys.path.insert(0, str(root / "src"))
import xlrd
from pals.config import load_config
from pals.preprocess import load_spectrum_file, prepare_fit_arrays
from pals.parameters import build_params_from_config
from pals.model import model_spectrum_from_params

RUNS = {"original (Table 1)": root / "LT10_Results" / "simulated_spectrum_1.xls",
        "refit a (start near truth)": HERE / "table1_refit_a.xls",
        "refit b (start 0.10/0.20 ns)": HERE / "table1_refit_b.xls",
        "refit b, Fit again": HERE / "table1_refit_b_refit.xls"}
# (label, sheet.column, scale to ps or %, Monte Carlo row name)
PARS = [("tau1 (ps)", "sample.t1", 1e3, "τ1 (ps)"), ("tau2 (ps)", "sample.t2", 1e3, "τ2 (ps)"),
        ("sample I2 (%)", "sample.int2", 1.0, "I2 (sample)"), ("source I2 (%)", "source.int2", 1.0, "I2 (source)"),
        ("FWHM (ps)", "prompt.fwhm1", 1e3, "IRF FWHM (ps)"), ("shift (ps)", "prompt.shift1", 1e3, "Prompt shift (ps)"),
        ("background", "ranges.background", 1.0, "Background")]


def read(path):
    v, d = {}, {}
    for sh in xlrd.open_workbook(str(path)).sheets():
        h, r = sh.row_values(1), sh.row_values(2)
        for i, name in enumerate(h):
            if i >= 3 and name != "dev":
                v[f"{sh.name}.{name}"] = r[i]
                if i + 1 < len(h) and h[i + 1] == "dev":
                    d[f"{sh.name}.{name}"] = r[i + 1]
        v["Fit"] = float(r[2])
    return v, d


def main():
    mc = {r["param"]: float(r["sd"]) for r in csv.DictReader(open(HERE.parent / "monte_carlo" / "mc_final_summary.csv"))
          if r["scenario"] == "A" and r["statistic"] == "neyman"}
    mc_scale = {"I2 (sample)": 100.0, "I2 (source)": 100.0}
    cfg = load_config(root / "outputs" / "simulated_spectrum_1_20260606_221015" / "pals_used.ini")
    _, counts, meta = load_spectrum_file(root / "data" / "simulated_spectrum_1.txt", use_header_metadata=True)
    counts = np.asarray(counts, float); dt = float(meta["dt"])
    t, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=2980, peak_channel=3000, end_channel=4500, min_dy=1.0)
    params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
    lab = {l: i for i, l in enumerate(labels)}
    res = {}
    for name, path in RUNS.items():
        v, d = read(path)
        p = np.array(params, float)
        p[lab["s_source"]] = v["source.Contrib."] / 100
        if "s_sample" in lab:
            p[lab["s_sample"]] = 1 - v["source.Contrib."] / 100
        p[lab["I_source_1"]], p[lab["I_source_2"]] = v["source.int1"] / 100, v["source.int2"] / 100
        p[lab["tau_source_1"]], p[lab["tau_source_2"]] = v["source.t1"], v["source.t2"]
        for j in (1, 2):
            p[lab[f"tau_sample_{j}"]], p[lab[f"I_sample_{j}"]] = v[f"sample.t{j}"], v[f"sample.int{j}"] / 100
        p[lab["FWHM_p_1"]] = v["prompt.fwhm1"]
        p[lab["Delta_p_1"]] = v["prompt.shift1"] + (v["ranges.zero"] - 3000) * dt
        p[lab["BG"]] = v["ranges.background"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f, _, _ = model_spectrum_from_params(p, t, y, dt, k_s, k_0, k_g)
        res[name] = (v, d, float(np.sum((y - f) ** 2 / f)))
    best = min(r[2] for r in res.values())
    rows = []
    print(f"{'':28s}" + "".join(f"{k[:26]:>28s}" for k in res) + f"{'MC scatter':>13s}")
    print(f"{'LT10 Fit':28s}" + "".join(f"{r[0]['Fit']:28.4f}" for r in res.values()))
    print(f"{'model-weighted chi2 - best':28s}" + "".join(f"{r[2] - best:28.1f}" for r in res.values()))
    for label, key, scale, mcname in PARS:
        sd = mc[mcname] * mc_scale.get(mcname, 1.0)
        cells = []
        for name, (v, d, _) in res.items():
            val, dev = v[key] * scale, d.get(key, np.nan) * scale
            cells.append(f"{val:9.2f} +- {dev:6.3f} ({dev / sd:4.2f})")
            rows.append({"run": name, "parameter": label, "value": val, "LT10_uncertainty": dev,
                         "MC_scatter": sd, "uncertainty_over_scatter": dev / sd})
        print(f"{label:28s}" + "".join(f"{c:>28s}" for c in cells) + f"{sd:13.3f}")
    print("(in brackets: LT10's reported uncertainty divided by the Monte Carlo scatter; 1 = right)")
    with open(HERE / "table1_refits.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{x:.6g}" if isinstance(x, float) else x) for k, x in r.items()})


if __name__ == "__main__":
    main()
