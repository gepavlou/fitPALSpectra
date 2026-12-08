"""Batch fits of the Petschke et al. (2019) tin spectra with fitPALSpectra.

Same pipeline as scripts/run_fit.py: augmented-Lagrangian coarse fit (Nelder-Mead) followed by
the bounded TRF refinement, which provides the uncertainties. Every fit starts from the same
generic values (not the published results). Sample components are sorted by lifetime.

Usage:
  python3 -I batch_fit.py <fitpalspectra_root> <mmc2_dir> <out_csv> [--statistics neyman,poisson]
                          [--workers 2] [--levels 500k,...] [--kinds exp,sim]
"""
import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

DT = 0.005                      # ns per channel (5 ps)
ROI = (330, 9481)               # paper ROI [329:9480] in 0-based labels -> 1-based channels
BG_REGION = (7480, 9480)        # paper background region [7481:9480] (0-based slice of labels)
LEVELS = ["500k", "1000k", "1500k", "2000k", "2500k", "2800k"]

BASE = {
    "general": {"data_file": "unused"},
    "io": {"use_header_metadata": "false"},
    "preprocess": {"dt": str(DT), "fit_start_mode": "manual_channels"},
    "source": {"use_source": "no", "k_s": "0", "tau": "0.385", "intensity": "1.0",
               "fit_tau": "0", "fit_intensity": "0"},
    "sample": {"k_0": "3", "tau": "0.15, 0.5, 2.0", "intensity": "0.6, 0.35, 0.05",
               "fit_tau": "1, 1, 1", "fit_intensity": "1, 1, 1"},
    "mixture": {"s_source": "0.0", "s_sample": "1.0", "fit_s_source": "0", "fit_s_sample": "0"},
    "background": {"BG": "10", "fit_BG": "1"},
    "T0": {"T0": "0.0", "fit_T0": "0"},
    "fit": {"method": "nelder-mead", "use_constraints": "yes", "max_outer": "10", "rho0": "10000.0",
            "maxiter": "4000", "use_lm_refinement": "yes", "lm_max_nfev": "2000", "lm_weight": "1e8"},
    "bounds": {"s_source_min": "0", "s_source_max": "1", "s_sample_min": "0", "s_sample_max": "1",
               "I_source_min": "0", "I_source_max": "1", "I_sample_min": "0", "I_sample_max": "1",
               "tau_source_min": "0.1", "tau_source_max": "5", "tau_min": "0.05", "tau_max": "6",
               "T0_min": "-0.2", "T0_max": "0.2", "Delta_min": "-0.2", "Delta_max": "0.2",
               "omega_min": "0", "omega_max": "1", "fwhm_min": "0.1", "fwhm_max": "0.5",
               "BG_min": "0", "BG_max": "1000"},
}
IRF = {
    "exp": {"k_g": "2", "fwhm": "0.25, 0.40", "shift": "-0.05, -0.05", "omega": "0.7, 0.3",
            "fit_fwhm": "1, 1", "fit_shift": "1, 1", "fit_omega": "1, 1"},
    "sim": {"k_g": "1", "fwhm": "0.25", "shift": "-0.05", "omega": "1.0",
            "fit_fwhm": "1", "fit_shift": "1", "fit_omega": "0"},
}


def load_counts(path):
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        parts = line.split()
        if len(parts) == 2:
            try:
                rows.append((int(parts[0]), int(parts[1])))
            except ValueError:
                pass
    ch = np.array([r[0] for r in rows])
    assert np.all(ch == np.arange(len(ch))), "unexpected channel labels"
    return np.array([r[1] for r in rows], dtype=float)


def run_one(job):
    root, path, kind, level, statistic = job
    sys.path.insert(0, str(Path(root) / "src"))
    import configparser
    from pals.fit import fit_augmented_lagrangian, run_lm_refinement
    from pals.model import compute_constraints, residuals_active, set_statistic
    from pals.parameters import build_params_from_config
    from pals.preprocess import prepare_fit_arrays

    counts = load_counts(path)
    pk = int(np.argmax(counts)) + 1
    bg_data = float(counts[BG_REGION[0]:BG_REGION[1]].mean())

    cfg = configparser.ConfigParser(inline_comment_prefixes=(";", "#"))
    cfg.read_dict(BASE)
    cfg.read_dict({"irf": IRF[kind]})
    cfg["background"]["BG"] = f"{bg_data:.3f}"
    cfg["fit"]["statistic"] = statistic
    set_statistic(statistic)

    t0 = time.time()
    time_arr, y, dy, n = prepare_fit_arrays(counts, dt=DT, start_channel=ROI[0], peak_channel=pk,
                                            end_channel=ROI[1], min_dy=1.0)
    params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
    p_coarse, _, _ = fit_augmented_lagrangian(params, ia, time_arr, y, dy, n, DT, k_s, k_0, k_g, cfg)
    p_opt, sigma, _, _ = run_lm_refinement(p_coarse, ia, time_arr, y, dy, n, DT, k_s, k_0, k_g, cfg)
    res = residuals_active(p_opt[ia == 1], p_opt, ia, time_arr, y, dy, n, DT, k_s, k_0, k_g)
    stat = float(np.sum(res ** 2))
    dof = int(n - np.sum(ia))
    h = compute_constraints(p_opt, k_s, k_0, k_g)

    val = dict(zip(labels, p_opt))
    err = dict(zip(labels, sigma))
    taus = [val[f"tau_sample_{j}"] for j in (1, 2, 3)]
    order = np.argsort(taus)
    out = {"kind": kind, "level": level, "statistic": statistic, "total_counts": int(counts.sum()),
           "peak_channel": pk, "n": n, "stat": stat, "dof": dof, "stat_red": stat / dof,
           "max_abs_constraint": float(np.max(np.abs(h))), "bg_data_mean": bg_data,
           "runtime_s": round(time.time() - t0, 1)}
    for new_j, old_j in enumerate(order, start=1):
        out[f"tau{new_j}"] = val[f"tau_sample_{old_j + 1}"]
        out[f"dtau{new_j}"] = err[f"tau_sample_{old_j + 1}"]
        out[f"I{new_j}"] = val[f"I_sample_{old_j + 1}"]
        out[f"dI{new_j}"] = err[f"I_sample_{old_j + 1}"]
    for p in range(1, k_g + 1):
        for key, lab in (("fwhm", "FWHM_p"), ("w", "omega_p"), ("shift", "Delta_p")):
            out[f"{key}{p}"] = val[f"{lab}_{p}"]
            out[f"d{key}{p}"] = err[f"{lab}_{p}"]
    out["BG"] = val["BG"]
    out["dBG"] = err["BG"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("mmc2")
    ap.add_argument("out_csv")
    ap.add_argument("--statistics", default="neyman,poisson")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--kinds", default="exp,sim")
    ap.add_argument("--bounds", default="default", choices=["default", "wide"],
                    help="wide: tau 0.01-50 ns, FWHM 0.05-1.0 ns, shift +-1 ns, BG 0-10000 (bounds check)")
    a = ap.parse_args()
    if a.bounds == "wide":
        BASE["bounds"].update({"tau_min": "0.01", "tau_max": "50", "T0_min": "-1", "T0_max": "1", "Delta_min": "-1",
                               "Delta_max": "1", "fwhm_min": "0.05", "fwhm_max": "1.0", "BG_max": "10000"})

    jobs = []
    for statistic in a.statistics.split(","):
        for kind in a.kinds.split(","):
            for level in a.levels.split(","):
                fn = (Path(a.mmc2) / "ED1" / f"specExp_{level}.dat" if kind == "exp"
                      else Path(a.mmc2) / "SD1" / f"specSim_{level}_simu.dat")
                jobs.append((a.root, str(fn), kind, level, statistic))

    with Pool(a.workers) as pool:
        results = pool.map(run_one, jobs)

    keys = []
    for r in results:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(a.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(results)
    for r in results:
        print(f"{r['kind']:3s} {r['level']:>5s} {r['statistic']:7s} red={r['stat_red']:.4f} "
              f"tau=({r['tau1']*1e3:.1f},{r['tau2']*1e3:.1f},{r['tau3']*1e3:.0f}) ps "
              f"I=({r['I1']:.4f},{r['I2']:.4f},{r['I3']:.5f}) BG={r['BG']:.3f} (data {r['bg_data_mean']:.3f}) "
              f"|h|={r['max_abs_constraint']:.1e} {r['runtime_s']}s")


if __name__ == "__main__":
    main()
