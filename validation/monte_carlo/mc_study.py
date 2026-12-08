"""Monte Carlo study of bias and uncertainty coverage for fitPALSpectra (reviewer points R3/R4).

Each realisation: expected spectrum from the repository's own simulation model (identical to
scripts/run_simulation.py), independent Poisson noise (seeded), then the paper's fitting workflow
(augmented-Lagrangian coarse fit + bounded TRF refinement, which gives the uncertainties) using the
archived Table 1 configuration. The same spectrum is fitted with both fit statistics.

Usage:
  python3 -I mc_study.py <fitpalspectra_root> <archived_pals_used.ini> <out.jsonl>
         --scenario A|B --seeds START:STOP [--statistics neyman,poisson] [--workers 2]
  python3 -I mc_study.py <root> <ini> - --verify <spectrum.txt>   (reproduce seed 12345 file)
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# Simulation truth (configs/simulate.ini, Table 1) and the two scenarios
TRUTH = dict(n_channels=6000, dt=0.0065, peak_channel=3000, fwhm=0.27, shift=-0.01,
             s_source=0.5, tau_source=(0.5, 2.5), I_source=(0.95, 0.05),
             s_sample=0.5, tau_sample=(0.15, 0.50), I_sample=(0.60, 0.40))
SCENARIOS = {"A": dict(total_counts=2_000_000, background=100.0),   # as in Table 1
             "B": dict(total_counts=200_000, background=10.0)}     # ten times fewer counts
WINDOW = (2980, 3000, 4500)                                         # start, peak, end (1-based)
_ROOT = None


def expected_spectrum(scen):
    from pals.model import model_spectrum
    t = TRUTH
    ch = np.arange(1, t["n_channels"] + 1)
    time_arr = (ch - t["peak_channel"]) * t["dt"]
    fwhm = np.array([t["fwhm"]])
    shape, _ = model_spectrum(
        time=time_arr, dt=t["dt"], y=np.ones_like(time_arr),
        s_source=t["s_source"], I_j_source=np.array(t["I_source"]), lifetime_source=np.array(t["tau_source"]),
        k_s=2, s_sample=t["s_sample"], I_j=np.array(t["I_sample"]), lifetime=np.array(t["tau_sample"]), k_0=2,
        T_0=0.0, Delta_p=np.array([t["shift"]]), omega_p=np.array([1.0]),
        s_p=fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0))), k_g=1, BG=0.0)
    shape = np.asarray(shape, dtype=float)
    shape /= shape.sum()
    return SCENARIOS[scen]["total_counts"] * shape + SCENARIOS[scen]["background"]


def init_worker(root):
    global _ROOT
    _ROOT = root
    sys.path.insert(0, str(Path(root) / "src"))


def fit_one(args):
    scen, seed, statistic, ini_path = args
    from pals.config import load_config
    from pals.fit import build_bounds_from_config, fit_augmented_lagrangian, run_lm_refinement
    from pals.model import compute_constraints, residuals_active, set_statistic
    from pals.parameters import build_params_from_config
    from pals.preprocess import prepare_fit_arrays

    counts = np.random.default_rng(seed).poisson(expected_spectrum(scen))
    start, peak, end = WINDOW
    t0 = time.time()
    cfg = load_config(ini_path)
    cfg["fit"]["method"] = "nelder-mead"
    cfg["fit"]["statistic"] = statistic
    bg0 = float(counts[end - 200:end].mean())          # data-driven starting background
    cfg["background"]["BG"] = f"{bg0:.4f}"
    set_statistic(statistic)

    tarr, y, dy, n = prepare_fit_arrays(counts, dt=TRUTH["dt"], start_channel=start, peak_channel=peak,
                                        end_channel=end, min_dy=1.0)
    params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
    rec = {"scenario": scen, "seed": seed, "statistic": statistic, "total_counts": int(counts.sum())}
    try:
        p_c, _, _ = fit_augmented_lagrangian(params, ia, tarr, y, dy, n, TRUTH["dt"], k_s, k_0, k_g, cfg)
        p, sig, _, _ = run_lm_refinement(p_c, ia, tarr, y, dy, n, TRUTH["dt"], k_s, k_0, k_g, cfg)
    except Exception as exc:                            # record, never crash the study
        rec.update(ok=False, error=repr(exc), runtime_s=round(time.time() - t0, 2))
        return rec
    res = residuals_active(p[ia == 1], p, ia, tarr, y, dy, n, TRUTH["dt"], k_s, k_0, k_g)
    _, bnds = build_bounds_from_config(cfg, k_s, k_0, k_g, ia)
    pa = p[ia == 1]
    at_bound = [lab for lab, v, (lo, hi) in zip(np.array(labels)[ia == 1], pa, bnds)
                if abs(v - lo) < 1e-6 * max(1, abs(lo)) or abs(v - hi) < 1e-6 * max(1, abs(hi))]
    val, err = dict(zip(labels, p)), dict(zip(labels, sig))
    order = np.argsort([val["tau_sample_1"], val["tau_sample_2"]])   # sort sample components by lifetime
    for new, old in enumerate(order, start=1):
        for k in ("tau_sample", "I_sample"):
            val[f"s_{k}_{new}"], err[f"s_{k}_{new}"] = val[f"{k}_{old + 1}"], err[f"{k}_{old + 1}"]
    keys = ["I_source_1", "I_source_2", "s_I_sample_1", "s_I_sample_2", "s_tau_sample_1", "s_tau_sample_2",
            "Delta_p_1", "FWHM_p_1", "BG"]
    stat = float(np.sum(res ** 2))
    rec.update(ok=True, stat=stat, dof=int(n - ia.sum()), stat_red=stat / int(n - ia.sum()),
               max_abs_h=float(np.max(np.abs(compute_constraints(p, k_s, k_0, k_g)))),
               swapped=bool(order[0] != 0), at_bound=at_bound, runtime_s=round(time.time() - t0, 2),
               **{k: float(val[k]) for k in keys}, **{"d_" + k: float(err[k]) for k in keys})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("ini")
    ap.add_argument("out")
    ap.add_argument("--scenario", default="A")
    ap.add_argument("--seeds", default="1:11")
    ap.add_argument("--statistics", default="neyman,poisson")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--verify")
    a = ap.parse_args()
    init_worker(a.root)

    if a.verify:   # does this harness reproduce scripts/run_simulation.py exactly?
        lines = open(a.verify, encoding="utf-8").read().split("\n")
        stored = np.array([int(x) for l in lines[4:] for x in l.split()])
        mine = np.random.default_rng(12345).poisson(expected_spectrum("A"))
        print("identical to stored spectrum:", bool(np.array_equal(stored, mine)), "| channels", len(stored),
              "| max |diff|", int(np.max(np.abs(stored - mine))))
        return

    s0, s1 = (int(x) for x in a.seeds.split(":"))
    done = set()
    if Path(a.out).exists():
        for line in open(a.out, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["scenario"], r["seed"], r["statistic"]))
    jobs = [(a.scenario, seed, st, a.ini) for seed in range(s0, s1) for st in a.statistics.split(",")
            if (a.scenario, seed, st) not in done]
    print(f"{len(jobs)} fits to run ({len(done)} already done)", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=init_worker, initargs=(a.root,)) as pool, \
            open(a.out, "a", encoding="utf-8") as f:
        for i, rec in enumerate(pool.imap_unordered(fit_one, jobs, chunksize=1), start=1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done, {time.time() - t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
