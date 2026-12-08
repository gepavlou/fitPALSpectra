"""Reviewer point R2: does dual annealing (DA) reduce sensitivity to starting values?

Bounds rerun: job tuples carry the fit statistic (neyman or poisson); run through run_all.py.

Two fixed spectra are fitted many times with the fitPALSpectra workflow:
  control : the paper's Table 1 spectrum (data/simulated_spectrum_1.txt)
  close   : three closely spaced sample lifetimes 0.11 / 0.19 / 0.35 ns (I = 0.5 / 0.3 / 0.2),
            everything else as in Table 1 (same IRF, source correction, background, counts)
Methods (all followed by / consisting of the bounded TRF refinement that gives the final result):
  nm  : augmented-Lagrangian Nelder-Mead from a random start, then TRF
  trf : TRF alone from the same random start
  da  : augmented-Lagrangian dual annealing (seeded; needs no start), then TRF
Random starts (--starts):
  physics : sample lifetimes log-uniform within [tau_min, tau_max]; sample and source intensities uniform
            on the simplex; IRF and prompt shift from the configuration, background from the spectrum tail
  all     : as 'physics', and in addition IRF FWHM, prompt shift and background uniform within their bounds

Usage:
  python3 -I r2_study.py <fitpalspectra_root> <table1_pals_used.ini> <out.jsonl> --case control|close
         --method nm|trf|da --runs START:STOP [--starts physics|all] [--workers 2]
         [--write-close-spectrum <file>]
"""
import argparse
import contextlib
import io
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

T1 = dict(n_channels=6000, dt=0.0065, peak_channel=3000, fwhm=0.27, shift=-0.01, total=2_000_000,
          background=100.0, s_source=0.5, tau_source=(0.5, 2.5), I_source=(0.95, 0.05), s_sample=0.5)
CLOSE = dict(tau=(0.11, 0.19, 0.35), I=(0.50, 0.30, 0.20))
CLOSE_SEED = 2026
WINDOW = (2980, 3000, 4500)
_ROOT = None


def init_worker(root):
    global _ROOT
    _ROOT = root
    sys.path.insert(0, str(Path(root) / "src"))


def close_counts():
    from pals.model import model_spectrum
    t = T1
    ch = np.arange(1, t["n_channels"] + 1)
    tarr = (ch - t["peak_channel"]) * t["dt"]
    shape, _ = model_spectrum(
        time=tarr, dt=t["dt"], y=np.ones_like(tarr), s_source=t["s_source"],
        I_j_source=np.array(t["I_source"]), lifetime_source=np.array(t["tau_source"]), k_s=2,
        s_sample=t["s_sample"], I_j=np.array(CLOSE["I"]), lifetime=np.array(CLOSE["tau"]), k_0=3,
        T_0=0.0, Delta_p=np.array([t["shift"]]), omega_p=np.array([1.0]),
        s_p=np.array([t["fwhm"]]) / (2.0 * np.sqrt(2.0 * np.log(2.0))), k_g=1, BG=0.0)
    shape = np.asarray(shape, float)
    expected = t["total"] * shape / shape.sum() + t["background"]
    return np.random.default_rng(CLOSE_SEED).poisson(expected)


def load_case(case, ini):
    from pals.config import load_config
    from pals.preprocess import load_spectrum_file
    cfg = load_config(ini)
    if case == "control":
        _, counts, _ = load_spectrum_file(str(Path(_ROOT) / "data" / "simulated_spectrum_1.txt"),
                                          use_header_metadata=True)
    else:
        counts = close_counts()
        cfg["sample"]["k_0"] = "3"
        cfg["sample"]["tau"] = "0.1, 0.2, 0.4"
        cfg["sample"]["intensity"] = "0.34, 0.33, 0.33"
        cfg["sample"]["fit_tau"] = "1, 1, 1"
        cfg["sample"]["fit_intensity"] = "1, 1, 1"
        cfg["bounds"]["tau_min"] = "0.05"
    return cfg, np.asarray(counts)


def run_one(job):
    case, method, run_id, ini, starts, statistic = job
    from pals.fit import build_bounds_from_config, fit_augmented_lagrangian, run_lm_refinement
    from pals.model import compute_constraints, residuals_active, set_statistic
    from pals.parameters import build_params_from_config
    from pals.preprocess import prepare_fit_arrays

    set_statistic(statistic)
    cfg, counts = load_case(case, ini)
    cfg["fit"]["statistic"] = statistic
    start, peak, end = WINDOW
    dt = T1["dt"]
    cfg["background"]["BG"] = f"{counts[end - 200:end].mean():.4f}"
    cfg["fit"]["method"] = "dual_annealing" if method == "da" else "nelder-mead"
    if method == "da":
        cfg["fit"]["seed"] = str(run_id)
    tarr, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=start, peak_channel=peak,
                                        end_channel=end, min_dy=1.0)
    params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
    params = np.asarray(params, float)
    lab = {l: i for i, l in enumerate(labels)}

    start_vals = {}
    if method in ("nm", "trf"):                       # same random start for nm and trf with this id
        rng = np.random.default_rng(1_000_003 * (1 if case == "control" else 2)
                                    + (0 if starts == "physics" else 500_000) + run_id)
        lo, hi = cfg["bounds"].getfloat("tau_min"), cfg["bounds"].getfloat("tau_max")
        taus = np.exp(rng.uniform(np.log(lo), np.log(hi), size=k_0))
        isamp = rng.dirichlet(np.ones(k_0))
        isrc = rng.dirichlet(np.ones(k_s))
        for j in range(k_0):
            params[lab[f"tau_sample_{j + 1}"]] = taus[j]
            params[lab[f"I_sample_{j + 1}"]] = isamp[j]
        for j in range(k_s):
            params[lab[f"I_source_{j + 1}"]] = isrc[j]
        if starts == "all":
            b = cfg["bounds"]
            for name, key in (("FWHM_p_1", "fwhm"), ("Delta_p_1", "Delta"), ("BG", "BG")):
                if ia[lab[name]] == 1:
                    params[lab[name]] = rng.uniform(b.getfloat(f"{key}_min"), b.getfloat(f"{key}_max"))
        start_vals = {l: float(params[i]) for l, i in lab.items() if ia[i] == 1}

    t0 = time.time()
    rec = {"case": case, "method": method, "run_id": run_id, "starts": starts if method != "da" else "none",
           "statistic": statistic}
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            if method == "trf":
                p_c = params
            else:
                p_c, _, _ = fit_augmented_lagrangian(params, ia, tarr, y, dy, n, dt, k_s, k_0, k_g, cfg)
            p, sig, _, _ = run_lm_refinement(p_c, ia, tarr, y, dy, n, dt, k_s, k_0, k_g, cfg)
    except Exception as exc:
        rec.update(ok=False, error=repr(exc), runtime_s=round(time.time() - t0, 1))
        return rec
    res = residuals_active(p[ia == 1], p, ia, tarr, y, dy, n, dt, k_s, k_0, k_g)
    _, bnds = build_bounds_from_config(cfg, k_s, k_0, k_g, ia)
    act = [l for l in labels if ia[lab[l]] == 1]
    at_bound = [l for l, (b_lo, b_hi) in zip(act, bnds)
                if min(abs(p[lab[l]] - b_lo), abs(p[lab[l]] - b_hi)) < 1e-6 * max(1.0, abs(b_lo), abs(b_hi))]
    order = np.argsort([p[lab[f"tau_sample_{j + 1}"]] for j in range(k_0)])
    rec.update(ok=True, chi2=float(np.sum(res ** 2)), dof=int(n - ia.sum()),
               runtime_s=round(time.time() - t0, 1), at_bound=at_bound,
               max_abs_h=float(np.max(np.abs(compute_constraints(p, k_s, k_0, k_g)))),
               tau=[float(p[lab[f"tau_sample_{j + 1}"]]) for j in order],
               I=[float(p[lab[f"I_sample_{j + 1}"]]) for j in order],
               dtau=[float(sig[lab[f"tau_sample_{j + 1}"]]) for j in order],
               dI=[float(sig[lab[f"I_sample_{j + 1}"]]) for j in order],
               I_source=[float(p[lab[f"I_source_{j + 1}"]]) for j in range(k_s)],
               fwhm=float(p[lab["FWHM_p_1"]]), shift=float(p[lab["Delta_p_1"]]), BG=float(p[lab["BG"]]),
               start=start_vals)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("ini")
    ap.add_argument("out")
    ap.add_argument("--case", default="close")
    ap.add_argument("--method", default="nm")
    ap.add_argument("--runs", default="1:11")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--starts", default="physics")
    ap.add_argument("--write-close-spectrum")
    a = ap.parse_args()
    init_worker(a.root)
    if a.write_close_spectrum:
        c = close_counts()
        with open(a.write_close_spectrum, "w", encoding="utf-8") as f:
            f.write(f"simulated_spectrum_close\n{T1['dt']}\n2\n{T1['fwhm']}\n")
            for i in range(0, len(c), 10):
                f.write("\t" + "\t".join(str(v) for v in c[i:i + 10]) + "\t\n")
        print("wrote", a.write_close_spectrum, "total counts", int(c.sum()))
        return
    r0, r1 = (int(x) for x in a.runs.split(":"))
    done = set()
    if Path(a.out).exists():
        for line in open(a.out, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["case"], r["method"], r["run_id"], r.get("starts", "physics")))
    st = a.starts if a.method != "da" else "none"
    jobs = [(a.case, a.method, i, a.ini, a.starts) for i in range(r0, r1) if (a.case, a.method, i, st) not in done]
    print(f"{len(jobs)} runs to do ({a.case}/{a.method}/{st}); {len(done)} records already in file", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=init_worker, initargs=(a.root,)) as pool, open(a.out, "a", encoding="utf-8") as f:
        for i, rec in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), start=1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
