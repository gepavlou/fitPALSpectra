#!/usr/bin/env python3
"""
Start-value test on the tin spectra of Petschke et al., Data in Brief 22 (2019) 16-29
(reviewer point R2: does dual annealing reduce the sensitivity to starting values?).

Every spectrum (6 measured, 6 simulated) is fitted many times with the fitPALSpectra
workflow, with both fit statistics (chi2 = "neyman", Poisson likelihood = "poisson"):

  trf : bounded TRF least squares alone, from a random start
  nm  : augmented-Lagrangian Nelder-Mead from the same random start, then TRF
  da  : augmented-Lagrangian dual annealing (seeded, needs no start), then TRF

Random starts (the same start is used for trf and nm and for both statistics):
  physics : sample lifetimes log-uniform within the lifetime bounds, intensities uniform on the
            simplex; resolution function as in the configuration, background from the spectrum tail
  all     : as 'physics', and in addition every Gaussian FWHM and shift uniform within their
            bounds, the Gaussian weights uniform on the simplex and the background uniform between
            0 and 10 times the tail value (in the earlier Table 1 test the background bounds,
            0-1000, were 10 times the background)

The upper lifetime bound is raised to 10 ns (--tau-max) so that solutions with a long third
lifetime, like LT10's 7.2 ns at 500k, can be found. Fit window: channels 330-9481 counted from 1
(the published ROI 329-9480 counted from 0); time zero at the maximum of each spectrum.

Every fit is appended to the results file as soon as it finishes, so the run can be stopped and
started again at any time: fits already in the file are skipped.

Usage (see README.md):
  python run_start_value_test.py --test                 # quick check, about a minute
  python run_start_value_test.py --workers 120          # full run
  python run_start_value_test.py --summary              # success rates from the results file
"""
from __future__ import annotations

import os

# One thread per fit: the parallelism comes from running many fits at once.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import platform
import statistics as stats
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the bundled copy of the fitPALSpectra library (pals/)

LEVELS = ["500k", "1000k", "1500k", "2000k", "2500k", "2800k"]
SPECTRA = [f"Sn_exp_{lv}" for lv in LEVELS] + [f"Sn_sim_{lv}" for lv in LEVELS]
CONFIGS = {"exp": "pals_tin_measured_2gauss.ini", "sim": "pals_tin_simulated_1gauss.ini"}
STATISTICS = ["neyman", "poisson"]
WINDOW = (330, 9481)          # first and last channel, counted from 1
SUCCESS_DELTA = 0.1           # a fit "finds the minimum" if its objective is within this of the best

_SETTINGS = {}


def init_worker(niceness: int, tau_max: float) -> None:
    _SETTINGS["tau_max"] = tau_max
    if niceness and hasattr(os, "nice"):
        try:
            os.nice(niceness)
        except OSError:
            pass


def load_problem(spectrum: str, statistic: str, method: str, tau_max: float):
    from pals.config import load_config
    from pals.preprocess import load_spectrum_file

    kind = spectrum.split("_")[1]
    cfg = load_config(HERE / "configs" / CONFIGS[kind])
    _, counts, meta = load_spectrum_file(HERE / "spectra" / f"{spectrum}.txt", use_header_metadata=True)
    counts = np.asarray(counts)
    start, end = WINDOW
    peak = int(np.argmax(counts)) + 1
    cfg["bounds"]["tau_max"] = f"{tau_max}"
    cfg["fit"]["statistic"] = statistic
    cfg["fit"]["method"] = "dual_annealing" if method == "da" else "nelder-mead"
    tail = float(counts[end - 200:end].mean())
    cfg["background"]["BG"] = f"{tail:.4f}"
    return cfg, counts, float(meta["dt"]), (start, peak, end), tail


def random_start(params, ia, labels, cfg, k_0, k_g, tail, seed: int, scheme: str):
    rng = np.random.default_rng(seed)
    lab = {l: i for i, l in enumerate(labels)}
    b = cfg["bounds"]
    p = np.array(params, dtype=float)
    lo, hi = b.getfloat("tau_min"), b.getfloat("tau_max")
    taus = np.exp(rng.uniform(np.log(lo), np.log(hi), size=k_0))
    isamp = rng.dirichlet(np.ones(k_0))
    for j in range(k_0):
        p[lab[f"tau_sample_{j + 1}"]] = taus[j]
        p[lab[f"I_sample_{j + 1}"]] = isamp[j]
    if scheme == "all":
        for j in range(1, k_g + 1):
            for name, key in ((f"FWHM_p_{j}", "fwhm"), (f"Delta_p_{j}", "Delta")):
                if ia[lab[name]] == 1:
                    p[lab[name]] = rng.uniform(b.getfloat(f"{key}_min"), b.getfloat(f"{key}_max"))
        if k_g > 1 and all(ia[lab[f"omega_p_{j}"]] == 1 for j in range(1, k_g + 1)):
            w = rng.dirichlet(np.ones(k_g))
            for j in range(k_g):
                p[lab[f"omega_p_{j + 1}"]] = w[j]
        if ia[lab["BG"]] == 1:
            p[lab["BG"]] = rng.uniform(0.0, 10.0 * tail)
    return p


def run_one(task):
    spectrum, statistic, method, scheme, run_id = task
    from pals.fit import build_bounds_from_config, fit_augmented_lagrangian, run_lm_refinement
    from pals.model import compute_constraints, residuals_active, set_statistic
    from pals.parameters import build_params_from_config
    from pals.preprocess import prepare_fit_arrays

    tau_max = _SETTINGS.get("tau_max", 10.0)
    rec = {"spectrum": spectrum, "statistic": statistic, "method": method,
           "starts": scheme, "run_id": run_id}
    t0 = time.time()
    try:
        set_statistic(statistic)
        cfg, counts, dt, (start, peak, end), tail = load_problem(spectrum, statistic, method, tau_max)
        if method == "da":
            cfg["fit"]["seed"] = str(run_id)
        tarr, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=start, peak_channel=peak,
                                            end_channel=end, min_dy=1.0)
        params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
        ia = np.asarray(ia)
        params = np.asarray(params, dtype=float)
        lab = {l: i for i, l in enumerate(labels)}
        start_vals = {}
        if method in ("trf", "nm"):
            seed = 1_000_003 * (SPECTRA.index(spectrum) + 1) + (0 if scheme == "physics" else 500_000) + run_id
            params = random_start(params, ia, labels, cfg, k_0, k_g, tail, seed, scheme)
            start_vals = {l: float(params[i]) for l, i in lab.items() if ia[i] == 1}
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            if method == "trf":
                p_c = params
            else:
                p_c, _, _ = fit_augmented_lagrangian(params, ia, tarr, y, dy, n, dt, k_s, k_0, k_g, cfg)
            p, sig, _, _ = run_lm_refinement(p_c, ia, tarr, y, dy, n, dt, k_s, k_0, k_g, cfg)
        res = residuals_active(p[ia == 1], p, ia, tarr, y, dy, n, dt, k_s, k_0, k_g)
        _, bnds = build_bounds_from_config(cfg, k_s, k_0, k_g, ia)
        act = [l for l in labels if ia[lab[l]] == 1]
        at_bound = [l for l, (b_lo, b_hi) in zip(act, bnds)
                    if min(abs(p[lab[l]] - b_lo), abs(p[lab[l]] - b_hi)) < 1e-6 * max(1.0, abs(b_lo), abs(b_hi))]
        order = np.argsort([p[lab[f"tau_sample_{j + 1}"]] for j in range(k_0)])
        g = range(1, k_g + 1)
        rec.update(
            ok=True, stat=float(np.sum(res ** 2)), n=int(n), dof=int(n - ia.sum()),
            peak_channel=peak, runtime_s=round(time.time() - t0, 1), at_bound=at_bound,
            max_abs_h=float(np.max(np.abs(compute_constraints(p, k_s, k_0, k_g)))),
            tau=[float(p[lab[f"tau_sample_{j + 1}"]]) for j in order],
            I=[float(p[lab[f"I_sample_{j + 1}"]]) for j in order],
            dtau=[float(sig[lab[f"tau_sample_{j + 1}"]]) for j in order],
            dI=[float(sig[lab[f"I_sample_{j + 1}"]]) for j in order],
            fwhm=[float(p[lab[f"FWHM_p_{j}"]]) for j in g],
            omega=[float(p[lab[f"omega_p_{j}"]]) for j in g],
            shift=[float(p[lab[f"Delta_p_{j}"]]) for j in g],
            BG=float(p[lab["BG"]]), dBG=float(sig[lab["BG"]]), start=start_vals,
        )
    except Exception as exc:  # a failed fit is a result too
        rec.update(ok=False, error=repr(exc), runtime_s=round(time.time() - t0, 1))
    return rec


def all_tasks(n_local: int, n_da: int, spectra=None, statistics=None):
    spectra = spectra or SPECTRA
    statistics = statistics or STATISTICS
    combos = [(s, st) for s in spectra for st in statistics]
    tasks = []
    # Longest fits first (dual annealing), interleaved over the spectra, so that no long fit
    # is left running alone at the end.
    for run_id in range(1, n_da + 1):
        tasks += [(s, st, "da", "none", run_id) for s, st in combos]
    for method in ("nm", "trf"):
        for run_id in range(1, n_local + 1):
            for scheme in ("physics", "all"):
                tasks += [(s, st, method, scheme, run_id) for s, st in combos]
    return tasks


def key(r):
    return (r["spectrum"], r["statistic"], r["method"], r["starts"], r["run_id"])


def read_results(path: Path):
    out = []
    if path.exists():
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut off by an interruption; that fit is simply run again
    return out


def software_info(workers: int):
    import scipy
    import pals
    return {"fitPALSpectra": getattr(pals, "__version__", "?"), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "workers": workers}


def summary(path: Path) -> None:
    recs = [r for r in read_results(path) if r.get("ok")]
    failed = sum(1 for r in read_results(path) if not r.get("ok"))
    if not recs:
        print("No successful fits in", path)
        return
    best = {}
    for r in recs:
        k = (r["spectrum"], r["statistic"])
        best[k] = min(best.get(k, np.inf), r["stat"])
    print(f"{len(recs)} successful fits, {failed} failed, in {path.name}")
    print("found = objective within 0.1 of the best value found for that spectrum and statistic;"
          " tau3>6 = fits whose longest lifetime is above 6 ns")
    header = f"{'spectrum':13s} {'statistic':9s} {'best':>11s}  " + "  ".join(
        f"{m:>16s}" for m in ("trf/physics", "trf/all", "nm/physics", "nm/all", "da")) + "   tau3>6"
    print(header)
    for s in SPECTRA:
        for st in STATISTICS:
            group = [r for r in recs if r["spectrum"] == s and r["statistic"] == st]
            if not group:
                continue
            b = best[(s, st)]
            cells = []
            for m, sc in (("trf", "physics"), ("trf", "all"), ("nm", "physics"), ("nm", "all"), ("da", "none")):
                g = [r for r in group if r["method"] == m and r["starts"] == sc]
                if g:
                    ok = sum(r["stat"] <= b + SUCCESS_DELTA for r in g)
                    t = stats.median(r["runtime_s"] for r in g)
                    cells.append(f"{ok:>3d}/{len(g):<3d}({t:>5.0f} s)")
                else:
                    cells.append(f"{'-':>16s}")
            long3 = sum(r["tau"][-1] > 6.0 for r in group)
            print(f"{s:13s} {st:9s} {b:11.3f}  " + "  ".join(cells) + f"   {long3:>4d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 8),
                    help="fits running at the same time (default: number of threads minus 8)")
    ap.add_argument("--n-local", type=int, default=50,
                    help="random starts per start scheme for trf and nm (default 50, i.e. 100 per method)")
    ap.add_argument("--n-da", type=int, default=20, help="dual-annealing seeds (default 20)")
    ap.add_argument("--tau-max", type=float, default=10.0, help="upper lifetime bound in ns (default 10)")
    ap.add_argument("--nice", type=int, default=10, help="lower the priority of the fits (default 10)")
    ap.add_argument("--out", default=str(HERE / "start_value_results.jsonl"), help="results file")
    ap.add_argument("--test", action="store_true", help="a few quick fits to check the setup")
    ap.add_argument("--summary", action="store_true", help="print success rates from the results file")
    a = ap.parse_args()

    out = Path(a.out)
    if a.summary:
        summary(out)
        return

    ctx = mp.get_context("fork") if sys.platform.startswith("linux") else mp.get_context()
    if a.test:
        out = HERE / "test_results.jsonl"
        if out.exists():
            out.unlink()
        tasks = [("Sn_exp_500k", st, m, "physics", i) for st in STATISTICS for m in ("trf", "nm") for i in (1, 2)]
        workers = min(a.workers, len(tasks))
    else:
        tasks = all_tasks(a.n_local, a.n_da)
        workers = a.workers

    done = {key(r) for r in read_results(out)}
    todo = [t for t in tasks if t not in done]
    info = software_info(workers)
    print(json.dumps(info), flush=True)
    if not a.test:
        (HERE / "start_value_run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{len(tasks)} fits in total, {len(tasks) - len(todo)} already done, {len(todo)} to run "
          f"with {workers} at a time", flush=True)
    if not todo:
        summary(out)
        return

    t0 = time.time()
    times = {"trf": [], "nm": [], "da": []}
    remaining = {"trf": 0, "nm": 0, "da": 0}
    for t in todo:
        remaining[t[2]] += 1
    pool = ctx.Pool(workers, initializer=init_worker, initargs=(a.nice, a.tau_max))
    try:
        with open(out, "a", encoding="utf-8") as f:
            for i, rec in enumerate(pool.imap_unordered(run_one, todo, chunksize=1), start=1):
                f.write(json.dumps(rec) + "\n")
                f.flush()
                times[rec["method"]].append(rec["runtime_s"])
                remaining[rec["method"]] -= 1
                if a.test or i % 20 == 0 or i == len(todo):
                    med = {m: (stats.median(v) if v else None) for m, v in times.items()}
                    # Remaining time: fits left times their median time, shared over the workers.
                    # Dual annealing is guessed as 20 Nelder-Mead fits until its first fits finish.
                    guess = {"trf": med["trf"] or 5.0, "nm": med["nm"] or 40.0}
                    guess["da"] = med["da"] or 20 * guess["nm"]
                    left = sum(remaining[m] * guess[m] for m in remaining) / workers
                    msg = (f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} fits done, "
                           f"{(time.time() - t0) / 60:.0f} min so far; median time per fit: "
                           + ", ".join(f"{m} {v:.0f} s" for m, v in med.items() if v is not None)
                           + f"; about {left / 60:.0f} min left")
                    if not rec.get("ok"):
                        msg += f"  (last fit failed: {rec.get('error', '')[:80]})"
                    print(msg, flush=True)
    except KeyboardInterrupt:
        print("Stopped. Everything finished so far is saved; run the same command to continue.", flush=True)
        pool.terminate()
        raise SystemExit(1)
    pool.close()
    pool.join()

    if a.test:
        print("\nTest fits (Sn_exp_500k):")
        for r in read_results(out):
            line = f"  {r['statistic']:8s} {r['method']:4s} start {r['run_id']}: "
            line += (f"objective {r['stat']:.2f}, lifetimes " + " / ".join(f"{t:.3f}" for t in r["tau"]) +
                     f" ns, {r['runtime_s']:.0f} s") if r.get("ok") else f"FAILED {r.get('error')}"
            print(line)
        n_trf = n_nm = len(all_tasks(a.n_local, 0)) // 2
        n_da = len(all_tasks(0, a.n_da))
        t_trf = stats.median(times["trf"]) if times["trf"] else 5.0
        t_nm = stats.median(times["nm"]) if times["nm"] else 40.0
        est = (n_trf * t_trf + n_nm * t_nm + n_da * 20 * t_nm) / max(1, a.workers)
        print(f"\nThe setup works. Estimated time of the full run with {a.workers} fits at a time: about "
              f"{est / 3600:.1f} h (dual annealing guessed as 20 Nelder-Mead fits; with more fits than "
              f"physical cores each fit runs slower, so treat this as a lower limit).")
    else:
        print(f"\nFinished in {(time.time() - t0) / 60:.0f} min.\n")
        summary(out)


if __name__ == "__main__":
    main()
