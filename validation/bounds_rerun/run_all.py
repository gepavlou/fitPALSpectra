#!/usr/bin/env python3
"""
Bounds rerun for the revision (reviewer points R2 and R3). Three studies, all with the generic bounds of
fitPALSpectra 1.0.0 (lifetimes 0.05-10 ns, Gaussian FWHM 0.1-0.5 ns, prompt shift +-0.2 ns) and the
check for parameters that end on a bound:

  opt   : optimizer study (optimizer_study.py). Spectra 'close' (0.11/0.19/0.35 ns) and 'control' (Table 1);
          dual annealing + TRF (100 seeds), Nelder-Mead + TRF and TRF alone (100 random starts each, start
          schemes 'physics' and 'all'); both fit statistics. 2000 fits.
  mc    : Monte Carlo (mc_study.py), scenario A seeds 1-1000 and scenario B seeds 200001-201000, both
          statistics, Nelder-Mead + TRF. 4000 fits.
  table : Tables 1 and 2 (table_fits.py), dual annealing + TRF with seeds 1-20 and Nelder-Mead + TRF, both
          statistics. 84 fits.

Results are appended to results/<study>.jsonl; a stopped run continues where it left off.

  python3 run_all.py --test        # six fits to check the setup (about 2 minutes), into results_test/
  python3 run_all.py               # everything; --workers N (default: number of CPUs minus 8)
  python3 run_all.py --summary     # how many fits are finished
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import platform
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE))
STATS = ("neyman", "poisson")
T1_INI = str(HERE / "configs" / "table1_generic.ini")


def opt_tasks():
    out = []
    for st in STATS:
        for case in ("close", "control"):
            out += [("opt", (case, "da", r, T1_INI, "physics", st)) for r in range(1, 101)]
            for method in ("nm", "trf"):
                for starts in ("physics", "all"):
                    out += [("opt", (case, method, r, T1_INI, starts, st)) for r in range(1, 101)]
    return out


def mc_tasks():
    out = []
    for st in STATS:
        out += [("mc", ("A", s, st, T1_INI)) for s in range(1, 1001)]
        out += [("mc", ("B", s, st, T1_INI)) for s in range(200001, 201001)]
    return out


def table_tasks():
    out = []
    for st in STATS:
        for table in ("table1", "table2"):
            out += [("table", (table, "da", s, st)) for s in range(1, 21)]
            out.append(("table", (table, "nm", 0, st)))
    return out


def key_of_task(task):
    kind, job = task
    if kind == "opt":
        case, method, run_id, _, starts, st = job
        return ("opt", case, method, run_id, starts if method != "da" else "none", st)
    if kind == "mc":
        scen, seed, st, _ = job
        return ("mc", scen, seed, st)
    table, method, seed, st = job
    return ("table", table, method, seed, st)


def key_of_record(kind, r):
    if kind == "opt":
        return ("opt", r["case"], r["method"], r["run_id"], r["starts"], r["statistic"])
    if kind == "mc":
        return ("mc", r["scenario"], r["seed"], r["statistic"])
    return ("table", r["table"], r["method"], r["seed"], r["statistic"])


def expected_cost(task):
    """Rough single-core seconds, so the longest fits start first."""
    kind, job = task
    if (kind == "opt" and job[1] == "da") or (kind == "table" and job[1] == "da"):
        return 100.0
    if kind == "opt" and job[1] == "nm":
        return 8.0
    if kind == "mc":
        return 3.0
    return 1.0


def init_worker(niceness):
    try:
        os.nice(niceness)
    except (AttributeError, OSError):
        pass
    import mc_study
    import optimizer_study
    import table_fits
    for m in (mc_study, optimizer_study, table_fits):
        m.init_worker(str(HERE))


def run_task(task):
    import contextlib
    import io
    kind, job = task
    with contextlib.redirect_stdout(io.StringIO()):      # keep the optimizers' progress output out of the log
        if kind == "opt":
            import optimizer_study as m
            return kind, m.run_one(job)
        if kind == "mc":
            import mc_study as m
            return kind, m.fit_one(job)
        import table_fits as m
        return kind, m.fit_table(job)


def load_done(res_dir):
    done = set()
    for kind in ("opt", "mc", "table"):
        f = res_dir / f"{kind}.jsonl"
        if f.exists():
            for line in f.open(encoding="utf-8"):
                if line.strip():
                    done.add(key_of_record(kind, json.loads(line)))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 8))
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()

    res_dir = HERE / ("results_test" if a.test else "results")
    res_dir.mkdir(exist_ok=True)
    if a.test:
        tasks = [("opt", ("close", "trf", 1, T1_INI, "physics", "neyman")),
                 ("opt", ("control", "nm", 1, T1_INI, "physics", "poisson")),
                 ("mc", ("A", 1, "neyman", T1_INI)), ("mc", ("B", 200001, "poisson", T1_INI)),
                 ("table", ("table1", "nm", 0, "neyman")), ("table", ("table2", "da", 1, "poisson"))]
    else:
        tasks = opt_tasks() + mc_tasks() + table_tasks()
    done = load_done(res_dir)
    if a.summary:
        n_all = {k: sum(t[0] == k for t in tasks) for k in ("opt", "mc", "table")}
        n_done = {k: sum(d[0] == k for d in done) for k in ("opt", "mc", "table")}
        for k in n_all:
            print(f"{k:6s} {n_done[k]:5d} / {n_all[k]} finished")
        return
    todo = sorted((t for t in tasks if key_of_task(t) not in done), key=expected_cost, reverse=True)
    import numpy
    import scipy
    info = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
            "cpus": os.cpu_count(), "workers": a.workers, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "to_do": len(todo), "already_done": len(done)}
    (res_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{len(todo)} fits to do, {len(done)} already in {res_dir.name}/; {a.workers} workers; "
          f"Python {info['python']}, NumPy {info['numpy']}, SciPy {info['scipy']}", flush=True)
    t0 = time.time()
    files = {k: (res_dir / f"{k}.jsonl").open("a", encoding="utf-8") for k in ("opt", "mc", "table")}
    try:
        with get_context("fork").Pool(a.workers, initializer=init_worker, initargs=(a.nice,)) as pool:
            for i, (kind, rec) in enumerate(pool.imap_unordered(run_task, todo, chunksize=1), start=1):
                files[kind].write(json.dumps(rec) + "\n")
                files[kind].flush()
                if a.test:
                    stat = rec.get("stat", rec.get("chi2"))
                    print(f"  {kind}: ok={rec.get('ok')} stat={stat} at_bound={rec.get('at_bound')} "
                          f"{rec.get('runtime_s')} s", flush=True)
                elif i % 50 == 0 or i == len(todo):
                    print(f"{i}/{len(todo)} done, {time.time() - t0:.0f} s", flush=True)
    finally:
        for f in files.values():
            f.close()
    info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (res_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
