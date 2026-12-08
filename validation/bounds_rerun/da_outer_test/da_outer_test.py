"""Dual annealing inside the augmented-Lagrangian loop: log the fit statistic after every outer iteration,
optionally starting each DA run (from the 2nd outer iteration on) at the previous outer iteration's solution.

    python3 da_outer_test.py <bounds_rerun folder> table1|table2 <seed> neyman|poisson plain|x0

Prints one JSON line: final statistic, parameters on a bound, and per outer iteration the augmented objective,
the fit statistic and the penalty weight rho."""
import json, sys, time
import numpy as np
BUNDLE, table, seed, stat, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
sys.path[:0] = [BUNDLE + "/src", BUNDLE]
import table_fits as TF
TF.init_worker(BUNDLE)
import pals.fit as F
from pals.model import residuals_active
from scipy.optimize import dual_annealing as DA0
LOG = []
def wrapped(func, bounds, args=(), **kw):
    p_all, ia = np.asarray(args[0], float), np.asarray(args[1])
    if mode == "x0" and LOG:
        lo, hi = np.asarray(bounds, float).T
        kw["x0"] = np.clip(p_all[ia == 1], lo, hi)
    t0 = time.time()
    res = DA0(func, bounds, args=args, **kw)
    pure = float(np.sum(residuals_active(res.x, p_all, ia, *args[2:10]) ** 2))
    LOG.append({"aug": round(float(res.fun), 2), "stat": round(pure, 2), "rho": float(args[11]), "s": round(time.time() - t0)})
    return res
F.dual_annealing = wrapped
rec = TF.fit_table((table, "da", seed, stat))
print(json.dumps({"table": table, "seed": seed, "stat": stat, "mode": mode, "final": round(rec.get("stat", -1), 2),
                  "at_bound": rec.get("at_bound"), "runtime_s": rec.get("runtime_s"), "outer": LOG}), flush=True)
