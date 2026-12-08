"""Analyse the R2 optimizer comparison.

Usage: python3 -I r2_analyze.py <r2_results.jsonl> <out_prefix>
A run 'reaches the global minimum' if its final chi2 is within DCHI2_OK of the lowest chi2 found
by any run on that spectrum. Writes <out_prefix>_summary.csv and prints markdown tables.
"""
import csv
import json
import math
import sys
from collections import defaultdict

import numpy as np

DCHI2_OK = 0.1
TRUTH = {"close": {"tau": [110, 190, 350], "I": [0.50, 0.30, 0.20]},
         "control": {"tau": [150, 500], "I": [0.60, 0.40]}}
LABEL = {("trf", "physics"): "TRF only, random lifetimes/intensities",
         ("trf", "all"): "TRF only, all parameters random",
         ("nm", "physics"): "Nelder–Mead + TRF, random lifetimes/intensities",
         ("nm", "all"): "Nelder–Mead + TRF, all parameters random",
         ("da", "none"): "Dual annealing + TRF (seeded)"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


recs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
by_case = defaultdict(list)
for r in recs:
    by_case[r["case"]].append(r)

rows = []
for case in ("close", "control"):
    rs = by_case.get(case, [])
    ok = [r for r in rs if r.get("ok")]
    if not ok:
        continue
    best = min(ok, key=lambda r: r["chi2"])
    chi_min = best["chi2"]
    print(f"\n### {case}: lowest chi2 = {chi_min:.4f} (dof {best['dof']}); best-fit lifetimes "
          + ", ".join(f"{t*1e3:.1f} ± {dt*1e3:.1f}" for t, dt in zip(best['tau'], best['dtau']))
          + " ps; intensities " + ", ".join(f"{i:.3f} ± {di:.3f}" for i, di in zip(best['I'], best['dI']))
          + f"; truth {TRUTH[case]['tau']} ps / {TRUTH[case]['I']}")
    groups = defaultdict(list)
    for r in rs:
        groups[(r["method"], r.get("starts", "physics") if r["method"] != "da" else "none")].append(r)
    print("| Method | Runs | Failed to run | Reached minimum (Δχ² ≤ 0.1) | 95% CI | Median time per run |")
    print("|---|---|---|---|---|---|")
    for key in [("trf", "physics"), ("trf", "all"), ("nm", "physics"), ("nm", "all"), ("da", "none")]:
        g = groups.get(key, [])
        if not g:
            continue
        good = [r for r in g if r.get("ok")]
        reached = [r for r in good if r["chi2"] - chi_min <= DCHI2_OK]
        lo, hi = wilson(len(reached), len(g))
        med_t = float(np.median([r["runtime_s"] for r in good])) if good else float("nan")
        misses = sorted((r for r in good if r["chi2"] - chi_min > DCHI2_OK), key=lambda r: r["chi2"])
        rows.append({"case": case, "method": key[0], "starts": key[1], "label": LABEL[key], "runs": len(g),
                     "errors": len(g) - len(good), "reached": len(reached), "rate": len(reached) / len(g),
                     "ci_lo": lo, "ci_hi": hi, "median_runtime_s": med_t,
                     "max_dchi2": max((r["chi2"] - chi_min for r in good), default=0.0),
                     "chi2_min": chi_min})
        print(f"| {LABEL[key]} | {len(g)} | {len(g) - len(good)} | {len(reached)} ({100*len(reached)/len(g):.0f}%) "
              f"| {100*lo:.0f}–{100*hi:.0f}% | {med_t:.1f} s |")
        for r in misses[:8]:
            print(f"    miss: run {r['run_id']}: Δχ² = {r['chi2'] - chi_min:.3f}, lifetimes "
                  f"{[round(t*1e3, 1) for t in r['tau']]} ps, intensities {[round(i, 3) for i in r['I']]}, "
                  f"at bound {r['at_bound']}")
        if len(misses) > 8:
            print(f"    ... {len(misses) - 8} more")

with open(sys.argv[2] + "_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nwrote", sys.argv[2] + "_summary.csv")
