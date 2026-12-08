#!/usr/bin/env python3
"""
Summarise the start-value test (run_start_value_test.py).

Writes start_value_summary.csv (one row per spectrum, statistic, method and start scheme) and
start_value_misses.csv (every fit whose objective is more than 0.1 above the best one found for
that spectrum and statistic), and prints the totals per method.

Usage: python3 analyze_start_value_test.py [start_value_results.jsonl]
"""
import csv
import json
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

DELTA = 0.1
HERE = Path(__file__).resolve().parent
path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "start_value_results.jsonl"
recs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
ok = [r for r in recs if r.get("ok")]

best = {}
for r in ok:
    k = (r["spectrum"], r["statistic"])
    best[k] = min(best.get(k, float("inf")), r["stat"])

groups = defaultdict(list)
for r in ok:
    groups[(r["spectrum"], r["statistic"], r["method"], r["starts"])].append(r)

with open(HERE / "start_value_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["spectrum", "statistic", "method", "starts", "fits", "found_minimum", "best_objective",
                "median_runtime_s", "max_tau3_ns"])
    for (s, st, m, sc), g in sorted(groups.items()):
        b = best[(s, st)]
        w.writerow([s, st, m, sc, len(g), sum(r["stat"] <= b + DELTA for r in g), f"{b:.3f}",
                    f"{stats.median(r['runtime_s'] for r in g):.1f}", f"{max(r['tau'][-1] for r in g):.3f}"])

misses = [r for r in ok if r["stat"] > best[(r["spectrum"], r["statistic"])] + DELTA]
with open(HERE / "start_value_misses.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["spectrum", "statistic", "method", "starts", "run_id", "objective_above_best",
                "tau_ns", "I_percent", "fwhm_ns", "omega", "BG", "at_bound"])
    for r in sorted(misses, key=lambda r: (r["spectrum"], r["statistic"], r["method"], r["run_id"])):
        w.writerow([r["spectrum"], r["statistic"], r["method"], r["starts"], r["run_id"],
                    f"{r['stat'] - best[(r['spectrum'], r['statistic'])]:.3f}",
                    "/".join(f"{t:.3f}" for t in r["tau"]), "/".join(f"{i * 100:.2f}" for i in r["I"]),
                    "/".join(f"{x:.3f}" for x in r["fwhm"]), "/".join(f"{x:.3f}" for x in r["omega"]),
                    f"{r['BG']:.2f}", " ".join(r["at_bound"])])

print(f"{len(recs)} fits, {len(recs) - len(ok)} failed")
for m in ("trf", "nm", "da"):
    g = [r for r in ok if r["method"] == m]
    found = sum(r["stat"] <= best[(r["spectrum"], r["statistic"])] + DELTA for r in g)
    print(f"{m:3s}: found the minimum in {found}/{len(g)} fits ({100 * found / len(g):.1f} %), "
          f"median {stats.median(r['runtime_s'] for r in g):.0f} s per fit")
print(f"fits with a third lifetime above 6 ns: {sum(r['tau'][-1] > 6.0 for r in ok)}")
print(f"misses: {len(misses)} (details in start_value_misses.csv)")
