"""Analyse the Monte Carlo study: bias, scatter vs reported uncertainty, and coverage.

Usage: python3 -I mc_analyze.py <mc.jsonl> <out_prefix>
Writes <out_prefix>_summary.csv and prints markdown tables.
"""
import csv
import json
import math
import sys
from collections import defaultdict

import numpy as np

TRUTH = {"A": 100.0, "B": 10.0}          # background per scenario
PARAMS = [  # key, label, truth (BG filled per scenario), unit scale for display
    ("s_tau_sample_1", "τ1 (ps)", 0.15, 1e3),
    ("s_tau_sample_2", "τ2 (ps)", 0.50, 1e3),
    ("s_I_sample_1", "I1 (sample)", 0.60, 1),
    ("s_I_sample_2", "I2 (sample)", 0.40, 1),
    ("I_source_1", "I1 (source)", 0.95, 1),
    ("I_source_2", "I2 (source)", 0.05, 1),
    ("Delta_p_1", "Prompt shift (ps)", -0.010, 1e3),
    ("FWHM_p_1", "IRF FWHM (ps)", 0.270, 1e3),
    ("BG", "Background", None, 1),
]
COV1, COV2 = 0.682689, 0.954500

recs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
groups = defaultdict(list)
fails = defaultdict(int)
for r in recs:
    key = (r["scenario"], r["statistic"])
    if r.get("ok"):
        groups[key].append(r)
    else:
        fails[key] += 1

rows = []
for (scen, stat), rs in sorted(groups.items()):
    n = len(rs)
    swaps = sum(r["swapped"] for r in rs)
    bounds = sum(bool(r["at_bound"]) for r in rs)
    red = np.array([r["stat_red"] for r in rs])
    for key, label, truth, scale in PARAMS:
        t = TRUTH[scen] if truth is None else truth
        v = np.array([r[key] for r in rs])
        s = np.array([r["d_" + key] for r in rs])
        z = (v - t) / s
        sd = v.std(ddof=1)
        rows.append({
            "scenario": scen, "statistic": stat, "n": n, "failed": fails[(scen, stat)], "swapped": swaps,
            "at_bound": bounds, "mean_stat_red": red.mean(), "param": label, "truth": t * scale,
            "mean": v.mean() * scale, "bias": (v.mean() - t) * scale, "bias_rel_pct": 100 * (v.mean() - t) / abs(t),
            "bias_over_sd": (v.mean() - t) / sd, "bias_se_over_sd": 1 / math.sqrt(n),
            "sd": sd * scale, "mean_sigma": s.mean() * scale, "sd_over_sigma": sd / s.mean(),
            "pull_mean": z.mean(), "pull_sd": z.std(ddof=1),
            "cov1": np.mean(np.abs(z) <= 1), "cov2": np.mean(np.abs(z) <= 2),
        })

with open(sys.argv[2] + "_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

for scen in sorted({r["scenario"] for r in rows}):
    sub = [r for r in rows if r["scenario"] == scen]
    by = {(r["statistic"], r["param"]): r for r in sub}
    meta = {st: next(r for r in sub if r["statistic"] == st) for st in ("neyman", "poisson") if any(r["statistic"] == st for r in sub)}
    print(f"\n### Scenario {scen}: " + "; ".join(
        f"{st}: n={m['n']}, failed={m['failed']}, swapped={m['swapped']}, at bound={m['at_bound']}, "
        f"mean reduced stat={m['mean_stat_red']:.3f}" for st, m in meta.items()))
    se1 = math.sqrt(COV1 * (1 - COV1) / max(m["n"] for m in meta.values()))
    print(f"(1σ coverage expected {100*COV1:.1f}% ± {100*se1:.1f}% for this n; bias/SD has standard error ≈ {1/math.sqrt(max(m['n'] for m in meta.values())):.3f})")
    print("| Parameter | Truth | χ² bias | χ² bias/SD | χ² SD/σ | χ² 1σ cov. | Poisson bias | Poisson bias/SD | Poisson SD/σ | Poisson 1σ cov. |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for _, label, _, _ in PARAMS:
        a, b = by.get(("neyman", label)), by.get(("poisson", label))
        cells = []
        for r in (a, b):
            if r is None:
                cells += ["–"] * 4
            else:
                cells += [f"{r['bias']:+.4g} ({r['bias_rel_pct']:+.1f}%)", f"{r['bias_over_sd']:+.2f}",
                          f"{r['sd_over_sigma']:.2f}", f"{100*r['cov1']:.1f}%"]
        print(f"| {label} | {(a or b)['truth']:.4g} | " + " | ".join(cells) + " |")
