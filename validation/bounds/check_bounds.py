#!/usr/bin/env python3
"""
Are any of the validation fits at, or near, a parameter bound? For every study: the fits that ended with a
parameter on a bound (the 'at_bound' lists stored by the fitting scripts, tolerance 1e-6 relative), split
into successes and misses where that applies, and for the reported fits the closest approach of each
parameter to its bounds in units of its reported uncertainty.

Usage: python3 check_bounds.py [path to fitPALSpectra]   (lives in validation/bounds)
"""
import csv, json, sys
from collections import Counter, defaultdict
from configparser import ConfigParser
from pathlib import Path
B = Path(__file__).resolve().parents[1]          # validation
root = Path(sys.argv[1]) if len(sys.argv) > 1 else B.parent

def bounds(ini):
    c = ConfigParser(inline_comment_prefixes=("#", ";")); c.read(ini)
    return {k: float(v) for k, v in c["bounds"].items()}

def load(path):
    return [json.loads(l) for l in open(path)]

print("=== Monte Carlo (4000 fits; Table 1 bounds: tau 0.1-1.0 ns, FWHM 0.1-0.3 ns, shift +-0.2 ns, intensities 0-1, BG 0-1000)")
mc = load(B / "monte_carlo/mc_results_4000_fits.jsonl")
hits = Counter((r["scenario"], r["statistic"]) for r in mc if r.get("at_bound"))
print("  fits with a parameter at a bound:", dict(hits) or "none", "| failed fits:", sum(not r["ok"] for r in mc))
b = bounds(root / "outputs/simulated_spectrum_1_20260606_221015/pals_used.ini")
lim = {"s_tau_sample_1": (b["tau_min"], b["tau_max"]), "s_tau_sample_2": (b["tau_min"], b["tau_max"]),
       "FWHM_p_1": (b["fwhm_min"], b["fwhm_max"]), "Delta_p_1": (b["delta_min"], b["delta_max"]),
       "I_source_2": (b["i_source_min"], b["i_source_max"]), "s_I_sample_2": (b["i_sample_min"], b["i_sample_max"]),
       "BG": (b["bg_min"], b["bg_max"])}
for scen in "AB":
    out = []
    for k, (lo, hi) in lim.items():
        d = min(min(r[k] - lo, hi - r[k]) / r["d_" + k] for r in mc if r["scenario"] == scen)
        out.append(f"{k} {d:.1f}")
    print(f"  scenario {scen}: closest approach to a bound, in reported sigmas:", ", ".join(out))

print("=== Optimizer comparison (920 fits)")
oc = load(B / "optimizer_comparison/optimizer_comparison_920_fits.jsonl")
best = defaultdict(lambda: float("inf"))
for r in oc:
    if r["ok"]: best[r["case"]] = min(best[r["case"]], r["chi2"])
for case in sorted(best):
    rs = [r for r in oc if r["case"] == case and r["ok"]]
    succ = [r for r in rs if r["chi2"] - best[case] <= 0.1]
    miss = [r for r in rs if r["chi2"] - best[case] > 0.1]
    print(f"  {case}: successes at a bound {sum(bool(r['at_bound']) for r in succ)}/{len(succ)}"
          f" ({Counter(p for r in succ for p in r['at_bound']) or '-'}); misses at a bound {sum(bool(r['at_bound']) for r in miss)}/{len(miss)}"
          f" ({dict(Counter(p for r in miss for p in r['at_bound']))})")

print("=== Start-value test (5280 fits; tin bounds with tau_max 10 ns)")
sv = load(B / "start_value_test/start_value_results.jsonl")
best = defaultdict(lambda: float("inf"))
for r in sv:
    if r["ok"]: best[(r["spectrum"], r["statistic"])] = min(best[(r["spectrum"], r["statistic"])], r["stat"])
succ = [r for r in sv if r["ok"] and r["stat"] - best[(r["spectrum"], r["statistic"])] <= 0.1]
miss = [r for r in sv if r["ok"] and r["stat"] - best[(r["spectrum"], r["statistic"])] > 0.1]
print(f"  successes at a bound: {sum(bool(r['at_bound']) for r in succ)}/{len(succ)} {dict(Counter(p for r in succ for p in r['at_bound']))}")
print(f"  misses at a bound: {sum(bool(r['at_bound']) for r in miss)}/{len(miss)} {dict(Counter(p for r in miss for p in r['at_bound']))}")

print("=== Tin benchmark (24 reported fits; tau 0.05-6 ns, FWHM 0.1-0.5 ns, shift +-0.2 ns, omega 0-1, BG 0-1000)")
tb = bounds(B / "tin_petschke2019/pals_tin_measured_2gauss.ini")
cols = {"tau": (tb["tau_min"], tb["tau_max"]), "I": (0, 1), "fwhm": (tb["fwhm_min"], tb["fwhm_max"]),
        "w": (tb["omega_min"], tb["omega_max"]), "shift": (tb["delta_min"], tb["delta_max"]), "BG": (tb["bg_min"], tb["bg_max"])}
worst = {}
for r in csv.DictReader(open(B / "tin_petschke2019/tin_fits.csv")):
    for c in r:
        base = c.rstrip("0123456789")
        if base in cols and r[c] and r.get("d" + c):
            v, s = float(r[c]), float(r["d" + c])
            if s <= 0: continue
            lo, hi = cols[base]
            d = min(v - lo, hi - v) / s
            if c not in worst or d < worst[c][0]:
                worst[c] = (d, f"{r['kind']} {r['level']} {r['statistic']}", v)
for c, (d, where, v) in sorted(worst.items(), key=lambda x: x[1][0]):
    print(f"  {c:7s} closest approach {d:7.1f} sigma ({where}, value {v:.4g})")

print("=== Table 1 and Table 2 fits (fit.json)")
m = {"tau_sample": ("tau_min", "tau_max"), "I_sample": ("i_sample_min", "i_sample_max"), "I_source": ("i_source_min", "i_source_max"),
     "FWHM_p": ("fwhm_min", "fwhm_max"), "Delta_p": ("delta_min", "delta_max"), "BG": ("bg_min", "bg_max")}
for out in ("simulated_spectrum_1_20260606_221015", "simulated_spectrum_W_20260607_024532"):
    bb = bounds(root / "outputs" / out / "pals_used.ini")
    res = []
    for p in json.load(open(root / "outputs" / out / "fit.json"))["parameters"]:
        key = next((k for k in m if p["name"].startswith(k)), None)
        if key is None or not p["fitted"] or p["error"] <= 0:
            continue
        lo, hi = bb[m[key][0]], bb[m[key][1]]
        res.append((min(p["value"] - lo, hi - p["value"]) / p["error"], p["name"], p["value"], lo, hi))
    res.sort()
    print(f"  {out.split('_2026')[0]}: at a bound: {[n for d, n, v, lo, hi in res if d < 1e-3] or 'none'}; closest: "
          + ", ".join(f"{n} {v:.4g} in [{lo:g}, {hi:g}] -> {d:.1f} sigma" for d, n, v, lo, hi in res[:3]))
