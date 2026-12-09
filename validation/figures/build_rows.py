"""Table rows for the manuscript, read from the benchmark results (written as JSON: placeholder -> LaTeX rows).

    python3 build_rows.py <benchmarks folder> <rows.json>
"""
import csv
import json
import statistics
import math
import sys
from pathlib import Path

B = Path(sys.argv[1])
LT = list(csv.DictReader(open(B / "tin_petschke2019" / "lt10_comparison.csv", encoding="utf-8")))
FS = list(csv.DictReader(open(B / "tin_petschke2019" / "tin_fits.csv", encoding="utf-8")))
MC = list(csv.DictReader(open(B / "monte_carlo" / "mc_final_summary.csv", encoding="utf-8")))
OPT = list(csv.DictReader(open(B / "bounds_rerun" / "results" / "opt_outcomes.csv", encoding="utf-8")))
OPTS = list(csv.DictReader(open(B / "bounds_rerun" / "results" / "opt_summary.csv", encoding="utf-8")))
SV = list(csv.DictReader(open(B / "start_value_test" / "start_value_summary.csv", encoding="utf-8")))
SVR = [json.loads(line) for line in open(B / "start_value_test" / "start_value_results.jsonl", encoding="utf-8")]
LEVELS = ["500k", "1000k", "1500k", "2000k", "2500k", "2800k"]
MCOUNT = {"500k": "0.5", "1000k": "1.0", "1500k": "1.5", "2000k": "2.0", "2500k": "2.5", "2800k": "2.8"}
out = {}


def fnum(s):
    try:
        v = float(s)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def pm(v, e, d):
    if v is None:
        return "--"
    return f"{v:.{d}f}" if e is None else rf"\({v:.{d}f}\pm{e:.{d}f}\)"


def entry(kind, level, source):
    return next((r for r in LT if r["kind"] == kind and r["level"] == level and r["source"] == source), None)


def reduced(kind, level, source, r=None):
    if source in ("chi2", "poisson"):
        st = "neyman" if source == "chi2" else "poisson"
        f = next(x for x in FS if x["kind"] == kind and x["level"] == level and x["statistic"] == st)
        return f"{float(f['stat_red']):.3f}"
    if source.startswith("LT10"):
        return f"{float(r['note'].split('Fit ')[1].split(';')[0].split(',')[0]):.3f}"
    return "--"


# Table 2 (main text)
Q = [("tau1_ns", "dtau1", 1e3, 1, r"\(\tau_1\) (ps)"), ("tau2_ns", "dtau2", 1e3, 1, r"\(\tau_2\) (ps)"),
     ("tau3_ns", "dtau3", 1, 2, r"\(\tau_3\) (ns)"), ("I1", "dI1", 100, 1, r"\(I_1\) (\%)"),
     ("I2", "dI2", 100, 1, r"\(I_2\) (\%)"), ("I3", "dI3", 100, 2, r"\(I_3\) (\%)"), ("BG", "dBG", 1, 2, r"\(B\)")]
for kind, level, key in (("exp", "2800k", "TIN_EXP"), ("sim", "500k", "TIN_SIM")):
    rows = []
    for v, e, s, d, lab in Q:
        cells = [lab]
        for src in ("true", "published", "chi2", "poisson", "LT10"):
            r = entry(kind, level, src)
            val = fnum(r[v]) if r else None
            err = fnum(r[e]) if (r and src != "true") else None
            cells.append(pm(None if val is None else val * s, None if err is None else err * s, d))
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"Reduced statistic & -- & -- & " + " & ".join(
        [reduced(kind, level, "chi2"), reduced(kind, level, "poisson"), reduced(kind, level, "LT10", entry(kind, level, "LT10"))]) + r" \\")
    out[key] = "\n".join(rows)

# Appendix A
NAMES = {"true": "Input", "published": "Published", "chi2": r"\(\chi^2\)", "poisson": "Poisson", "LT10": "LT10",
         "LT10, other start": "LT10, other start", "poisson, empty channels left out": "Poisson, empty out"}
for kind, key in (("exp", "TIN_EXP_ALL"), ("sim", "TIN_SIM_ALL")):
    rows = []
    for k, level in enumerate(LEVELS):
        first = True
        for r in (x for x in LT if x["kind"] == kind and x["level"] == level):
            src = r["source"]
            row = [MCOUNT[level] if first else "", NAMES[src]]
            first = False
            for v, e, s, d in (("tau1_ns", "dtau1", 1e3, 1), ("tau2_ns", "dtau2", 1e3, 1), ("tau3_ns", "dtau3", 1, 2),
                               ("I3", "dI3", 100, 2), ("BG", "dBG", 1, 2)):
                val, err = fnum(r[v]), (fnum(r[e]) if src != "true" else None)
                row.append(pm(None if val is None else val * s, None if err is None else err * s, d))
            row.append(reduced(kind, level, src, r) if src in ("chi2", "poisson", "LT10", "LT10, other start") else "--")
            rows.append(" & ".join(row) + r" \\")
        if k < len(LEVELS) - 1:
            rows.append(r"\midrule")
    out[key] = "\n".join(rows)

# Appendix C
PN = {"τ1 (ps)": r"\(\tau_1\)", "τ2 (ps)": r"\(\tau_2\)", "I1 (sample)": r"\(I_1\)", "I2 (sample)": r"\(I_2\)",
      "I1 (source)": r"\(I^{\mathrm{src}}_1\)", "I2 (source)": r"\(I^{\mathrm{src}}_2\)", "Prompt shift (ps)": r"\(\Delta_1\)",
      "IRF FWHM (ps)": r"FWHM\(_1\)", "Background": r"\(B\)"}
get = {(r["scenario"], r["statistic"], r["param"]): r for r in MC}
for sc in ("A", "B"):
    rows, params = [], []
    for r in MC:
        if r["scenario"] == sc and r["param"] not in params:
            params.append(r["param"])
    for p in params:
        cells = [PN[p], f"{float(get[(sc, 'neyman', p)]['truth']):g}"]
        for st in ("neyman", "poisson"):
            r = get[(sc, st, p)]
            cells += [f"\\({float(r['bias_over_sd']):+.2f}\\)", f"{float(r['sd_over_sigma']):.2f}",
                      f"{100 * float(r['cov1']):.1f}", f"{100 * float(r['cov2']):.1f}"]
        rows.append(" & ".join(cells) + r" \\")
    out["MC_" + sc] = "\n".join(rows)

# Appendix D
LAB = {("trf", "physics"): r"TRF, random \(\tau\) and \(I\)", ("trf", "all"): "TRF, all random",
       ("nm", "physics"): r"NM + TRF, random \(\tau\) and \(I\)", ("nm", "all"): "NM + TRF, all random",
       ("da", "none"): "DA + TRF, random seeds"}
o = {(r["bounds"], r["statistic"], r["case"], r["method"], r["starts"]): r for r in OPT}
t = {(r["statistic"], r["case"], r["method"], r["starts"]): r for r in OPTS}
rows = []
for case, cname in (("close", "Close lifetimes"), ("control", "Table 1")):
    for i, key in enumerate(LAB):
        p = o.get(("paper", "neyman", case) + key)
        cells = [cname if i == 0 else "", LAB[key], f"{p['within_1']}/{p['runs']}" if p else "--"]
        for st in ("neyman", "poisson"):
            g = o[("generic", st, case) + key]
            cells.append(f"{g['within_1']}/{g['runs']}")
        tm = float(t[("neyman", case) + key]["median_runtime_s"])
        cells.append(f"{tm:.1f}" if tm < 100 else f"{tm:.0f}")
        rows.append(" & ".join(cells) + r" \\")
    if case == "close":
        rows.append(r"\midrule")
out["OPT"] = "\n".join(rows)
agg = {}
for r in SV:
    a = agg.setdefault((r["method"], r["starts"], r["statistic"]), [0, 0])
    a[0] += int(r["found_minimum"]); a[1] += int(r["fits"])
# times: median over all individual data-weighted fits of the measured and of the simulated spectra
times = {}
for r in SVR:
    if r["statistic"] == "neyman":
        t_exp, t_sim = times.setdefault((r["method"], r["starts"]), ([], []))
        (t_exp if r["spectrum"].startswith("Sn_exp") else t_sim).append(float(r["runtime_s"]))
rows = []
for key in LAB:
    a, b = agg[key + ("neyman",)], agg[key + ("poisson",)]
    m1, m2 = (statistics.median(x) for x in times[key])
    tm = f"{m1:.1f} / {m2:.1f}" if m1 < 10 else f"{m1:.0f} / {m2:.0f}"
    rows.append(" & ".join([LAB[key], f"{a[0]}/{a[1]}", f"{b[0]}/{b[1]}", tm]) + r" \\")
out["SV"] = "\n".join(rows)
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k, v in out.items():
    print(f"== {k} ==\n{v}")
