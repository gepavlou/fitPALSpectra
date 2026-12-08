#!/usr/bin/env python3
"""
Analyse the bounds rerun (results/opt.jsonl, mc.jsonl, table.jsonl from run_all.py).

  python3 analyze_rerun.py [results_dir]          (default: results/ next to this script)

Writes into results_dir:
  opt_summary.csv, optimizer_neyman.png/pdf, optimizer_poisson.png/pdf   optimizer study (R2)
  opt_outcomes.csv                       fits within 1 of the best / failed (> 10 above), paper vs generic bounds
  tables_summary.md                                                     revised Tables 1 and 2
  mc_generic_summary.csv, mc_bias_coverage_generic.png/pdf               Monte Carlo (R3), with
                                                                        a fit-by-fit comparison
                                                                        with the original 4000 fits
A fit 'reaches the minimum' if its statistic is within 0.1 of the lowest found for that spectrum and
statistic. Needs NumPy and Matplotlib; uses ../monte_carlo/mc_analyze.py and mc_figure.py.
"""
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
MC_DIR = HERE.parent / "monte_carlo"
DCHI2_OK = 0.1
LABEL = {("trf", "physics"): "TRF only, random lifetimes/intensities",
         ("trf", "all"): "TRF only, all parameters random",
         ("nm", "physics"): "Nelder–Mead + TRF, random lifetimes/intensities",
         ("nm", "all"): "Nelder–Mead + TRF, all parameters random",
         ("da", "none"): "Dual annealing + TRF (seeded)"}
STAT_NAME = {"neyman": "χ² (data weights)", "poisson": "Poisson"}

# Published Tables 1 and 2 (submitted manuscript): true value, fitPALSpectra (chi2, DA + TRF), LT10
PUBLISHED = {
    "table1": {"chi2_red": (None, 0.9755, 0.9675),
               "I_source_2": (0.05, (0.0485, 0.0020), (0.0508, 0.0050)),
               "I_sample_2": (0.40, (0.3929, 0.0092), (0.3989, 0.0091)),
               "tau_sample_1": (0.150, (0.1523, 0.0033), (0.1501, 0.0013)),
               "tau_sample_2": (0.500, (0.5058, 0.0086), (0.4989, 0.0033)),
               "Delta_p_1": (-0.010, (-0.0103, 0.0007), (-0.00989, 0.00078)),
               "FWHM_p_1": (0.270, (0.2694, 0.0013), (0.27032, 0.00006)),
               "BG": (100.0, (99.37, 0.57), (99.67, 0.55))},
    "table2": {"chi2_red": (None, 0.9788, 0.9750),
               "I_source_2": (0.05, (0.0490, 0.0014), (0.0465, 0.0042)),
               "I_sample_2": (0.30, (0.2959, 0.0128), (0.2839, 0.0175)),
               "tau_sample_1": (0.110, (0.1117, 0.0033), (0.1153, 0.0027)),
               "tau_sample_2": (0.350, (0.3521, 0.0097), (0.3632, 0.0077)),
               "Delta_p_1": (-0.010, (-0.0104, 0.0010), (-0.0113, 0.0024)),
               "FWHM_p_1": (0.270, (0.2693, 0.0014), (0.2673, 0.0023)),
               "BG": (100.0, (99.38, 0.51), (101.12, 0.33))},
}
ROW_NAMES = {"I_source_2": "Source intensity 2", "I_sample_2": "Sample intensity 2",
             "tau_sample_1": "Sample lifetime 1 (ns)", "tau_sample_2": "Sample lifetime 2 (ns)",
             "Delta_p_1": "Prompt shift (ns)", "FWHM_p_1": "IRF FWHM (ns)", "BG": "Background"}


def load(name):
    f = RES / name
    return [json.loads(l) for l in f.open(encoding="utf-8") if l.strip()] if f.exists() else []


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def optimizer():
    recs = load("opt.jsonl")
    if not recs:
        print("no opt.jsonl")
        return
    rows = []
    for stat in ("neyman", "poisson"):
        for case in ("close", "control"):
            rs = [r for r in recs if r["case"] == case and r.get("statistic", "neyman") == stat]
            ok = [r for r in rs if r.get("ok")]
            if not ok:
                continue
            best = min(ok, key=lambda r: r["chi2"])
            cmin = best["chi2"]
            print(f"\n### {case}, {STAT_NAME[stat]}: lowest statistic {cmin:.3f}; lifetimes "
                  + ", ".join(f"{t * 1e3:.1f} ± {d * 1e3:.1f}" for t, d in zip(best["tau"], best["dtau"])) + " ps")
            print("| Method | Runs | Reached minimum | 95% CI | Misses on a bound | Successes on a bound | Median time |")
            print("|---|---|---|---|---|---|---|")
            for key in LABEL:
                g = [r for r in rs if (r["method"], r["starts"] if r["method"] != "da" else "none") == key]
                if not g:
                    continue
                good = [r for r in g if r.get("ok")]
                hit = [r for r in good if r["chi2"] - cmin <= DCHI2_OK]
                miss = [r for r in good if r["chi2"] - cmin > DCHI2_OK]
                lo, hi = wilson(len(hit), len(g))
                med = float(np.median([r["runtime_s"] for r in good])) if good else float("nan")
                rows.append({"statistic": stat, "case": case, "method": key[0], "starts": key[1], "label": LABEL[key],
                             "runs": len(g), "errors": len(g) - len(good), "reached": len(hit), "rate": len(hit) / len(g),
                             "ci_lo": lo, "ci_hi": hi, "median_runtime_s": med,
                             "misses_at_bound": sum(bool(r["at_bound"]) for r in miss), "misses": len(miss),
                             "successes_at_bound": sum(bool(r["at_bound"]) for r in hit), "chi2_min": cmin})
                print(f"| {LABEL[key]} | {len(g)} | {len(hit)} ({100 * len(hit) / len(g):.0f}%) | {100 * lo:.0f}–{100 * hi:.0f}% "
                      f"| {rows[-1]['misses_at_bound']}/{len(miss)} | {rows[-1]['successes_at_bound']}/{len(hit)} | {med:.1f} s |")
    with (RES / "opt_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for stat in ("neyman", "poisson"):
        if any(r["statistic"] == stat for r in rows):
            optimizer_figure([r for r in rows if r["statistic"] == stat], RES / f"optimizer_{stat}", STAT_NAME[stat])
    outcomes(recs)


def outcomes(recs):
    """How far each fit ended from the best one: equivalent (<= 1) or failed (> 10), and whether on a bound.
    Written for the generic bounds (this rerun) and, if available, the original study with the paper's bounds."""
    sets = [("generic", recs)]
    orig = HERE.parent / "optimizer_comparison" / "optimizer_comparison_920_fits.jsonl"
    if orig.exists():
        sets.insert(0, ("paper", [json.loads(l) for l in orig.open(encoding="utf-8") if l.strip()]))
    out = []
    for bounds, rs in sets:
        best = {}
        for r in rs:
            k = (r.get("statistic", "neyman"), r["case"])
            best[k] = min(best.get(k, math.inf), r["chi2"])
        groups = defaultdict(list)
        for r in rs:
            st = r.get("statistic", "neyman")
            key = (st, r["case"], r["method"], r["starts"] if r["method"] != "da" else "none")
            groups[key].append((r["chi2"] - best[(st, r["case"])], bool(r.get("at_bound"))))
        for (st, case, method, starts), g in sorted(groups.items()):
            out.append({"bounds": bounds, "statistic": st, "case": case, "method": method, "starts": starts,
                        "runs": len(g), "within_0.1": sum(d <= 0.1 for d, _ in g),
                        "within_1": sum(d <= 1 for d, _ in g), "between_1_and_10": sum(1 < d <= 10 for d, _ in g),
                        "above_10": sum(d > 10 for d, _ in g), "above_10_on_bound": sum(d > 10 and b for d, b in g)})
    with (RES / "opt_outcomes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("\nOutcomes (fits within 1 of the best / more than 10 above it, of which on a bound):")
    for o in out:
        print(f"  {o['bounds']:7s} {o['statistic']:7s} {o['case']:7s} {o['method']:3s} {o['starts']:7s} "
              f"{o['within_1']:3d}/{o['runs']}  failed {o['above_10']:3d} ({o['above_10_on_bound']} on a bound)"
              f"  1-10: {o['between_1_and_10']}")


def optimizer_figure(rows, base, stat_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    order = [("trf", "physics", "TRF only\n(random τ, I)"), ("trf", "all", "TRF only\n(all random)"),
             ("nm", "physics", "Nelder–Mead + TRF\n(random τ, I)"), ("nm", "all", "Nelder–Mead + TRF\n(all random)"),
             ("da", "none", "Dual annealing + TRF\n(no start needed)")]
    cases = [("close", "Close lifetimes 110/190/350 ps", "#257de0", "o", True),
             ("control", "Table 1 spectrum (150/500 ps)", "#666666", "s", False)]
    get = {(r["case"], r["method"], r["starts"]): r for r in rows}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": axis, "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink, "axes.titlecolor": ink, "axes.titlesize": 9.5, "axes.titleweight": "bold"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    ypos = {(m, s): len(order) - 1 - i for i, (m, s, _) in enumerate(order)}
    xmin = 100.0
    for (case, label, color, marker, filled), off in zip(cases, (0.13, -0.13)):
        ys, xs, lo, hi, ts = [], [], [], [], []
        for m, s, _ in order:
            r = get.get((case, m, s))
            if r is None:
                continue
            ys.append(ypos[(m, s)] + off)
            xs.append(100 * r["rate"])
            lo.append(max(0.0, 100 * (r["rate"] - r["ci_lo"])))
            hi.append(max(0.0, 100 * (r["ci_hi"] - r["rate"])))
            ts.append(r["median_runtime_s"])
            xmin = min(xmin, 100 * r["ci_lo"])
        kw = dict(fmt=marker, color=color, markersize=6, elinewidth=1.1, capsize=0,
                  markerfacecolor=color if filled else "white", markeredgewidth=1.2, label=label, zorder=3)
        ax1.errorbar(xs, ys, xerr=[lo, hi], **kw)
        ax2.errorbar(ts, ys, **kw)
    ax1.set_title(f"Reached the minimum (%), {stat_label}", loc="left")
    ax1.set_xlabel("within 0.1 of the best fit found; bars: 95% interval")
    ax1.set_xlim(min(70, 10 * math.floor(xmin / 10)), 101)
    ax2.set_title("Median time per fit (s)", loc="left")
    ax2.set_xscale("log")
    ax2.set_xlabel("seconds, one core (log scale)")
    for ax in (ax1, ax2):
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([lab for _, _, lab in reversed(order)])
        ax.grid(True, axis="x", color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0), labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(str(base) + ".png", dpi=200)
    fig.savefig(str(base) + ".pdf")
    plt.close(fig)


def sorted_values(rec):
    v, e = dict(rec["values"]), dict(rec["errors"])
    order = sorted((1, 2), key=lambda j: v[f"tau_sample_{j}"])
    for k in ("tau_sample", "I_sample"):
        vals = [v[f"{k}_{j}"] for j in order]
        errs = [e[f"{k}_{j}"] for j in order]
        for i in (1, 2):
            v[f"{k}_{i}"], e[f"{k}_{i}"] = vals[i - 1], errs[i - 1]
    return v, e


def tables():
    recs = load("table.jsonl")
    if not recs:
        print("no table.jsonl")
        return
    out = []
    for table in ("table1", "table2"):
        best_by_stat = {}
        for stat in ("neyman", "poisson"):
            rs = [r for r in recs if r["table"] == table and r["statistic"] == stat and r.get("ok")]
            if not rs:
                continue
            best = min(rs, key=lambda r: r["stat"])
            da = [r for r in rs if r["method"] == "da"]
            nm = [r for r in rs if r["method"] == "nm"]
            hit = [r for r in da if r["stat"] - best["stat"] <= DCHI2_OK]
            miss = [r for r in da if r["stat"] - best["stat"] > DCHI2_OK]
            out.append(f"{table}, {STAT_NAME[stat]}: lowest statistic {best['stat']:.3f} (reduced {best['stat'] / best['dof']:.4f}); "
                       f"dual annealing reached it in {len(hit)}/{len(da)} seeds"
                       + (f" (misses: seeds {[r['seed'] for r in miss]}, on a bound: {sum(bool(r['at_bound']) for r in miss)}/{len(miss)})" if miss else "")
                       + f"; Nelder-Mead + TRF: {'reached' if nm and nm[0]['stat'] - best['stat'] <= DCHI2_OK else 'missed'}")
            best_by_stat[stat] = best
        pub = PUBLISHED[table]
        out.append(f"\n| Quantity | True value | fitPALSpectra χ², published | fitPALSpectra χ², rerun | fitPALSpectra Poisson, rerun | LT10, published |")
        out.append("|---|---|---|---|---|---|")
        cells = {}
        for stat in ("neyman", "poisson"):
            if stat in best_by_stat:
                b = best_by_stat[stat]
                cells[stat] = (sorted_values(b), b["stat"] / b["dof"])
        line = f"| Reduced fit statistic | – | {pub['chi2_red'][1]} | "
        line += (f"{cells['neyman'][1]:.4f} | " if "neyman" in cells else "– | ")
        line += (f"{cells['poisson'][1]:.4f} | " if "poisson" in cells else "– | ")
        out.append(line + f"{pub['chi2_red'][2]} |")
        for key, name in ROW_NAMES.items():
            true, ours, lt = pub[key]
            row = f"| {name} | {true} | {ours[0]} ± {ours[1]} | "
            for stat in ("neyman", "poisson"):
                if stat in cells:
                    (v, e), _ = cells[stat]
                    row += f"{v[key]:.5g} ± {e[key]:.2g} | "
                else:
                    row += "– | "
            out.append(row + f"{lt[0]} ± {lt[1]} |")
        if "neyman" in cells:
            (v, e), _ = cells["neyman"]
            dev = max(abs(v[k] - pub[k][1][0]) / pub[k][1][1] for k in ROW_NAMES)
            out.append(f"\nLargest difference between the χ² rerun and the published fit: {dev:.2f} published sigma "
                       "(published values are rounded).\n")
    text = "\n".join(out)
    (RES / "tables_summary.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)


def monte_carlo():
    f = RES / "mc.jsonl"
    if not f.exists():
        print("no mc.jsonl")
        return
    subprocess.run([sys.executable, "-I", str(MC_DIR / "mc_analyze.py"), str(f), str(RES / "mc_generic")], check=True)
    subprocess.run([sys.executable, "-I", str(MC_DIR / "mc_figure.py"), str(RES / "mc_generic_summary.csv"),
                    str(RES / "mc_bias_coverage_generic")], check=True)
    orig = {(r["scenario"], r["seed"], r["statistic"]): r
            for r in map(json.loads, (MC_DIR / "mc_results_4000_fits.jsonl").open(encoding="utf-8"))}
    keys = ["I_source_2", "s_I_sample_2", "s_tau_sample_1", "s_tau_sample_2", "Delta_p_1", "FWHM_p_1", "BG"]
    worst, changed, n = 0.0, [], 0
    for r in map(json.loads, f.open(encoding="utf-8")):
        o = orig.get((r["scenario"], r["seed"], r["statistic"]))
        if o is None or not (r.get("ok") and o.get("ok")):
            continue
        n += 1
        d = max(abs(r[k] - o[k]) / o["d_" + k] for k in keys)
        worst = max(worst, d)
        if d > 0.01 or abs(r["stat"] - o["stat"]) > 0.01:
            changed.append((r["scenario"], r["seed"], r["statistic"], round(d, 3), r["at_bound"]))
    print(f"\nMonte Carlo, generic bounds vs original: {n} fits compared, largest change {worst:.2g} sigma, "
          f"{len(changed)} fits changed by more than 0.01 sigma or 0.01 in the statistic" + (f": {changed[:10]}" if changed else ""))


if __name__ == "__main__":
    print(f"results: {RES}")
    optimizer()
    tables()
    monte_carlo()
