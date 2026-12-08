#!/usr/bin/env python3
"""
LT10 and fitPALSpectra on the tin spectra of Petschke et al., Data in Brief 22 (2019) 16-29
(reviewer points R1, R4, R9).

Compares, for the six measured and six simulated spectra:
  - fitPALSpectra with the chi2 and the Poisson statistic (tin_fits.csv, run_tin_benchmark.py)
  - LT10 (Excel exports in LT10_input/; same model, window and start values, see README)
  - the published DQuickLTFit analysis (Tables 8 and 11) and, for the simulated spectra, the
    generator inputs (Table 10)
and checks one explanation of LT10's low-count behaviour: a Poisson fit that leaves out the
channels with zero counts.

LT10 conventions: channels counted from 1 (zero = peak channel); intensities in %; the shift of
the second Gaussian is relative to the first. When LT10 lists the components out of lifetime
order its uncertainties do not line up with the values, so they are not used for such a fit.

Writes lt10_comparison.csv, lt10_comparison_table.md and lt10_comparison.png/.pdf.

Usage: python3 compare_with_lt10.py [path to fitPALSpectra]    (needs xlrd: pip install xlrd)
"""
import contextlib
import csv
import io
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

LEVELS = ["500k", "1000k", "1500k", "2000k", "2500k", "2800k"]
MCOUNTS = {"500k": 0.5, "1000k": 1.0, "1500k": 1.5, "2000k": 2.0, "2500k": 2.5, "2800k": 2.8}
WINDOW = (330, 9481)
# Published DQuickLTFit values: tau in ps, I as fraction, (value, sigma); Table 8 measured, Table 11 simulated
T8 = {
    "500k": [(196.9, 3.8), (0.862, 0.029), (423, 22), (0.1337, 0.0029), (3904, 559), (0.00470, 0.00040)],
    "1000k": [(197.0, 2.7), (0.864, 0.019), (429, 15), (0.1312, 0.0019), (4535, 414), (0.00520, 0.00030)],
    "1500k": [(194.3, 2.7), (0.842, 0.020), (405, 13), (0.1530, 0.0024), (3658, 270), (0.00530, 0.00030)],
    "2000k": [(194.6, 2.4), (0.837, 0.019), (399, 11), (0.1570, 0.0023), (3269, 202), (0.00570, 0.00020)],
    "2500k": [(192.6, 2.5), (0.8236, 0.0191), (387, 10), (0.1706, 0.0026), (3053, 170), (0.00580, 0.00020)],
    "2800k": [(191.9, 2.4), (0.8192, 0.0182), (384.9, 9.5), (0.1750, 0.0026), (3062, 158), (0.00580, 0.00020)],
}
T11 = {
    "500k": [(194.6, 2.8), (0.836, 0.028), (395, 18), (0.1607, 0.0036), (2954, 528), (0.0036, 0.0003)],
    "1000k": [(192.4, 2.0), (0.824, 0.020), (388, 12), (0.1713, 0.0028), (2858, 259), (0.0046, 0.0003)],
    "1500k": [(192.7, 1.7), (0.824, 0.016), (387.5, 9.3), (0.1715, 0.0023), (3083, 207), (0.0049, 0.0003)],
    "2000k": [(192.3, 1.4), (0.820, 0.014), (385.1, 8.0), (0.1751, 0.0021), (3096, 175), (0.0049, 0.0003)],
    "2500k": [(191.5, 1.3), (0.815, 0.013), (381.1, 7.1), (0.1804, 0.0020), (3022, 151), (0.0050, 0.0003)],
    "2800k": [(190.3, 1.3), (0.804, 0.013), (374.0, 7.6), (0.1907, 0.0021), (2883, 133), (0.0052, 0.0003)],
}
T10 = [192, 0.82, 385, 0.175, 3050, 0.005]  # generator inputs of the simulated spectra

# LT10 fits used (first existing file), further runs from other start values, and failed runs
LT10_MAIN = {
    ("exp", "500k"): ["Sn_exp_500k_2.xls"], ("exp", "1000k"): ["Sn_exp_1000k_2.xls"],
    ("exp", "1500k"): ["Sn_exp_1500k.xls"], ("exp", "2000k"): ["Sn_exp_2000k.xls"],
    ("exp", "2500k"): ["Sn_exp_2500k.xls"], ("exp", "2800k"): ["Sn_exp_2800k.xls"],
    ("sim", "500k"): ["Sn_sim_500k_2.xls"], ("sim", "1000k"): ["Sn_sim_1000k_2.xls", "Sn_sim_1000k.xls"],
    ("sim", "1500k"): ["Sn_sim_1500k.xls"], ("sim", "2000k"): ["Sn_sim_2000k.xls"],
    ("sim", "2500k"): ["Sn_sim_2500k_2.xls", "Sn_sim_2500k.xls"], ("sim", "2800k"): ["Sn_sim_2800k.xls"],
}
LT10_OTHER_STARTS = {("exp", "500k"): ["Sn_exp_500k_My_Solution_as_Input.xls", "Sn_exp_500k_Published_as_Input.xls"]}
LT10_FAILED = {("exp", "500k"): "Sn_exp_500k.xls", ("sim", "500k"): "Sn_sim_500k.xls"}


def read_lt10(path: Path) -> dict:
    import xlrd
    wb = xlrd.open_workbook(str(path))
    v, d = {}, {}
    fit = None
    for sh in wb.sheets():
        hdr, row = sh.row_values(1), sh.row_values(2)
        fit = row[2]
        for i, name in enumerate(hdr):
            if i >= 3 and name != "dev":
                v[f"{sh.name}.{name}"] = row[i]
                if i + 1 < len(hdr) and hdr[i + 1] == "dev":
                    d[f"{sh.name}.{name}"] = row[i + 1]
    taus = [v[f"sample.t{i}"] for i in (1, 2, 3)]
    ordered = taus == sorted(taus)
    order = np.argsort(taus)
    out = {"file": path.name, "fit": float(fit), "ordered": ordered,
           "tau": [taus[j] for j in order], "I": [v[f"sample.int{j + 1}"] / 100 for j in order],
           "BG": v["ranges.background"], "dBG": d.get("ranges.background", np.nan)}
    if ordered:
        out["dtau"] = [d[f"sample.t{j + 1}"] for j in order]
        out["dI"] = [d[f"sample.int{j + 1}"] / 100 if d[f"sample.int{j + 1}"] > 0 else np.nan for j in order]
    else:
        out["dtau"] = [np.nan] * 3
        out["dI"] = [np.nan] * 3
    return out


def lt10_fit(kind, level):
    for name in LT10_MAIN[(kind, level)]:
        p = HERE / "LT10_input" / name
        if p.exists():
            return read_lt10(p)
    return None


def our_fits():
    rows = {}
    for r in csv.DictReader(open(HERE / "tin_fits.csv", encoding="utf-8")):
        f = lambda k: float(r[k]) if r.get(k) not in (None, "") else np.nan
        rows[(r["kind"], r["level"], r["statistic"])] = {
            "tau": [f("tau1"), f("tau2"), f("tau3")], "dtau": [f("dtau1"), f("dtau2"), f("dtau3")],
            "I": [f("I1"), f("I2"), f("I3")], "dI": [f("dI1"), f("dI2"), f("dI3")],
            "BG": f("BG"), "dBG": f("dBG"), "fit": f("stat_red"), "total": f("total_counts"),
            "bg_tail": f("bg_data_mean"),
            "irf": [(f("fwhm1"), f("w1"), f("shift1")), (f("fwhm2"), f("w2"), f("shift2"))],
        }
    return rows


def published(kind, level):
    t = (T8 if kind == "exp" else T11)[level]
    return {"tau": [t[0][0] / 1e3, t[2][0] / 1e3, t[4][0] / 1e3], "dtau": [t[0][1] / 1e3, t[2][1] / 1e3, t[4][1] / 1e3],
            "I": [t[1][0], t[3][0], t[5][0]], "dI": [t[1][1], t[3][1], t[5][1]], "BG": np.nan, "dBG": np.nan}


def poisson_without_empty_channels(kind, level, start):
    """Poisson fit of one spectrum with the channels that hold zero counts left out."""
    from pals.config import load_config
    from pals.fit import run_lm_refinement
    from pals.model import residuals_active, set_statistic
    from pals.parameters import build_params_from_config
    from pals.preprocess import load_spectrum_file, prepare_fit_arrays

    set_statistic("poisson")
    cfg = load_config(HERE / ("pals_tin_measured_2gauss.ini" if kind == "exp" else "pals_tin_simulated_1gauss.ini"))
    cfg["bounds"]["tau_max"] = "10.0"
    cfg["fit"]["statistic"] = "poisson"
    _, counts, meta = load_spectrum_file(HERE / "LT10_input" / f"Sn_{kind}_{level}.txt", use_header_metadata=True)
    counts = np.asarray(counts)
    dt = float(meta["dt"])
    peak = int(np.argmax(counts)) + 1
    t, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=WINDOW[0], peak_channel=peak,
                                     end_channel=WINDOW[1], min_dy=1.0)
    empty = int(np.sum(y == 0))
    keep = y > 0
    t, y, dy, n = t[keep], y[keep], dy[keep], int(keep.sum())
    params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
    ia = np.asarray(ia)
    lab = {l: i for i, l in enumerate(labels)}
    best = None
    for tau3 in (start["tau"][2], 6.0, 9.0):
        p = np.array(params, dtype=float)
        for j in range(3):
            p[lab[f"tau_sample_{j + 1}"]] = start["tau"][j]
            p[lab[f"I_sample_{j + 1}"]] = start["I"][j]
        p[lab["tau_sample_3"]] = tau3
        for j in range(k_g):
            fw, w, sh = start["irf"][j]
            p[lab[f"FWHM_p_{j + 1}"]], p[lab[f"omega_p_{j + 1}"]], p[lab[f"Delta_p_{j + 1}"]] = fw, w, sh
        p[lab["BG"]] = start["BG"]
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            q, sig, _, _ = run_lm_refinement(p, ia, t, y, dy, n, dt, k_s, k_0, k_g, cfg)
        obj = float(np.sum(residuals_active(q[ia == 1], q, ia, t, y, dy, n, dt, k_s, k_0, k_g) ** 2))
        if best is None or obj < best[0]:
            best = (obj, q, sig)
    _, q, sig = best
    taus = [q[lab[f"tau_sample_{j + 1}"]] for j in range(3)]
    o = np.argsort(taus)
    return {"tau": [taus[j] for j in o], "dtau": [sig[lab[f"tau_sample_{j + 1}"]] for j in o],
            "I": [q[lab[f"I_sample_{j + 1}"]] for j in o], "dI": [sig[lab[f"I_sample_{j + 1}"]] for j in o],
            "BG": q[lab["BG"]], "dBG": sig[lab["BG"]], "empty_channels": empty}


def main():
    ours = our_fits()
    rows, table = [], []
    data = {}
    for kind in ("exp", "sim"):
        for level in LEVELS:
            chi2, pois = ours[(kind, level, "neyman")], ours[(kind, level, "poisson")]
            lt = lt10_fit(kind, level)
            noz = poisson_without_empty_channels(kind, level, pois)
            entries = []
            if kind == "sim":
                entries.append(("true", {"tau": [T10[0] / 1e3, T10[2] / 1e3, T10[4] / 1e3], "dtau": [np.nan] * 3,
                                         "I": [T10[1], T10[3], T10[5]], "dI": [np.nan] * 3,
                                         "BG": pois["bg_tail"], "dBG": np.nan}, "background: mean of the last 2000 channels"))
            entries += [("published", published(kind, level), "DQuickLTFit, Table 8" if kind == "exp" else "DQuickLTFit, Table 11"),
                        ("chi2", chi2, "fitPALSpectra, chi2 with data weights"),
                        ("poisson", pois, "fitPALSpectra, Poisson likelihood")]
            if lt:
                note = f"LT10 {lt['file']}, Fit {lt['fit']:.4f}" + ("" if lt["ordered"] else "; components out of order, uncertainties not used")
                entries.append(("LT10", lt, note))
            for name in LT10_OTHER_STARTS.get((kind, level), []):
                p = HERE / "LT10_input" / name
                if p.exists():
                    o = read_lt10(p)
                    entries.append(("LT10, other start", o, f"LT10 {o['file']}, Fit {o['fit']:.4f}"))
            entries.append(("poisson, empty channels left out", noz,
                            f"{noz['empty_channels']} of {WINDOW[1] - WINDOW[0] + 1} channels empty"))
            data[(kind, level)] = {"entries": entries, "total": pois["total"]}
            for src, e, note in entries:
                rows.append([kind, level, src] + [x for j in range(3) for x in (e["tau"][j], e["dtau"][j])]
                            + [x for j in range(3) for x in (e["I"][j], e["dI"][j])] + [e["BG"], e["dBG"], note])

    with open(HERE / "lt10_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "level", "source", "tau1_ns", "dtau1", "tau2_ns", "dtau2", "tau3_ns", "dtau3",
                    "I1", "dI1", "I2", "dI2", "I3", "dI3", "BG", "dBG", "note"])
        for r in rows:
            w.writerow([f"{x:.6g}" if isinstance(x, (float, np.floating)) and np.isfinite(x) else ("" if isinstance(x, (float, np.floating)) else x) for x in r])

    def fmt(x, dx, scale=1.0, nd=3):
        if not np.isfinite(x):
            return "–"
        s = f"{x * scale:.{nd}f}"
        return s + (f" ± {dx * scale:.{nd}f}" if np.isfinite(dx) else "")

    lines = ["| Spectrum | Source | τ1 (ps) | τ2 (ps) | τ3 (ns) | I3 (%) | Background |", "|---|---|---|---|---|---|---|"]
    for (kind, level), d in data.items():
        for src, e, note in d["entries"]:
            lines.append(f"| Sn_{kind}_{level} | {src} | {fmt(e['tau'][0], e['dtau'][0], 1e3, 1)} | {fmt(e['tau'][1], e['dtau'][1], 1e3, 1)} | "
                         f"{fmt(e['tau'][2], e['dtau'][2], 1, 2)} | {fmt(e['I'][2], e['dI'][2], 100, 2)} | {fmt(e['BG'], e['dBG'], 1, 2)} |")
    (HERE / "lt10_comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    make_figure(data)


def make_figure(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    style = {  # fixed categorical order of the palette; marker shape as second encoding
        "poisson": dict(color="#257de0", marker="o", label="fitPALSpectra, Poisson", dx=-0.075),
        "chi2": dict(color="#00b894", marker="s", label="fitPALSpectra, $\\chi^2$", dx=-0.025),
        "LT10": dict(color="#f47230", marker="^", label="LT10", dx=0.025),
        "published": dict(color=INK2, marker="D", label="published (DQuickLTFit)", dx=0.075, mfc="white"),
    }
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titlecolor": INK})
    fig, axes = plt.subplots(2, 3, figsize=(7.3, 4.6), sharex=True)
    panels = [("τ$_3$ (ns)", lambda e, d: (e["tau"][2], e["dtau"][2])),
              ("I$_3$ (%)", lambda e, d: (100 * e["I"][2], 100 * e["dI"][2])),
              ("background per 10$^6$ counts\n(counts per channel)", lambda e, d: (e["BG"] / (d["total"] / 1e6), e["dBG"] / (d["total"] / 1e6)))]
    for r, kind in enumerate(("exp", "sim")):
        for c, (ylabel, get) in enumerate(panels):
            ax = axes[r, c]
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if kind == "sim":
                xs, ys = [], []
                for level in LEVELS:
                    d = data[(kind, level)]
                    true = [e for src, e, _ in d["entries"] if src == "true"][0]
                    xs.append(MCOUNTS[level])
                    ys.append(get(true, d)[0])
                ax.plot(xs, ys, ls="--", color=INK, lw=0.9, zorder=1, label="true value")
            for src, st in style.items():
                xs, ys, es = [], [], []
                for level in LEVELS:
                    d = data[(kind, level)]
                    e = [e for s_, e, _ in d["entries"] if s_ == src]
                    if not e:
                        continue
                    y, dy = get(e[0], d)
                    if not np.isfinite(y):
                        continue
                    xs.append(MCOUNTS[level] + st["dx"])
                    ys.append(y)
                    es.append(dy if np.isfinite(dy) else 0.0)
                ax.errorbar(xs, ys, yerr=es, fmt=st["marker"], color=st["color"], mfc=st.get("mfc", st["color"]),
                            mec=st["color"], ms=4.2, lw=0.9, elinewidth=0.8, capsize=0, label=st["label"], zorder=3)
                if src == "LT10":
                    for level in LEVELS:  # LT10 runs from other start values (500k measured)
                        d = data[(kind, level)]
                        for s_, e, _ in d["entries"]:
                            if s_ == "LT10, other start":
                                ax.plot(MCOUNTS[level] + st["dx"], get(e, d)[0], st["marker"], color=st["color"],
                                        mfc="white", ms=4.2, zorder=3)
            if c == 0:
                ax.set_ylabel(("Measured" if kind == "exp" else "Simulated") + "\n" + ylabel)
            else:
                ax.set_ylabel(ylabel)
            if r == 1:
                ax.set_xlabel("counts in the spectrum (10$^6$)")
            ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 2.8])
    axes[0, 0].set_ylim(0, 11)
    axes[1, 0].set_ylim(0, 6)
    for r in (0, 1):
        axes[r, 1].set_ylim(0, 1.6)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"lt10_comparison.{ext}", dpi=300)
    print("figure: lt10_comparison.png / .pdf")


if __name__ == "__main__":
    main()
