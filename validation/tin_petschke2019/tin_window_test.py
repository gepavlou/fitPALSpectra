"""Measured tin spectrum with 2.8 million counts (Petschke et al., Data in Brief 22 (2019) 16-29):
Poisson fits with the fitting window ending at 40 ns (the original analysis), 30 ns and 20 ns.

Shows how the background that falls across the window (Section 5 of the paper) affects the fit. Every fit
runs scripts/run_fit.py in a temporary copy of fitPALSpectra, so the copy given here is not changed. The
output directory of the 40 ns fit is the input of ../figures/fig_tin_fit.py.

    python3 -I tin_window_test.py <fitPALSpectra folder> <mmc2/ED1/specExp_2800k.dat> <out folder>

Needs the packages of fitPALSpectra. Takes a few minutes.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, DAT, OUT = (Path(a).resolve() for a in sys.argv[1:4])
PEAK, END_40NS, DT = 1439, 9481, 0.005          # 1-based peak and last channel of the original window
OUT.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
ini = (HERE / "pals_tin_measured_2gauss.ini").read_text(encoding="utf-8")
assert "statistic = neyman" in ini and f"manual_end_channel   = {END_40NS}" in ini
results = []
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp) / "fitPALSpectra"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", "outputs", "__pycache__"))
    (work / "outputs").mkdir()
    subprocess.run([sys.executable, "-I", str(HERE / "convert_dat.py"), str(DAT),
                    str(work / "data" / "specExp_2800k.txt"), "Sn_exp_2800k", "0.005", "0.205"], check=True, env=env)
    for end_ns in (40, 30, 20):
        end = END_40NS if end_ns == 40 else PEAK + round(end_ns / DT)
        cfg = ini.replace("statistic = neyman", "statistic = poisson").replace(
            f"manual_end_channel   = {END_40NS}", f"manual_end_channel   = {end}")
        (work / "configs" / "pals.ini").write_text(cfg, encoding="utf-8")
        run = subprocess.run([sys.executable, "scripts/run_fit.py"], cwd=work, env=env, capture_output=True,
                             text=True, encoding="utf-8")
        line = next(l for l in run.stdout.splitlines() if l.startswith("Saving outputs to:"))
        src = Path(line.split(":", 1)[1].strip())
        dst = OUT / f"specExp_2800k_poisson_end{end_ns}ns"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        fit = json.load(open(dst / "fit.json", encoding="utf-8"))
        results.append((end_ns, {p["name"]: (p["value"], p["error"]) for p in fit["parameters"]}, fit["chi2_red"]))
        print(f"window end {end_ns} ns (channel {end}): reduced deviance {fit['chi2_red']:.4f} -> {dst.name}")

ref = results[0][1]
names = [("tau_sample_1", 1e3, "tau1 (ps)"), ("tau_sample_2", 1e3, "tau2 (ps)"), ("tau_sample_3", 1, "tau3 (ns)"),
         ("I_sample_1", 100, "I1 (%)"), ("I_sample_2", 100, "I2 (%)"), ("I_sample_3", 100, "I3 (%)"),
         ("FWHM_p_2", 1e3, "FWHM main (ps)"), ("FWHM_p_1", 1e3, "FWHM wide (ps)"), ("omega_p_1", 100, "weight wide (%)"),
         ("Delta_p_2", 1e3, "shift main (ps)"), ("BG", 1, "background")]
rows = ["parameter," + ",".join(f"end_{e}ns,err_{e}ns,change_in_40ns_sigma_{e}ns" for e, _, _ in results)]
print(f"\n{'parameter':16s}" + "".join(f"{f'end {e} ns':>32s}" for e, _, _ in results))
for key, s, lab in names:
    cells, csvc = [], []
    for e, p, _ in results:
        v, d = p[key]
        z = (v - ref[key][0]) / ref[key][1]
        cells.append(f"{v * s:12.3f} +- {d * s:7.3f} ({z:+5.2f} sigma)")
        csvc += [f"{v * s:.6g}", f"{d * s:.6g}", f"{z:+.3f}"]
    print(f"{lab:16s}" + "".join(f"{c:>32s}" for c in cells))
    rows.append(lab + "," + ",".join(csvc))
(OUT / "tin_window_test.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
print("\nwritten", OUT / "tin_window_test.csv")
