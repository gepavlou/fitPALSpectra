#!/usr/bin/env python3
"""
Regenerate the two example fits of the paper (Table 1: simulated_spectrum_1, Table 2: simulated_spectrum_W)
with the final fitPALSpectra version, so the repository's example output folders record the settings and
software versions the revised paper describes (bounds check, environment.json).

  python3 regenerate_examples.py [path to fitPALSpectra] [--statistic neyman|poisson]
                                 [--method dual_annealing|nelder-mead] [--seed N]

Table 1 uses the archived configuration of the published fit (the oldest simulated_spectrum_1_* folder in
outputs/); Table 2 uses the shipped configs/pals.ini. Both keep their published bounds (the generic-bounds
tests are in validation/bounds_rerun/). configs/pals.ini is swapped in turn and always restored. Prints the
new output folders and how they compare with the published tables (chi2 statistic only).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLISHED = {"simulated_spectrum_1": {"chi2_red": 0.9755, "tau_sample_1": 0.1523, "tau_sample_2": 0.5058,
                                      "FWHM_p_1": 0.2694, "BG": 99.37},
             "simulated_spectrum_W": {"chi2_red": 0.9788, "tau_sample_1": 0.1117, "tau_sample_2": 0.3521,
                                      "FWHM_p_1": 0.2693, "BG": 99.38}}


def set_option(text, key, value, section=None):
    pat = rf"(?m)^(\s*{re.escape(key)}\s*=\s*)[^\n;#]*"
    if re.search(pat, text):
        return re.sub(pat, rf"\g<1>{value}", text, count=1)
    assert section, f"{key} missing"
    return re.sub(rf"(?m)^\[{section}\]\s*$", f"[{section}]\n{key} = {value}", text, count=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=str(HERE.parent))
    ap.add_argument("--statistic", choices=["neyman", "poisson"], default="neyman")
    ap.add_argument("--method", choices=["dual_annealing", "nelder-mead"], default=None)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    root = Path(a.root)
    cfg_path = root / "configs" / "pals.ini"
    shipped = cfg_path.read_text(encoding="utf-8")
    shipped_bytes = cfg_path.read_bytes()   # restored byte for byte (Windows would otherwise write CRLF)
    archived1 = sorted((root / "outputs").glob("simulated_spectrum_1_*/pals_used.ini"))[0].read_text(encoding="utf-8")
    examples = {"simulated_spectrum_1": archived1, "simulated_spectrum_W": shipped}
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")   # UTF-8 pipe: paths with Greek letters on Windows
    results = {}
    try:
        for name, text in examples.items():
            text = set_option(text, "statistic", a.statistic, "fit")
            if a.method:
                text = set_option(text, "method", a.method, "fit")
            if a.seed is not None:
                text = set_option(text, "seed", str(a.seed), "fit")
            cfg_path.write_text(text, encoding="utf-8")
            run = subprocess.run([sys.executable, str(root / "scripts" / "run_fit.py")], cwd=root, env=env,
                                 capture_output=True, text=True, encoding="utf-8")
            m = re.search(r"Saving outputs to:\s*(.+)", run.stdout)
            if run.returncode != 0 or not m:
                print(run.stdout[-2000:], run.stderr[-2000:])
                raise SystemExit(f"{name}: run_fit.py failed")
            out = Path(m.group(1).strip())
            results[name] = out
            fit = json.loads((out / "fit.json").read_text(encoding="utf-8"))
            vals = {p["name"]: p["value"] for p in fit["parameters"]}
            line = f"{name}: {out.name}  chi2_red {fit['chi2_red']:.4f}"
            if a.statistic == "neyman":
                pub = PUBLISHED[name]
                line += f" (published {pub['chi2_red']})"
                line += "".join(f", {k} {vals[k]:.4f} (published {pub[k]})" for k in ("tau_sample_1", "tau_sample_2", "FWHM_p_1", "BG"))
            line += f"; parameters on a bound: {fit.get('parameters_at_bounds') or 'none'}"
            print(line)
    finally:
        cfg_path.write_bytes(shipped_bytes)
    print("configs/pals.ini restored. New example folders:", ", ".join(str(p.name) for p in results.values()))


if __name__ == "__main__":
    main()
