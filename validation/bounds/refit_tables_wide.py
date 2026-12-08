"""Refit the Table 1 and Table 2 spectra with wide bounds (Nelder-Mead + TRF) and compare with the published fits (fit.json)."""
import json, sys, warnings
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]; here = HERE
sys.path.insert(0, str(root / "src"))
from pals.config import load_config
from pals.fit import build_bounds_from_config, fit_augmented_lagrangian, run_lm_refinement
from pals.model import set_statistic
from pals.parameters import build_params_from_config
from pals.preprocess import load_spectrum_file, prepare_fit_arrays

for spec, outdir, ini in (("simulated_spectrum_1", "simulated_spectrum_1_20260606_221015", "table1_wide.ini"),
                          ("simulated_spectrum_W", "simulated_spectrum_W_20260607_024532", "tableW_wide.ini")):
    cfg = load_config(here / ini)
    cfg["fit"]["method"] = "nelder-mead"
    set_statistic("neyman")
    _, counts, meta = load_spectrum_file(root / "data" / f"{spec}.txt", use_header_metadata=True)
    counts = np.asarray(counts, float); dt = float(meta["dt"])
    t, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=2980, peak_channel=3000, end_channel=4500, min_dy=1.0)
    params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_c, _, _ = fit_augmented_lagrangian(params, ia, t, y, dy, n, dt, k_s, k_0, k_g, cfg)
        p, sig, _, _ = run_lm_refinement(p_c, ia, t, y, dy, n, dt, k_s, k_0, k_g, cfg)
    _, bnds = build_bounds_from_config(cfg, k_s, k_0, k_g, ia)
    at_b = [l for l, v, (lo, hi) in zip(np.array(labels)[ia == 1], p[ia == 1], bnds) if min(abs(v - lo), abs(v - hi)) < 1e-6 * max(1, abs(lo), abs(hi))]
    pub = {q["name"]: q for q in json.load(open(root / "outputs" / outdir / "fit.json"))["parameters"]}
    # compare sample components by lifetime order
    def sorted_sample(vals):
        o = np.argsort([vals["tau_sample_1"], vals["tau_sample_2"]])
        return {f"{k}_{i + 1}": vals[f"{k}_{j + 1}"] for i, j in enumerate(o) for k in ("tau_sample", "I_sample")}
    new = dict(zip(labels, p)); newd = dict(zip(labels, sig))
    old = {k: q["value"] for k, q in pub.items()}; oldd = {k: q["error"] for k, q in pub.items()}
    new.update(sorted_sample(new)); old.update(sorted_sample(old))
    worst = max(((abs(new[k] - old[k]) / oldd[k], k) for k in old if pub[k]["fitted"] and oldd[k] > 0), default=(0, "-"))
    print(f"{spec}: at a bound with wide bounds: {at_b or 'none'}; largest change vs published fit: {worst[0]:.3g} sigma ({worst[1]})")
    for k in ("tau_sample_1", "tau_sample_2", "FWHM_p_1", "BG"):
        print(f"   {k:13s} published {old[k]:.5f} +- {oldd[k]:.5f}   wide bounds {new[k]:.5f}")
