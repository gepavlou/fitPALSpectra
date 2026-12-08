"""Table 2 spectrum: does the published solution depend on the lifetime bound? DA + TRF with wide bounds (seeded),
NM + TRF with tau_min 0.05 ns, and multi-start TRF with wide bounds."""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]; here = HERE; sys.path.insert(0, str(root / "src"))
from pals.config import load_config
from pals.fit import build_bounds_from_config, fit_augmented_lagrangian, run_lm_refinement
from pals.model import residuals_active, set_statistic
from pals.parameters import build_params_from_config
from pals.preprocess import load_spectrum_file, prepare_fit_arrays
set_statistic("neyman")
_, counts, meta = load_spectrum_file(root / "data" / "simulated_spectrum_W.txt", use_header_metadata=True)
counts = np.asarray(counts, float); dt = float(meta["dt"])
t, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=2980, peak_channel=3000, end_channel=4500, min_dy=1.0)

def run(label, overrides, method, starts=None):
    cfg = load_config(here / "tableW_wide.ini")
    cfg["fit"]["method"] = method
    if method == "dual_annealing": cfg["fit"]["seed"] = "1"
    for k, v in overrides.items(): cfg["bounds"][k] = v
    params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
    best = None; t0 = time.time()
    for st in (starts or [None]):
        p0 = np.array(params, float)
        if st is not None:
            for k, v in st.items(): p0[labels.index(k)] = v
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if method == "trf":
                p, sig, _, _ = run_lm_refinement(p0, ia, t, y, dy, n, dt, k_s, k_0, k_g, cfg)
            else:
                import contextlib, io
                with contextlib.redirect_stdout(io.StringIO()):
                    pc, _, _ = fit_augmented_lagrangian(p0, ia, t, y, dy, n, dt, k_s, k_0, k_g, cfg)
                p, sig, _, _ = run_lm_refinement(pc, ia, t, y, dy, n, dt, k_s, k_0, k_g, cfg)
        chi = float(np.sum(residuals_active(p[ia == 1], p, ia, t, y, dy, n, dt, k_s, k_0, k_g) ** 2))
        _, bnds = build_bounds_from_config(cfg, k_s, k_0, k_g, ia)
        atb = [l for l, v, (lo, hi) in zip(np.array(labels)[ia == 1], p[ia == 1], bnds) if min(abs(v - lo), abs(v - hi)) < 1e-6 * max(1, abs(lo), abs(hi))]
        if best is None or chi < best[0]: best = (chi, p, labels, atb)
    chi, p, labels, atb = best
    v = dict(zip(labels, p)); taus = sorted([v["tau_sample_1"], v["tau_sample_2"]])
    print(f"{label:44s} chi2 {chi:8.2f}  tau {taus[0]*1e3:6.1f}/{taus[1]*1e3:6.1f} ps  FWHM {v['FWHM_p_1']*1e3:5.1f} ps  "
          f"at bound: {atb or 'none'}  ({time.time() - t0:.0f} s)", flush=True)

rng = np.random.default_rng(7)
starts = [{"tau_sample_1": a, "tau_sample_2": b} for a, b in np.exp(rng.uniform(np.log(0.05), np.log(2.0), (20, 2)))]
run("NM + TRF, tau 0.05-50 ns", {"tau_min": "0.05"}, "nelder-mead")
run("multi-start TRF (20 starts), tau 0.01-50 ns", {}, "trf", starts)
run("DA + TRF (seed 1), tau 0.01-50 ns", {}, "dual_annealing")
