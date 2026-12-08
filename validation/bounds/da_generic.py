"""DA + TRF (the paper's method for Tables 1 and 2) with generic bounds tau 0.05-10 ns, FWHM 0.1-0.5 ns; three seeds each."""
import contextlib, io, json, sys, time, warnings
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
for spec, ini, published in (("simulated_spectrum_1", "table1_generic.ini", 1475.01), ("simulated_spectrum_W", "tableW_generic.ini", 1479.95)):
    _, counts, meta = load_spectrum_file(root / "data" / f"{spec}.txt", use_header_metadata=True)
    counts = np.asarray(counts, float); dt = float(meta["dt"])
    t, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=2980, peak_channel=3000, end_channel=4500, min_dy=1.0)
    for seed in (1, 2, 3):
        cfg = load_config(here / ini); cfg["fit"]["method"] = "dual_annealing"; cfg["fit"]["seed"] = str(seed)
        params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
        t0 = time.time()
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            pc, _, _ = fit_augmented_lagrangian(params, ia, t, y, dy, n, dt, k_s, k_0, k_g, cfg)
            p, sig, _, _ = run_lm_refinement(pc, ia, t, y, dy, n, dt, k_s, k_0, k_g, cfg)
        chi = float(np.sum(residuals_active(p[ia == 1], p, ia, t, y, dy, n, dt, k_s, k_0, k_g) ** 2))
        _, bnds = build_bounds_from_config(cfg, k_s, k_0, k_g, ia)
        atb = [l for l, v, (lo, hi) in zip(np.array(labels)[ia == 1], p[ia == 1], bnds) if min(abs(v - lo), abs(v - hi)) < 1e-6 * max(1, abs(lo), abs(hi))]
        v = dict(zip(labels, p)); taus = sorted([v["tau_sample_1"], v["tau_sample_2"]])
        print(f"{spec} DA seed {seed}: chi2 {chi:.2f} (published {published}), tau {taus[0]*1e3:.1f}/{taus[1]*1e3:.1f} ps, "
              f"FWHM {v['FWHM_p_1']*1e3:.1f} ps, at bound: {atb or 'none'} ({time.time() - t0:.0f} s)", flush=True)
