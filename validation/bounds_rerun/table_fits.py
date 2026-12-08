"""Tables 1 and 2 of the paper refitted with the generic bounds: dual annealing + TRF with seeds 1-20, and
Nelder-Mead + TRF from the configuration's start values, each with both fit statistics.
Run through run_all.py."""
import contextlib
import io
import time
import warnings
from pathlib import Path

import numpy as np

_ROOT = None
SPECTRA = {"table1": ("simulated_spectrum_1.txt", "table1_generic.ini"),
           "table2": ("simulated_spectrum_W.txt", "tableW_generic.ini")}
WINDOW = (2980, 3000, 4500)


def init_worker(root):
    global _ROOT
    _ROOT = Path(root)


def fit_table(job):
    table, method, seed, statistic = job
    from pals.config import load_config
    from pals.fit import fit_augmented_lagrangian, parameters_at_bounds, run_lm_refinement
    from pals.model import residuals_active, set_statistic
    from pals.parameters import build_params_from_config
    from pals.preprocess import load_spectrum_file, prepare_fit_arrays

    spec, ini = SPECTRA[table]
    cfg = load_config(_ROOT / "configs" / ini)
    cfg["fit"]["statistic"] = statistic
    set_statistic(statistic)
    if method == "da":
        cfg["fit"]["method"] = "dual_annealing"
        cfg["fit"]["seed"] = str(seed)
    else:
        cfg["fit"]["method"] = "nelder-mead"
    _, counts, meta = load_spectrum_file(str(_ROOT / "data" / spec), use_header_metadata=True)
    counts = np.asarray(counts, float)
    dt = float(meta["dt"])
    start, peak, end = WINDOW
    t, y, dy, n = prepare_fit_arrays(counts, dt=dt, start_channel=start, peak_channel=peak,
                                     end_channel=end, min_dy=1.0)
    params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)
    rec = {"table": table, "method": method, "seed": seed, "statistic": statistic}
    t0 = time.time()
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            p_c, _, _ = fit_augmented_lagrangian(params, ia, t, y, dy, n, dt, k_s, k_0, k_g, cfg)
            p, sig, _, _ = run_lm_refinement(p_c, ia, t, y, dy, n, dt, k_s, k_0, k_g, cfg)
    except Exception as exc:                            # record, never crash the run
        rec.update(ok=False, error=repr(exc), runtime_s=round(time.time() - t0, 1))
        return rec
    stat = float(np.sum(residuals_active(p[ia == 1], p, ia, t, y, dy, n, dt, k_s, k_0, k_g) ** 2))
    rec.update(ok=True, stat=stat, dof=int(n - ia.sum()), runtime_s=round(time.time() - t0, 1),
               at_bound=parameters_at_bounds(p, ia, labels, cfg, k_s, k_0, k_g),
               values={str(l): float(v) for l, v in zip(labels, p)},
               errors={str(l): float(e) for l, e in zip(labels, sig)})
    return rec
