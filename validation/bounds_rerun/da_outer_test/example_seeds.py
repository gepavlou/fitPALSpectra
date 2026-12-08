"""Shipped example (Table 2 spectrum, configs/pals.ini with its published bounds): dual annealing + TRF for
several seeds, one JSON line per seed.

    python3 example_seeds.py <fitPALSpectra folder> <bounds_rerun folder> <seed> [<seed> ...]
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

repo, bundle, seeds = Path(sys.argv[1]), Path(sys.argv[2]), [int(s) for s in sys.argv[3:]]
root = Path(tempfile.mkdtemp())
(root / "configs").mkdir()
(root / "data").mkdir()
shutil.copy(repo / "configs" / "pals.ini", root / "configs" / "tableW_generic.ini")   # name expected by table_fits
shutil.copy(bundle / "data" / "simulated_spectrum_W.txt", root / "data")
sys.path[:0] = [str(repo / "src"), str(bundle)]
import table_fits as TF
TF.init_worker(str(root))
for seed in seeds:
    r = TF.fit_table(("table2", "da", seed, "neyman"))
    print(json.dumps({"seed": seed, "stat": round(r.get("stat", -1), 3), "at_bound": r.get("at_bound"),
                      "tau": sorted(round(r["values"][k], 4) for k in ("tau_sample_1", "tau_sample_2")),
                      "runtime_s": r["runtime_s"]}), flush=True)
