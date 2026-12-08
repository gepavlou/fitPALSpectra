#!/usr/bin/env python3
"""
Write Monte Carlo realisations of the Table 1 spectrum as LT10 input files (reviewer R12).

The spectra are the first realisations of scenario A of ../monte_carlo/mc_study.py (same generator, same
seeds), so LT10's fits can be compared one by one with the fitPALSpectra fits already stored in
../monte_carlo/mc_results_4000_fits.jsonl. Format as data/simulated_spectrum_1.txt (title, channel width,
key value, FWHM guess, then the counts, ten per line, CRLF); the key value is the seed, so each row of
LT10's Excel export can be matched to its realisation.

Usage: python3 make_lt10_series.py [path to fitPALSpectra] [number of spectra, default 50]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 50
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE.parent / "monte_carlo"))
from mc_study import TRUTH, expected_spectrum  # noqa: E402


def write_spectrum(path, title, key, counts):
    lines = [title, f"{TRUTH['dt']}", f"{key}", f"{TRUTH['fwhm']}"]
    for i in range(0, len(counts), 10):
        lines.append("\t" + "\t".join(str(int(c)) for c in counts[i:i + 10]) + "\t")
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))


def main():
    mean = expected_spectrum("A")
    # check: seed 12345 reproduces the published Table 1 spectrum count for count
    ref = []
    for line in (ROOT / "data" / "simulated_spectrum_1.txt").read_text().splitlines()[4:]:
        ref += [int(x) for x in line.split()]
    assert np.array_equal(np.random.default_rng(12345).poisson(mean), np.array(ref)), "generator mismatch"
    out = HERE / "spectra"
    out.mkdir(exist_ok=True)
    for seed in range(1, N + 1):
        counts = np.random.default_rng(seed).poisson(mean)
        write_spectrum(out / f"MC_A_seed{seed:03d}.txt", f"MC_A_seed{seed:03d}", seed, counts)
    print(f"wrote {N} spectra to {out}")


if __name__ == "__main__":
    main()
