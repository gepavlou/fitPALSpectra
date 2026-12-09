# Optimizer study and Monte Carlo with wide bounds (Section 6.2, Appendices C and D)

Repeats three studies with wide bounds (lifetimes 0.05-10 ns, Gaussian FWHM 0.1-0.5 ns, prompt shift +-0.2 ns)
and records whether each fit ended on a bound:

| Study | Script | Fits |
|---|---|---|
| Optimizer study: close lifetimes (0.11, 0.19, 0.35 ns) and the spectrum of Table 1. Dual annealing followed by TRF (100 seeds), Nelder-Mead followed by TRF and TRF alone (100 random starts each, two start schemes), both fit statistics | `optimizer_study.py` | 2000 |
| Monte Carlo: scenario A (counts of Table 1) and B (ten times fewer), 1000 realizations each, both fit statistics | `mc_study.py` | 4000 |
| The two synthetic examples: dual annealing followed by TRF with seeds 1-20 and Nelder-Mead followed by TRF, both fit statistics | `table_fits.py` | 84 |

`src/pals` is the package with which the studies were run. It is identical to fitPALSpectra 1.0.0 except that
its record of the library versions also lists seaborn. `configs/` holds the archived configurations of the two
examples with only the bounds widened, and `data/` the two spectra. The studies need Python 3.9 or newer, NumPy,
and SciPy.

## Running

From this folder:

    python3 run_all.py --test           # six fits, about 2 minutes, all should report ok=True
    python3 run_all.py > run.log 2>&1   # all 6084 fits
    python3 run_all.py --summary        # number of finished fits, at any time
    python3 analyze_rerun.py            # summaries and figures in results/

By default `run_all.py` uses one worker per CPU minus 8. A stopped run can be restarted with the same command,
and finished fits are skipped. The published run used 120 workers on a 128-thread Linux computer (Python
3.10.12, NumPy 2.2.6, SciPy 1.15.3) and took 28 minutes.

## Output

`results/opt.jsonl`, `results/mc.jsonl`, and `results/table.jsonl` hold one fit per line, with the fit
statistic, the parameters and their uncertainties, the starting values where they were random, the run time,
and `at_bound`. `results/run_info.json` records the versions and the run time. `analyze_rerun.py` writes
`analysis_output.txt`, `tables_summary.md`, `opt_outcomes.csv`, `opt_summary.csv`, `mc_generic_summary.csv`,
and the figures. `opt_outcomes.csv` uses the success criterion of the paper (within 1 of the best value) and
`opt_summary.csv` a stricter one (within 0.1).

`da_outer_test/` records every augmented-Lagrangian pass of a dual-annealing run on the spectrum of Table 1
that missed the minimum.
