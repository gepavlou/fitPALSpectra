# Start-value test on the tin spectra (Section 6.2, Appendices A and D)

Fits each of the twelve tin spectra of Petschke et al., Data in Brief 22 (2019) 16-29 (six measured, six
simulated) many times, with both fit statistics:

- **trf**: TRF least squares alone, from 100 random starts (50 "physics" and 50 "all", see the script header)
- **nm**: Nelder-Mead followed by TRF, from the same 100 random starts
- **da**: dual annealing followed by TRF, with 20 different seeds

That is 5280 fits in total. The upper lifetime bound is raised to 10 ns. Every other setting is that of the tin
benchmark (`configs/`). `pals/` is the package with which the study was run and `spectra/` holds the twelve
spectra, so the folder can be copied to another computer and run there on its own. The fitting code in `pals/` is
identical to fitPALSpectra 1.0.0. The package predates the bound warning that 1.0.0 adds to the reports, and its
record of the library versions also lists seaborn. The study marks parameters on a bound itself (`at_bound` in
the results).

## Running

1. Set up Python once (Python 3.9 or newer):

       python3 -m venv venv
       venv/bin/pip install -r requirements.txt

2. Quick check, about 2 minutes. It runs 8 short fits and ends with "The setup works" and a time estimate:

       venv/bin/python run_start_value_test.py --test

3. Full run, in the background:

       nohup venv/bin/python run_start_value_test.py --workers 120 > run.log 2>&1 &

   `--workers` is the number of fits running at the same time, and the fits run at low priority (`--nice 10`).
   `tail -n 3 run.log` shows the progress. A stopped run can be restarted with the same command, and finished
   fits are skipped.

4. `venv/bin/python run_start_value_test.py --summary` prints how often each method found the best solution,
   also during the run. `python3 analyze_start_value_test.py` writes `start_value_summary.csv` and
   `start_value_misses.csv`.

The published run used 120 workers on a 128-thread Linux computer (Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3)
and took 160 minutes. Its results are in `start_value_results.jsonl`, `start_value_run_info.json`, and
`run.log`.
