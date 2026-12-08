# fitPALSpectra

`fitPALSpectra` is an open-source Python workflow for simulating, fitting, plotting, and reporting positron annihilation lifetime spectroscopy (PALS) spectra. It fits multi-component lifetime models convolved with a Gaussian detector-resolution function, supports source corrections and constrained optimization, and exports machine-readable results for reproducible downstream analysis.

The project is configuration-driven: users edit the working configuration files in `configs/`, run the scripts in `scripts/`, and inspect timestamped outputs in `outputs/`.

## Main Features

- Analytic channel-integrated exponential--Gaussian response model.
- Configurable source, sample, detector-resolution, background, and fitting-window parameters.
- Local and global optimization through Nelder--Mead, Powell, and dual annealing (reproducible with an optional seed).
- Choice of fit statistic: chi-square with data weights (default) or Poisson maximum likelihood, which avoids the bias of data-weighted chi-square at low counts.
- Optional augmented-Lagrangian equality constraints for normalized intensities, source/sample fractions, and Gaussian IRF weights.
- Bounded trust-region-reflective (TRF) least-squares refinement of every fit, with uncertainties, covariance and correlation exports.
- Results reported with the source and sample components in order of increasing lifetime.
- Static plots, interactive HTML plots, text reports, CSV summaries, and JSON outputs; the software versions are recorded with every run.
- Synthetic spectrum generation with Poisson or noiseless count models.

## Repository Layout

```text
fitPALSpectra/
├── configs/
│   ├── pals.ini          # working configuration for fitting
│   └── simulate.ini      # working configuration for simulation
├── data/                 # spectra read by scripts/run_fit.py
├── outputs/              # timestamped fit and simulation outputs
├── LT10_Results/         # LT10 analyses of the two example spectra
├── scripts/
│   ├── run_fit.py        # main fitting workflow
│   └── run_simulation.py # synthetic spectrum generator
├── src/pals/             # library code
├── validation/           # scripts and results of the manuscript's validation studies
├── pyproject.toml        # package metadata (pip install .)
├── requirements.txt
├── CHANGELOG.md
├── CITATION.cff          # citation metadata
├── README.md
└── LICENSE
```

## Installation

Use Python 3 with NumPy, SciPy, Matplotlib, pandas, and Plotly installed. From the repository root, install the listed requirements with:

```bash
python -m pip install -r requirements.txt
```

The scripts add `src/` to `sys.path` at runtime, so the package does not need to be installed before running the bundled workflows. To use the library from your own code, install it from the repository root with:

```bash
python -m pip install .
```

which installs the `pals` package and its dependencies (add `-e` for an editable install).

fitPALSpectra requires Python 3.9 or newer. Version 1.0.0 has been tested with Python 3.9.25 and the oldest supported libraries (NumPy 1.24.4, SciPy 1.10.1, Matplotlib 3.7.5, pandas 2.0.3, Plotly 5.15.0), with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, pandas 3.0.5 and Plotly 7.2.0, and on Windows 11 with Python 3.14.2, NumPy 2.3.5, SciPy 1.16.3, Matplotlib 3.10.8, pandas 2.3.3 and Plotly 6.6.0. Every run writes the versions it used to `environment.json` in its output directory.

## Configuration Model

The workflow uses fixed working configuration filenames:

- `configs/pals.ini` for fitting.
- `configs/simulate.ini` for simulation.

These files are edited in place for the run being prepared. Reproducibility is preserved by copying the exact configuration used for each run into the timestamped output directory:

- Fitting runs save `pals_used.ini`.
- Simulation runs save `simulate_used.ini`.

For an archived result, the corresponding `pals_used.ini` or `simulate_used.ini` is the authoritative record of the parameters used in that run, and `environment.json` records the software versions. To rerun an archived case, copy the saved configuration back to the fixed working filename, or reproduce its settings manually in the fixed working configuration file.

Example:

```bash
cp outputs/simulated_spectrum_1_20261207_162455/pals_used.ini configs/pals.ini
python scripts/run_fit.py
```

Because some optimization workflows use stochastic global search, reruns can produce small numerical differences unless all random choices and software versions are controlled; set `seed` in the `[fit]` section to make dual-annealing runs reproducible. Archived output directories contain the exact results reported for those runs.

## Running a Fit

1. Put the spectrum file in `data/`.
2. Edit `configs/pals.ini`.
3. Set `general.data_file` to the spectrum filename, for example:

```ini
[general]
data_file = simulated_spectrum_1.txt
```

4. Select the fitting window, model components, active parameters, bounds, constraints, and optimizer settings in `configs/pals.ini`. In the `[fit]` section, `method` selects the coarse optimizer (`nelder-mead`, `powell` or `dual_annealing`), `statistic` the fit statistic (`neyman`, chi-square with data weights max(sqrt(y), 1), the default; or `poisson`, Poisson maximum likelihood), and `seed` an optional seed for dual annealing. The coarse fit is always followed by the TRF refinement, controlled by `lm_max_nfev` and `lm_weight` (the names are historical). Parameters that end on a bound are listed with a warning in `fit.txt` and in `fit.json` (`parameters_at_bounds`), because their uncertainties are not valid. `dual_annealing` needs no start values but searches the whole region set by `[bounds]`, so keep the bounds as narrow as the sample and the detector allow.
5. Run:

```bash
python scripts/run_fit.py
```

Each fit creates a timestamped directory in `outputs/`, named from the input spectrum and run time.

## Fit Outputs

A fitting run writes files such as:

- `pals_used.ini`: exact fitting configuration used for the run.
- `environment.json`: versions of fitPALSpectra, Python, NumPy, SciPy, Matplotlib, pandas and Plotly used for the run.
- `fit.txt`: human-readable fit report, including the fit statistic and the software versions.
- `fit.json`: structured parameter values, uncertainties, fit flags, and chi-square values.
- `curve.txt` and `curve.json`: fitted curve and normalized residuals.
- `covariance.txt` and `covariance.json`: covariance matrix.
- `correlation.txt` and `correlation.json`: correlation matrix.
- `correlation_heatmap_active.png` and `correlation_heatmap_active.pdf`: active-parameter correlation heat map.
- `full.png` and `full.pdf`: full input spectrum.
- `extracted.png` and `extracted.pdf`: selected fitting window.
- `fit.png` and `fit.pdf`: fitted spectrum.
- `fit_interactive_linear.html` and `fit_interactive_log.html`: interactive fit plots.

The file `outputs/all_fits_summary.csv` is also appended with one row per fit.

In all outputs the source and the sample components are listed in order of increasing lifetime, each with its own intensity, so the numbering does not depend on the order of the starting values.

## Running a Simulation

1. Edit `configs/simulate.ini`.
2. Set the simulation name, number of channels, channel width, total signal counts, background, source/sample components, detector-resolution parameters, and noise model.
3. Run:

```bash
python scripts/run_simulation.py
```

The simulator writes a timestamped directory under `outputs/` containing:

- `<simulation_name>.txt`: spectrometer-style synthetic spectrum.
- `truth.json`: exact simulation parameters and derived quantities.
- `simulate_used.ini`: exact simulation configuration used for the run.
- `environment.json`: software versions used for the run.
- `<simulation_name>.png`: plot of the simulated spectrum.

To fit a newly simulated spectrum with `scripts/run_fit.py`, copy the generated spectrum into `data/` or otherwise place the spectrum where `configs/pals.ini` can reference it through `general.data_file`.

## Reproducing the Manuscript Benchmarks

The repository includes the two synthetic spectra and archived fit-output directories used for the manuscript tables and figures:

- Generic synthetic benchmark:
  - Spectrum: `data/simulated_spectrum_1.txt`
  - Archived fit output: `outputs/simulated_spectrum_1_20261207_162455/`
  - Authoritative fit configuration: `outputs/simulated_spectrum_1_20261207_162455/pals_used.ini`
- Tungsten-like synthetic benchmark:
  - Spectrum: `data/simulated_spectrum_W.txt`
  - Archived fit output: `outputs/simulated_spectrum_W_20261207_162723/`
  - Authoritative fit configuration: `outputs/simulated_spectrum_W_20261207_162723/pals_used.ini`

To rerun one of these fits, copy the corresponding `pals_used.ini` into `configs/pals.ini` and run `python scripts/run_fit.py`. A new timestamped output directory will be created; the existing archived directory should be treated as the record of the reported manuscript run.

`python validation/regenerate_examples.py` reruns both fits from their published configurations and compares them with the published tables. The other studies of the manuscript (the tin spectra of Petschke et al., the Monte Carlo tests, the LT10 comparison, and the optimizer, bound and start-value tests) are in `validation/`. Its README lists which folder belongs to which section, table and figure of the paper.

## Notes on Statistical Outputs

The reported reduced chi-square is computed from the data residuals using the active-parameter reporting convention implemented in the fitting script. With `statistic = poisson` the reported value is the Poisson deviance 2 sum[f - y + y ln(y/f)], which plays the same role.

The uncertainties, covariance and correlation matrices are computed for every fit from the Jacobian J of the final TRF refinement, as cov = (J^T J)^-1 chi^2/dof. If constraints are enabled, that residual vector includes both data residuals and scaled equality-constraint residuals.

The resulting uncertainties describe local sensitivity for the selected model, fitting window, weights, bounds, and configuration. They do not include systematic uncertainty from model choice, calibration, source-correction assumptions, or external software comparisons.

## Citation

If you use `fitPALSpectra` in published work, please cite the associated preprint and the software repository:

```bibitem
\bibitem{Pavlou2026fitPALSpectra}
G.~E. Pavlou,
``fitPALSpectra: Python fitting of positron annihilation lifetime spectra,''
arXiv:2606.12157 [physics.comp-ph], 2026.
doi:10.48550/arXiv.2606.12157.
```

```bibtex
@misc{Pavlou2026fitPALSpectra,
  author        = {Pavlou, Georgios E.},
  title         = {{fitPALSpectra}: Python fitting of positron annihilation lifetime spectra},
  year          = {2026},
  eprint        = {2606.12157},
  archivePrefix = {arXiv},
  primaryClass  = {physics.comp-ph},
  doi           = {10.48550/arXiv.2606.12157},
  url           = {https://arxiv.org/abs/2606.12157}
}
```

## License

This project is distributed under the MIT License. See `LICENSE`.
