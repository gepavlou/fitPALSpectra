# Changelog

## 1.0.1 (2026-12)

### Fixed

- `outputs/all_fits_summary.csv` matches its columns by parameter name. A fit with a different set of parameters, for example a two-Gaussian resolution function after a one-Gaussian fit, was appended by position and could land under the wrong headings. A parameter that is not yet in the file now adds a column.
- `validation/figures/build_rows.py` gives the times in Table D.2 of the paper as the median over all individual fits. It took the upper of the six per-spectrum medians before.

## 1.0.0 (2026-12)

Changes made while revising the manuscript submitted to Nuclear Instruments and Methods in Physics Research A.

### Added

- `statistic` option in `[fit]`: `neyman` (chi-square with data weights max(sqrt(y), 1), the original behaviour and default) or `poisson` (Poisson maximum likelihood through the deviance), which avoids the bias of data-weighted chi-square at low counts.
- `seed` option in `[fit]` for reproducible dual-annealing runs.
- `pyproject.toml`: `pip install .` installs the `pals` package. The scripts in `scripts/` still run without installation.
- `environment.json` in every output directory, and a software line in `fit.txt`, with the versions of fitPALSpectra, Python and the libraries used.
- `pals.__version__`, `lifetime_order_permutation()` and `software_versions()`.
- Parameters that end on a bound are reported: a warning on screen and in `fit.txt`, and `parameters_at_bounds` in `fit.json` (`parameters_at_bounds()` in `pals.fit`). Their uncertainties are not valid.
- `validation/`: scripts, configurations, input spectra and results of the validation studies in the revised manuscript, with a README that maps each folder to the sections, tables and figures of the paper.
- `CITATION.cff` with the citation metadata of the software and the preprint.

### Changed

- The TRF least-squares refinement now runs after every coarse fit, so the uncertainties, covariance and correlation matrices are always computed and written. The `use_lm_refinement` option is no longer used.
- Fit results list the source and the sample components in order of increasing lifetime, the ordering of `sort_components_by_lifetime()`, which was previously unused; intensities, fit flags, uncertainties and matrix rows/columns are reordered with them.

### Removed

- seaborn is no longer listed as a requirement. The code never imported it.

### Fixed

- Nelder--Mead now receives the parameter bounds in the augmented-Lagrangian path too, which removes overflow warnings from unphysical trial points.
- A trial point whose model shape is zero inside the fitting window (possible during dual annealing) gives a background-only model instead of stopping the fit with `ZeroDivisionError`.

## Initial version (2026-06)

Version described in the arXiv preprint (arXiv:2606.12157) and in the submitted manuscript.
