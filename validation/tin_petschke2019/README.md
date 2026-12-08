# Tin spectra of Petschke et al. (Section 5, Section 6.1, Appendix A)

Measured and pulse-level simulated spectra of annealed 4N tin at six count levels from 0.5 to 2.8 million
counts. See [../README.md](../README.md) for the source and the license. Unpack the supplementary file
`mmc2.zip` of the article first. It gives the folders `mmc2/ED1` (measured spectra and the 60Co prompt curve),
`mmc2/SD1` (simulated spectra), and `mmc2/Conf1`.

From the repository root:

    python3 validation/tin_petschke2019/run_tin_benchmark.py . <mmc2> tin_fits.csv
    python3 validation/tin_petschke2019/compare_tin_with_published.py tin_fits.csv
    python3 validation/tin_petschke2019/make_tin_figure.py tin_fits.csv tin_simulated_benchmark

The fitting window is channels 330-9481 (one-based, 5 ps channels). The measured spectra are fitted with two
Gaussians and the simulated spectra with one, all with three components and the same starting values.
`tin_fits.csv` holds all 24 fits (six count levels, measured and simulated, both statistics).
`run_tin_benchmark.py` calls the fitPALSpectra functions in the same order as `scripts/run_fit.py` and adds
only the loop over the spectra.

A single fit with the normal workflow:

    python3 validation/tin_petschke2019/convert_dat.py <mmc2>/ED1/specExp_2800k.dat data/specExp_2800k.txt Sn_exp_2800k 0.005 0.205
    cp validation/tin_petschke2019/pals_tin_measured_2gauss.ini configs/pals.ini
    python3 scripts/run_fit.py

`pals_tin_simulated_1gauss.ini` does the same for `mmc2/SD1/specSim_2800k_simu.dat`. Set `statistic = poisson`
in the section `[fit]` for the Poisson fit.

Other scripts:

- `make_lt10_inputs.py` writes the spectra in `LT10_input/` from the original files without changing any count.
- `compare_with_lt10.py` reads the LT10 exports in `LT10_input/` and writes `lt10_comparison.csv`,
  `lt10_comparison_table.md`, and `lt10_comparison.pdf`.
- `check_lt10_fit_statistic.py` evaluates candidate statistics at the LT10 solutions and writes
  `lt10_fit_statistic.csv`.
- `tin_window_test.py` repeats the Poisson fit of the 2.8-million-count spectrum with the fitting window ending
  at 40, 30, and 20 ns (`window_test/`). The output folder of the 40 ns fit is the input of
  `../figures/fig_tin_fit.py`.
- `co60_prompt_check.py` fits the 60Co prompt curve with one and with two Gaussians.

LT10 defines the shift of its second Gaussian relative to the first.
