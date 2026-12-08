# LT10 uncertainties (Section 4, Appendix A)

The LT10 uncertainty of the resolution width in Table 1 (0.27032 +- 0.00006 ns) is the value in the LT10 export
`LT10_Results/simulated_spectrum_1.xls` of the repository. This folder holds two further LT10 fits of the same
spectrum and the scripts that compare the reported uncertainties with the scatter of the Monte Carlo fits in
`../monte_carlo/`. LT10 version 10.2.0.0 was used.

- `simulated_spectrum_1.ltpp` and `simulated_spectrum_1_2.ltpp` are the LT10 projects of the two refits, with
  the exports `table1_refit_a.xls` (started near the solution) and `table1_refit_b.xls` (sample lifetimes
  started at 0.10 and 0.20 ns). `simulated_spectrum_1_2_refit.ltpp` and `table1_refit_b_refit.xls` continue
  refit b once with "Fit again".
- `compare_table1_refits.py` compares the refits with the original fit and the Monte Carlo scatter and writes
  `table1_refits.csv`.
- `lt10_uncertainty_origin.py` computes the covariance at the LT10 solution.
- `table12_lt10_statistic.py` evaluates candidate fit statistics at the LT10 solutions of the two synthetic
  examples.
- `make_lt10_series.py` wrote `spectra/MC_A_seed001.txt` to `spectra/MC_A_seed050.txt`, the first 50
  realizations of Monte Carlo scenario A in the input format of LT10.
