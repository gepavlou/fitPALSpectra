# Monte Carlo study (Section 6.1, Appendix C)

1000 independent Poisson realizations of the synthetic spectrum of Table 1 for each of two scenarios,
generated with the simulation model of fitPALSpectra and fitted with Nelder-Mead followed by TRF, with both fit
statistics and the archived configuration of the Table 1 fit. Scenario A has 2 million signal counts and a
background of 100 counts per channel. Scenario B has ten times fewer of both. Seed 12345 of the same generator
reproduces `data/simulated_spectrum_1.txt` count for count.

From the repository root:

    INI=outputs/simulated_spectrum_1_20260606_221015/pals_used.ini
    python3 validation/monte_carlo/mc_study.py . $INI mc.jsonl --scenario A --seeds 1:1001
    python3 validation/monte_carlo/mc_study.py . $INI mc.jsonl --scenario B --seeds 200001:201001
    python3 validation/monte_carlo/mc_analyze.py mc.jsonl mc_final
    python3 validation/monte_carlo/mc_figure.py mc_final_summary.csv mc_bias_coverage

A stopped run can be restarted with the same command, and finished fits are skipped. The 4000 fits took about
95 minutes on two cores. `mc_results_4000_fits.jsonl` holds every fit and `mc_final_summary.csv` the bias and
coverage of Table C.1.
