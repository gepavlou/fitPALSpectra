# Optimizer comparison with the original bounds (Section 6.2, Appendix D)

Two synthetic spectra fitted many times: `control`, the spectrum of Table 1, and `close`, with three sample
lifetimes of 0.11, 0.19, and 0.35 ns and intensities of 50, 30, and 20% (`simulated_spectrum_close.txt`),
everything else as in Table 1. TRF alone and Nelder-Mead followed by TRF start from 100 random starting values,
with either the lifetimes and intensities (`--starts physics`) or all parameters (`--starts all`) randomized.
Dual annealing followed by TRF uses seeds 1-100 on the close spectrum and 1-20 on the control spectrum.

From the repository root:

    INI=outputs/simulated_spectrum_1_20260606_221015/pals_used.ini
    S=validation/optimizer_comparison
    python3 $S/run_optimizer_comparison.py . $INI r2.jsonl --case close --method trf --runs 1:101 --starts all

Repeat with `--case close` or `control`, with `--method trf` or `nm` and `--starts physics` or `all`, and with
`--method da`. Then

    python3 $S/analyze_optimizer_comparison.py r2.jsonl r2
    python3 $S/make_optimizer_figure.py r2_summary.csv optimizer_comparison

A dual-annealing run takes 1.5-2 minutes. `optimizer_comparison_920_fits.jsonl` holds all 920 fits. The summary
counts a fit as reaching the minimum when it lies within 0.1 of the best value. All 920 fits lie within 1 of it,
the criterion of the paper.
