# Figures and table rows

Scripts that make Figs. 2, C.1, C.2, and D.1 of the paper and the rows of Tables 2, A.1, A.2, A.3, C.1, D.1, and
D.2 from the results of the studies in `validation/`. Run them from this folder. They need NumPy, SciPy, and
Matplotlib.

| Output | Command |
|---|---|
| Fig. 2 (tin spectrum and fit, resolution function, residuals, 1 ns averages) | `python3 fig_tin_fit.py ../tin_petschke2019/window_test/specExp_2800k_poisson_end40ns fig_tin_fit.pdf` |
| Fig. C.1 | `python3 fig_mc.py ../monte_carlo/mc_final_summary.csv fig_mc.pdf` |
| Fig. C.2 | `python3 fig_background_bias.py ../monte_carlo/mc_final_summary.csv ../tin_petschke2019/tin_fits.csv ../tin_petschke2019/lt10_comparison.csv fig_background_bias.pdf` |
| Fig. D.1 | `python3 fig_optimizer.py ../bounds_rerun/results/opt_outcomes.csv ../start_value_test/start_value_summary.csv fig_optimizer.pdf` |
| Table rows | `python3 build_rows.py .. rows.json` |

Figs. 1 and B.1 are the plots that fitPALSpectra writes itself, `fit.pdf` and `correlation_heatmap_active.pdf`
in the archived output folders named in the paper.

`build_rows.py` prints the rows and writes them to `rows.json`: `TIN_EXP` (Table 2), `TIN_SIM` (Table A.1),
`TIN_EXP_ALL` (Table A.2), `TIN_SIM_ALL` (Table A.3), `MC_A` and `MC_B` (Table C.1), `OPT` (Table D.1), and `SV`
(Table D.2). Panel (b) of Fig. D.1 and one legend entry of Fig. C.2 name the synthetic example by its table
number, Table 1.

`paper_style.py` holds the colors shared by the figures. Every script also writes a PNG next to the PDF.
`fig_tin.py` makes a three-panel variant of Fig. 2 that is not used in the paper.
