# Validation studies

Scripts, configurations, input spectra, and results of the validation studies in

G. E. Pavlou, *fitPALSpectra: Python fitting of positron annihilation lifetime spectra*, submitted to Nuclear
Instruments and Methods in Physics Research A, preprint [arXiv:2606.12157](https://arxiv.org/abs/2606.12157).

Section, table, and figure numbers refer to the revised manuscript. In the scripts, "Table 1" and "Table 2"
are the two synthetic examples, which are Tables 1 and B.1 of the revised manuscript.

| Folder | In the paper | Content |
|---|---|---|
| [`tin_petschke2019/`](tin_petschke2019/) | Section 5, Section 6.1, Appendix A | Fits of the six measured and six simulated tin spectra of Petschke et al., comparison with the published analysis and with LT10, the LT10 fit statistic, the fit-window test, and the 60Co prompt curve |
| [`monte_carlo/`](monte_carlo/) | Section 6.1, Appendix C | 1000 Poisson realizations of the synthetic spectrum at each of two count levels, fitted with both statistics |
| [`lt10_uncertainties/`](lt10_uncertainties/) | Section 4, Appendix A | Repeat LT10 fits of the synthetic spectrum and the comparison of reported uncertainties with the Monte Carlo scatter |
| [`optimizer_comparison/`](optimizer_comparison/) | Section 6.2, Appendix D | 920 fits of two synthetic spectra with the original bounds |
| [`bounds_rerun/`](bounds_rerun/) | Section 6.2, Appendices C and D | 2000 optimizer fits with wide bounds, the Monte Carlo study repeated with wide bounds, and the two synthetic examples refitted |
| [`start_value_test/`](start_value_test/) | Section 6.2, Appendices A and D | 5280 fits of the twelve tin spectra from random starting values and dual-annealing seeds |
| [`bounds/`](bounds/) | Appendices C and D | Checks of the fits that end on a parameter bound |
| [`figures/`](figures/) | Figs. 2, C.1, C.2, D.1 and Tables 2, A.1 to A.3, C.1, D.1, D.2 | Figure scripts and the rows of the tables |
| `regenerate_examples.py` | Tables 1 and B.1 | Regenerates the archived example fits in `outputs/` |

## Running the scripts

The scripts need Python 3.9 or newer, NumPy, and SciPy, and Matplotlib for the figures. Scripts that read
LT10 exports (`.xls`) also need `xlrd`. Run them from the repository root unless the README of the study says
otherwise. Scripts that need the fitting code take the path of the repository as their first argument and use
the repository that contains this folder by default. `bounds_rerun/` and `start_value_test/` contain the copy
of the `pals` package with which they were run, so they can be copied to another computer and run there on
their own.

Results are stored one fit per line in JSON Lines files (`*.jsonl`), with summaries in CSV files. The paper
counts a run as successful when its objective lies within 1 of the best value found for the same spectrum and
statistic.

The two large studies (`bounds_rerun/`, `start_value_test/`) ran on a 128-thread Linux computer with Python
3.10.12, NumPy 2.2.6, and SciPy 1.15.3. The example fits in `outputs/` were regenerated with Python 3.14.2,
NumPy 2.3.5, and SciPy 1.16.3. Every fit output folder records its versions in `environment.json`.

## Data

The tin spectra and the 60Co prompt curve are from D. Petschke, R. Helm, and T. E. M. Staab, *Data on pure tin
by Positron Annihilation Lifetime Spectroscopy (PALS) acquired with a semi-analog/digital setup using
DDRS4PALS*, Data in Brief 22 (2019) 16-29,
[doi:10.1016/j.dib.2018.11.121](https://doi.org/10.1016/j.dib.2018.11.121), published under the
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. The original files are in the supplementary
file `mmc2.zip` of that article. The copies in `tin_petschke2019/LT10_input/` and `start_value_test/spectra/`
were converted to the input format of fitPALSpectra without changing any count.

Files with the extensions `.ltpp` and `.xls` are LT10 project files and LT10 result exports. LT10 itself is
not included.
