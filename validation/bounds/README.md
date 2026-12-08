# Fits on parameter bounds (Appendices C and D)

- `check_bounds.py` lists, for the studies in this folder, the fits that ended with a parameter on a bound and,
  for the reported fits, how close each parameter came to its bounds (`check_bounds_output.txt`).
- `table1_generic.ini`, `table1_wide.ini`, `tableW_generic.ini`, and `tableW_wide.ini` are the configurations of
  the two synthetic examples with generic bounds (lifetimes 0.05-10 ns) and very wide bounds.
- `refit_tables_wide.py`, `refit_W_methods.py`, and `da_generic.py` refit the two examples with these bounds and
  with different optimizers.
- `mc_generic_bounds_300_fits.jsonl` holds 300 Monte Carlo fits repeated with the generic bounds.
- `tin_fits_wide_bounds.csv` holds the 24 tin fits repeated with very wide bounds.

These were the first checks. The full studies with wide bounds are in `../bounds_rerun/`.
