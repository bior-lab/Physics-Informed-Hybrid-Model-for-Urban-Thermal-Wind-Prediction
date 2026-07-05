# Sample data

`tiny_sample.npz` is a synthetic CPU-friendly dataset for checking installation and command-line wiring. It is not a scientific result and should not be used for model evaluation or performance reporting.

The file contains:

- `static`: `(grid, 11)` static features ordered as `SVF, FAI, ABH, BFR, WSR, ISR, GCR, GSR, SA, mean_t2, mean_w10`.
- `series`: `(grid, hour, 2)` hourly dynamic variables ordered as `w10, t2`.
- `grid_id`, `x`, `y`: minimal grid metadata for examples.
- `feature_names`, `variable_names`: schema labels.
