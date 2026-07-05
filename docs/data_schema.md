# Data Schema

UrbanWRF-CNN expects one compressed NumPy archive (`.npz`) containing grid-level static features and hourly dynamic variables.

## Required Arrays

| Name | Shape | Meaning |
|---|---:|---|
| `static` | `(n_grids, 11)` | Static morphology features plus background thermal-wind statistics |
| `series` | `(n_grids, n_hours, 2)` | Hourly dynamic variables ordered as `W10`, `T2` |

Optional arrays:

| Name | Suggested shape | Meaning |
|---|---:|---|
| `grid_id` | `(n_grids,)` | Grid identifier |
| `x`, `y` | `(n_grids,)` | Grid centroid coordinates |
| `feature_names` | `(11,)` | Static feature labels |
| `variable_names` | `(2,)` | Dynamic variable labels |

## Default Manuscript Schema

The manuscript-aligned feature order is:

```text
SVF, FAI, ABH, BFR, WSR, ISR, GCR, GSR, SA, mean_t2, mean_w10
```

These features represent sky-view factor, frontal area index, average building height, building footprint ratio, water surface ratio, impervious surface ratio, green coverage ratio, grassland surface ratio, surface albedo, mean 2 m air temperature, and mean 10 m wind speed.

## `revision1-clean` Legacy v5 Schema

The latest private development scripts used for the legacy v5 checkpoint used a different 11D order:

```text
BFR, ABH, SVF, GCR, GSR, NDVI, SA, WSR, ISR, mean_t2, mean_w10
```

This schema includes `NDVI` and does not include `FAI`. It is documented here so old checkpoints and scalers remain traceable. It should not be silently mixed with the manuscript-aligned schema.

## Runtime Behavior

The code consumes numeric arrays and does not infer feature semantics at runtime. A checkpoint must always be used with:

- the same feature order;
- the same dynamic variable order;
- compatible scalers;
- the same input window and output horizon.

Dynamic variable order:

```text
series[..., 0] = w10
series[..., 1] = t2
```

## Output

`predict` writes deterministic NPZ output by default:

```text
prediction : shape (n_selected_grids, 24, 2)
metadata   : JSON string
```

`uncertainty` writes:

```text
prediction_mean : shape (n_selected_grids, 24, 2)
prediction_std  : shape (n_selected_grids, 24, 2)
mc              : number of Monte Carlo passes
metadata        : JSON string
```

NetCDF export is supported for deterministic prediction when `urban-wrf-cnn[netcdf]` is installed and the output path ends with `.nc`.
