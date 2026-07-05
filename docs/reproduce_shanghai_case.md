# Reproduce A Shanghai-Style Case

The large WRF-LCZ outputs, processed Shanghai training arrays, and future scenario products are not included in this repository. UrbanWRF-CNN provides the modeling layer that starts from already prepared gridded physical simulation data.

## Upstream Preparation

1. Run or obtain WRF-LCZ outputs for the target hot-week or scenario period.
2. Extract hourly 10 m wind speed (`W10`) and 2 m air temperature (`T2`) onto a common grid.
3. Compute static urban morphology indicators on the same grid.
4. Add mean `T2` and mean `W10` terms to the static vector.
5. Save `static` and `series` arrays into an NPZ file.
6. Update `configs/shanghai_hot_week.yaml`.
7. Run `urban-wrf-cnn train`, `evaluate`, and `predict`.

## Recommended Checks

- Confirm WRF-LCZ has been validated against available local observations.
- Confirm all grids share the same coordinate reference and temporal coverage.
- Confirm `series[..., 0]` is `W10` and `series[..., 1]` is `T2`.
- Confirm `feature_names` matches the checkpoint/scaler schema.
- Keep manuscript-aligned and legacy v5 feature orders in separate datasets.

## Example Command

```bash
urban-wrf-cnn train --config configs/shanghai_hot_week.yaml
```

The configuration file is intentionally a template. Replace the data path with a local processed NPZ dataset before running a scientific experiment.
