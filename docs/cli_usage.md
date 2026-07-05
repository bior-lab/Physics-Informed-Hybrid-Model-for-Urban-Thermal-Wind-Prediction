# CLI Usage

The command-line entry point is:

```bash
urban-wrf-cnn --help
```

## Generate A Synthetic Smoke-Test Dataset

```bash
urban-wrf-cnn make-sample --out sample_data/tiny_sample.npz
```

Optional arguments:

```bash
urban-wrf-cnn make-sample --out sample_data/tiny_sample.npz --grids 16 --hours 96 --seed 42
```

The sample is synthetic and should only be used to check installation, array schema, and command wiring.

## Train

```bash
urban-wrf-cnn train --config configs/sample_config.yaml
```

For a Shanghai-style case, prepare an external NPZ dataset and update:

```bash
urban-wrf-cnn train --config configs/shanghai_hot_week.yaml
```

## Evaluate

```bash
urban-wrf-cnn evaluate --config configs/sample_config.yaml --checkpoint outputs/sample_run/best_model.pt
```

## Predict

```bash
urban-wrf-cnn predict --config configs/sample_config.yaml --checkpoint outputs/sample_run/best_model.pt --out outputs/prediction.npz
```

Use an `.nc` output path only after installing the optional NetCDF dependencies:

```bash
python -m pip install -e ".[netcdf]"
urban-wrf-cnn predict --config configs/sample_config.yaml --checkpoint outputs/sample_run/best_model.pt --out outputs/prediction.nc
```

## Uncertainty

```bash
urban-wrf-cnn uncertainty --config configs/sample_config.yaml --checkpoint outputs/sample_run/best_model.pt --out outputs/uncertainty.npz --mc 50
```

The uncertainty command performs repeated inference with the model in training mode. It is stochastic only when the checkpoint contains dropout layers.
