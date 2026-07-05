# UrbanWRF-CNN Documentation

UrbanWRF-CNN is the packaged implementation of a WRF-LCZ driven 1D-CNN-MLP surrogate for rapid urban thermal-wind boundary generation.

## Start Here

| Page | Use it for |
|---|---|
| [Data schema](data_schema.md) | Preparing NPZ arrays and checking feature order |
| [Model architecture](model_architecture.md) | Understanding the 24 h input, 12-layer Conv1D encoder, fusion head, and output horizon |
| [CLI usage](cli_usage.md) | Running sample generation, training, evaluation, prediction, and uncertainty commands |
| [Reproduce a Shanghai-style case](reproduce_shanghai_case.md) | Connecting external WRF-LCZ outputs and morphology data to this package |

## Package Entry Points

```text
urban-wrf-cnn make-sample
urban-wrf-cnn train
urban-wrf-cnn evaluate
urban-wrf-cnn predict
urban-wrf-cnn uncertainty
```

The formal package lives in `src/urban_wrf_cnn/`. The `cnn_opensource/` directory is retained only to preserve the original script-style release.

## Data Boundary

UrbanWRF-CNN begins after the physical simulation base is ready. It expects gridded hourly `W10` and `T2` arrays from WRF-LCZ or an equivalent physically based model, plus static morphology indicators on the same grid. It does not generate LCZ maps, run WRF, create CMIP6 perturbations, or validate weather-station observations.

## Repository

Canonical repository URL:

```text
https://github.com/bior-lab/UrbanWRF-CNN
```
