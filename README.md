# UrbanWRF-CNN

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)

**WRF-LCZ driven surrogate for urban thermal-wind boundary generation.**

UrbanWRF-CNN packages the improved 1D-CNN-MLP model used to rapidly generate grid-level urban 2 m air temperature (`T2`) and 10 m wind speed (`W10`) after a physically based WRF-LCZ simulation base has been prepared. It is designed for researchers who need repeatable, scriptable thermal-wind boundary generation for urban climate, building-energy, and future-scenario studies.

The repository provides a clean Python package, command-line interface, reproducible configuration templates, a synthetic smoke-test dataset, and documentation for adapting the model to WRF-LCZ outputs.

![UrbanWRF-CNN overview](docs/assets/overview.svg)

## What It Does

- Converts gridded WRF-LCZ outputs and static urban morphology indicators into sliding-window learning samples.
- Trains the improved 1D-CNN-MLP surrogate with 24 h dynamic input and 24 h thermal-wind output.
- Supports evaluation, prediction, and Monte Carlo dropout-style uncertainty output through one CLI.
- Keeps the original script release under `cnn_opensource/` for traceability while making `src/urban_wrf_cnn/` the formal tool entry point.
- Documents both the manuscript-aligned 11D feature schema and the `revision1-clean` legacy v5 schema so checkpoints are not mixed across incompatible feature orders.

UrbanWRF-CNN does **not** replace WRF preprocessing, LCZ/WUDAPT/w2w preparation, CMIP6 weather construction, or observational validation. It sits after those steps and turns prepared physical simulation data into fast boundary predictions.

## Model At A Glance

| Component | Default setting |
|---|---|
| Dynamic input | Previous 24 h of `W10` and `T2` |
| Static input | 11 grid-level features |
| Temporal encoder | 12 Conv1D-ReLU layers |
| Channels | 64 |
| Kernel size | 3 |
| Receptive field | 25 h |
| Fusion head | Static encoder plus 2-layer MLP |
| Hidden units | 128 |
| Output | Future 24 h of `W10` and `T2` |
| Training template | Batch size 32, 50 epochs |

The Shanghai application used 500 m urban grids, WRF-LCZ simulation data, and summer hot-week samples from 2019 to 2023. Reported manuscript results include sliding-window temperature `R2` of 0.97-0.99 with MAE below 0.45 degC, wind-speed `R2` of 0.82-0.91 with MAE of 0.13-0.20 m/s, and approximately two orders of magnitude faster inference than rerunning high-resolution physical simulations for each scenario. These values are reported results, not claims from the synthetic sample included here.

## Installation

Clone the repository and install the package:

```bash
git clone https://github.com/bior-lab/UrbanWRF-CNN.git
cd UrbanWRF-CNN
python -m pip install -e .
```

Install PyTorch for your hardware following the official PyTorch instructions. For CPU-only checks:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Optional NetCDF export:

```bash
python -m pip install -e ".[netcdf]"
```

If you only want to inspect the package and generate the tiny sample without installing dependencies, the repository can also be installed without dependencies:

```bash
python -m pip install -e . --no-deps
```

## Quick Start

Create a tiny synthetic dataset:

```bash
urban-wrf-cnn make-sample --out sample_data/tiny_sample.npz
```

Train from the sample config:

```bash
urban-wrf-cnn train --config configs/sample_config.yaml
```

Evaluate a checkpoint:

```bash
urban-wrf-cnn evaluate --config configs/sample_config.yaml --checkpoint outputs/sample_run/best_model.pt
```

Generate predictions:

```bash
urban-wrf-cnn predict --config configs/sample_config.yaml --checkpoint outputs/sample_run/best_model.pt --out outputs/prediction.npz
```

Run Monte Carlo dropout-style uncertainty output:

```bash
urban-wrf-cnn uncertainty --config configs/sample_config.yaml --checkpoint outputs/sample_run/best_model.pt --out outputs/uncertainty.npz --mc 50
```

The synthetic sample checks command wiring and array shapes only. It is not a scientific benchmark.

## Input And Output Schema

Datasets are compressed NumPy archives:

```text
static : shape (n_grids, 11)
series : shape (n_grids, n_hours, 2)
```

![UrbanWRF-CNN data schema](docs/assets/data-schema.svg)

Manuscript-aligned static feature order:

```text
SVF, FAI, ABH, BFR, WSR, ISR, GCR, GSR, SA, mean_t2, mean_w10
```

`revision1-clean` legacy v5 checkpoints use a different 11D order:

```text
BFR, ABH, SVF, GCR, GSR, NDVI, SA, WSR, ISR, mean_t2, mean_w10
```

The code consumes numeric arrays and does not infer semantic names at runtime. Always use a checkpoint, scaler, and input array prepared with the same feature order.

Dynamic variable order:

```text
series[..., 0] = w10, 10 m wind speed, m/s
series[..., 1] = t2, 2 m air temperature, degC
```

Prediction output uses NPZ by default:

```text
prediction : shape (n_selected_grids, 24, 2)
metadata   : JSON string with checkpoint and config paths
```

NetCDF output is available for deterministic prediction when `urban-wrf-cnn[netcdf]` is installed and the output path ends with `.nc`.

## Repository Navigation

| Path | Purpose |
|---|---|
| `src/urban_wrf_cnn/` | Installable Python package and CLI implementation |
| `configs/` | Sample and Shanghai-style YAML configuration templates |
| `docs/` | Data schema, model architecture, CLI usage, and reproduction notes |
| `docs/assets/` | Lightweight diagrams used by the documentation |
| `examples/` | Minimal script and notebook entry points |
| `sample_data/` | Tiny synthetic NPZ used for smoke tests |
| `tests/` | Unit and CLI smoke tests |
| `cnn_opensource/` | Legacy script-style release retained for traceability |

Start with [docs/index.md](docs/index.md) for the documentation map.

## Reproducing A Shanghai-Style Case

The large Shanghai WRF-LCZ outputs, processed training arrays, and future scenario products are not stored in this repository. To reproduce a city-scale case:

1. Run or obtain WRF-LCZ hourly outputs for the target period.
2. Extract `W10` and `T2` onto a common urban grid.
3. Compute static urban morphology indicators on the same grid.
4. Add grid-level or scenario-level mean `T2` and `W10` to form the 11D vector.
5. Save arrays as `static` and `series` in an NPZ file.
6. Update `configs/shanghai_hot_week.yaml`.
7. Train, evaluate, and predict with the CLI.

Use local observations to validate WRF-LCZ before treating it as the physical simulation base for model training.

## Citation

If you use this software, please cite the associated study and this repository:

```bibtex
@article{jie2026wrf,
  title = {WRF-based hybrid model for high-resolution prediction of urban thermal-wind environments under present and future climate scenarios},
  author = {Jie, Pengyu and Li, Guanda and Wang, Jiashuo and Santamouris, Matthaios and Du, Sihong and Zhu, Sijie and Yue, Hongzhe and Feng, Guanli and Hu, Maomao and Shi, Xing},
  journal = {Sustainable Cities and Society},
  volume = {142},
  pages = {107315},
  year = {2026},
  doi = {10.1016/j.scs.2026.107315}
}
```

Repository:

```text
https://github.com/bior-lab/UrbanWRF-CNN
```

## Limitations

- The package assumes that WRF-LCZ or another physically based model has already produced consistent hourly thermal-wind fields.
- Model performance depends on the quality and representativeness of the physical simulation data.
- The default architecture targets 24 h input and 24 h output. Other horizons require retraining and configuration changes.
- Feature order must be kept consistent across input arrays, scalers, and checkpoints.
- The included tiny dataset is synthetic and should not be used for scientific evaluation.

## License

This project is released under the MIT License.
