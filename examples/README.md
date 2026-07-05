# Examples

The examples are intentionally small. They show how to call the package and inspect array schemas without bundling large WRF-LCZ products.

Generate a tiny synthetic dataset:

```bash
urban-wrf-cnn make-sample --out sample_data/tiny_sample.npz --grids 16 --hours 96
```

Run the minimal Python helper:

```bash
python examples/minimal_prediction.py
```

Train and predict after installing PyTorch:

```bash
urban-wrf-cnn train --config configs/sample_config.yaml
urban-wrf-cnn predict --config configs/sample_config.yaml --checkpoint outputs/sample_run/best_model.pt --out outputs/prediction.npz
```

The generated files are ignored by git unless they are part of the curated tiny sample under `sample_data/`.
