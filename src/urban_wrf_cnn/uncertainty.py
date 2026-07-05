from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import StandardScalerNP, load_npz
from .preprocess import load_config, save_prediction
from .train import load_checkpoint


def run_uncertainty(config_path: str | Path, checkpoint: str | Path, output: str | Path, mc: int = 50) -> Path:
    """Run Monte Carlo dropout inference and save mean/std predictions.

    The command is stochastic only when the checkpoint contains dropout
    layers. With a deterministic checkpoint, repeated passes are identical
    and the reported standard deviation is therefore zero.
    """
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyTorch is required for uncertainty inference. Install torch>=2.0.") from exc

    config = load_config(config_path)
    data = load_npz(config["data"]["path"])
    pred_cfg = config.get("prediction", {})
    grid_indices = pred_cfg.get("grid_indices")
    if grid_indices is None:
        grid_indices = list(range(data["static"].shape[0]))
    grid_indices = np.asarray(grid_indices, dtype=int)

    model, payload, device = load_checkpoint(checkpoint, device=config.get("training", {}).get("device", "auto"))
    model_kwargs = payload["model_kwargs"]
    static_scaler = StandardScalerNP(payload["static_scaler"]["mean"], payload["static_scaler"]["scale"])
    series_scaler = StandardScalerNP(payload["series_scaler"]["mean"], payload["series_scaler"]["scale"])

    static = static_scaler.transform(data["static"][grid_indices].astype("float32"))
    series = data["series"][grid_indices].astype("float32")
    window = model_kwargs["input_seq_len"]
    if series.shape[1] < window:
        raise ValueError("series is shorter than the model input window.")
    seq = series[:, -window:, :]
    seq = series_scaler.transform(seq.reshape(-1, 2)).reshape(seq.shape)

    model.train()
    predictions = []
    with torch.no_grad():
        for _ in range(int(mc)):
            pred_scaled = model(
                torch.from_numpy(static).to(device),
                torch.from_numpy(seq.astype("float32")).to(device),
            ).cpu().numpy()
            predictions.append(series_scaler.inverse_series(pred_scaled))

    stack = np.stack(predictions, axis=0)
    return save_prediction(
        output,
        {"prediction_mean": stack.mean(axis=0), "prediction_std": stack.std(axis=0), "mc": np.asarray(mc)},
        {"checkpoint": str(checkpoint), "config": str(config_path), "mode": "mc_dropout"},
    )
