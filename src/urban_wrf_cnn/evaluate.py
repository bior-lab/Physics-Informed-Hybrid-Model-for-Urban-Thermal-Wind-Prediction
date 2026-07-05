from __future__ import annotations

from pathlib import Path

from .dataset import StandardScalerNP, build_windows, load_npz
from .preprocess import load_config, write_json
from .train import evaluate_arrays, load_checkpoint


def run_evaluate(config_path: str | Path, checkpoint: str | Path) -> dict[str, float]:
    config = load_config(config_path)
    _, payload, _ = load_checkpoint(checkpoint, device=config.get("training", {}).get("device", "auto"))
    data = load_npz(config["data"]["path"])
    static_scaler = StandardScalerNP(payload["static_scaler"]["mean"], payload["static_scaler"]["scale"])
    series_scaler = StandardScalerNP(payload["series_scaler"]["mean"], payload["series_scaler"]["scale"])
    static = static_scaler.transform(data["static"].astype("float32"))
    series = data["series"].astype("float32")
    series = series_scaler.transform(series.reshape(-1, 2)).reshape(series.shape)
    model_kwargs = payload["model_kwargs"]
    x_static, x_seq, y = build_windows(static, series, model_kwargs["input_seq_len"], model_kwargs["output_horizon"])
    metrics = evaluate_arrays(x_static, x_seq, y, checkpoint)
    output_dir = Path(config.get("output_dir", "outputs/run"))
    write_json(output_dir / "evaluation_metrics.json", metrics)
    return metrics
