from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .dataset import StandardScalerNP, build_windows, load_npz, split_grids
from .metrics import variable_metrics
from .models import UrbanWRFCNN
from .preprocess import load_config, write_json


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyTorch is required for training. Install torch>=2.0.") from exc
    return torch, nn, DataLoader, TensorDataset


def _model_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    model = config.get("model", {})
    return {
        "input_seq_len": int(model.get("input_seq_len", 24)),
        "input_seq_features": int(model.get("input_seq_features", 2)),
        "static_features_dim": int(model.get("static_features_dim", 11)),
        "output_horizon": int(model.get("output_horizon", 24)),
        "output_features": int(model.get("output_features", 2)),
        "num_cnn_channels": int(model.get("num_cnn_channels", 64)),
        "kernel_size": int(model.get("kernel_size", 3)),
        "num_cnn_layers": int(model.get("num_cnn_layers", 12)),
        "fc_hidden_dim": int(model.get("fc_hidden_dim", 128)),
        "dropout": float(model.get("dropout", 0.0)),
    }


def run_train(config_path: str | Path) -> dict[str, float]:
    torch, nn, DataLoader, TensorDataset = _require_torch()
    config = load_config(config_path)
    data = load_npz(config["data"]["path"])
    output_dir = Path(config.get("output_dir", "outputs/run"))
    output_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = config.get("training", {})
    model_kwargs = _model_kwargs(config)
    if data["static"].shape[1] != model_kwargs["static_features_dim"]:
        raise ValueError(
            f"static feature dimension is {data['static'].shape[1]}, "
            f"but model expects {model_kwargs['static_features_dim']}."
        )

    (train_static, train_series), (test_static, test_series) = split_grids(
        data["static"].astype("float32"),
        data["series"].astype("float32"),
        test_size=float(train_cfg.get("test_size", 0.30)),
        seed=int(train_cfg.get("seed", 42)),
    )
    static_scaler = StandardScalerNP.fit(train_static)
    series_scaler = StandardScalerNP.fit(train_series.reshape(-1, 2))
    train_static = static_scaler.transform(train_static)
    test_static = static_scaler.transform(test_static)
    train_series = series_scaler.transform(train_series.reshape(-1, 2)).reshape(train_series.shape)
    test_series = series_scaler.transform(test_series.reshape(-1, 2)).reshape(test_series.shape)

    train_x_static, train_x_seq, train_y = build_windows(
        train_static, train_series, model_kwargs["input_seq_len"], model_kwargs["output_horizon"]
    )
    test_x_static, test_x_seq, test_y = build_windows(
        test_static, test_series, model_kwargs["input_seq_len"], model_kwargs["output_horizon"]
    )
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x_static), torch.from_numpy(train_x_seq), torch.from_numpy(train_y)),
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(test_x_static), torch.from_numpy(test_x_seq), torch.from_numpy(test_y)),
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=False,
    )

    device_name = train_cfg.get("device", "auto")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else ("cpu" if device_name == "auto" else device_name))
    model = UrbanWRFCNN(**model_kwargs).to(device)
    criterion = nn.MSELoss()
    learning_rate = float(train_cfg.get("learning_rate", 1e-3))
    optimizer_name = str(train_cfg.get("optimizer", "AdamW")).lower()
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
        )
    else:
        raise ValueError(f"Unsupported optimizer: {train_cfg.get('optimizer')}")
    epochs = int(train_cfg.get("epochs", 50))
    scheduler_name = str(train_cfg.get("scheduler", "cosine_annealing")).lower()
    if scheduler_name in {"cosine", "cosine_annealing", "cosineannealinglr"}:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        scheduler_step_mode = "epoch"
    elif scheduler_name in {"plateau", "reduce_on_plateau", "reducelronplateau"}:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(train_cfg.get("plateau_factor", 0.5)),
            patience=int(train_cfg.get("plateau_patience", 3)),
        )
        scheduler_step_mode = "validation"
    else:
        raise ValueError(f"Unsupported scheduler: {train_cfg.get('scheduler')}")

    best_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        for x_static, x_seq, target in train_loader:
            x_static = x_static.to(device)
            x_seq = x_seq.to(device)
            target = target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_static, x_seq), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val_loss = _validation_loss(model, test_loader, criterion, device)
        if scheduler_step_mode == "validation":
            scheduler.step(val_loss)
        else:
            scheduler.step()
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_kwargs": model_kwargs,
                    "static_scaler": {"mean": static_scaler.mean, "scale": static_scaler.scale},
                    "series_scaler": {"mean": series_scaler.mean, "scale": series_scaler.scale},
                    "training": train_cfg,
                    "epoch": epoch,
                    "validation_loss": val_loss,
                },
                output_dir / "best_model.pt",
            )
        print(f"epoch={epoch + 1}/{epochs} val_loss={val_loss:.6f}")

    metrics = evaluate_arrays(test_x_static, test_x_seq, test_y, output_dir / "best_model.pt")
    write_json(output_dir / "metrics.json", metrics)
    return metrics


def _validation_loss(model, loader, criterion, device) -> float:
    import torch

    model.eval()
    total = 0.0
    with torch.no_grad():
        for x_static, x_seq, target in loader:
            x_static = x_static.to(device)
            x_seq = x_seq.to(device)
            target = target.to(device)
            total += criterion(model(x_static, x_seq), target).item() * x_seq.size(0)
    return total / len(loader.dataset)


def load_checkpoint(checkpoint: str | Path, device: str = "auto"):
    torch, _, _, _ = _require_torch()
    device_obj = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
    payload = torch.load(checkpoint, map_location=device_obj)
    model = UrbanWRFCNN(**payload["model_kwargs"]).to(device_obj)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload, device_obj


def evaluate_arrays(x_static: np.ndarray, x_seq: np.ndarray, y: np.ndarray, checkpoint: str | Path) -> dict[str, float]:
    torch, _, DataLoader, TensorDataset = _require_torch()
    model, payload, device = load_checkpoint(checkpoint)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_static), torch.from_numpy(x_seq), torch.from_numpy(y)), batch_size=256)
    preds = []
    with torch.no_grad():
        for batch_static, batch_seq, _ in loader:
            preds.append(model(batch_static.to(device), batch_seq.to(device)).cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    scaler = StandardScalerNP(payload["series_scaler"]["mean"], payload["series_scaler"]["scale"])
    return variable_metrics(scaler.inverse_series(y), scaler.inverse_series(pred))
