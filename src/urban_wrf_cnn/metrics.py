from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot else 0.0


def variable_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for index, name in enumerate(("w10", "t2")):
        out[f"{name}_mae"] = mae(y_true[..., index], y_pred[..., index])
        out[f"{name}_rmse"] = rmse(y_true[..., index], y_pred[..., index])
        out[f"{name}_r2"] = r2_score(y_true[..., index], y_pred[..., index])
    return out
