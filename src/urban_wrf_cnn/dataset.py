from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass

import numpy as np


DEFAULT_FEATURE_NAMES = (
    "SVF",
    "FAI",
    "ABH",
    "BFR",
    "WSR",
    "ISR",
    "GCR",
    "GSR",
    "SA",
    "mean_t2",
    "mean_w10",
)
LEGACY_REVISION1_FEATURE_NAMES = (
    "BFR",
    "ABH",
    "SVF",
    "GCR",
    "GSR",
    "NDVI",
    "SA",
    "WSR",
    "ISR",
    "mean_t2",
    "mean_w10",
)
DEFAULT_VARIABLE_NAMES = ("w10", "t2")


@dataclass
class StandardScalerNP:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "StandardScalerNP":
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale[scale == 0] = 1.0
        return cls(mean.astype("float32"), scale.astype("float32"))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.scale).astype("float32")

    def inverse_series(self, values: np.ndarray) -> np.ndarray:
        return (values * self.scale.reshape(1, 1, -1) + self.mean.reshape(1, 1, -1)).astype("float32")


def make_tiny_sample(path: str | Path, grids: int = 16, hours: int = 96, seed: int = 42) -> Path:
    """Create a tiny synthetic sample with manuscript-aligned dimensions."""
    if hours < 48:
        raise ValueError("hours must be at least 48 for a 24-hour input and 24-hour output example.")
    rng = np.random.default_rng(seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    grid_id = np.arange(grids)
    x = rng.uniform(0, 1, size=grids).astype("float32")
    y = rng.uniform(0, 1, size=grids).astype("float32")
    static = rng.normal(0, 1, size=(grids, 11)).astype("float32")
    static[:, 0] = rng.uniform(0.2, 0.9, size=grids)
    static[:, 4] = rng.uniform(0.0, 0.25, size=grids)
    static[:, 6] = rng.uniform(0.0, 0.6, size=grids)

    t = np.arange(hours, dtype="float32")
    daily = np.sin(2 * np.pi * t / 24.0)
    temp_base = 31.0 + 3.0 * daily
    wind_base = 2.0 + 0.5 * np.cos(2 * np.pi * (t - 5.0) / 24.0)

    series = np.zeros((grids, hours, 2), dtype="float32")
    for i in range(grids):
        heat_offset = 0.8 * static[i, 3] - 0.6 * static[i, 4] - 0.4 * static[i, 6]
        wind_offset = -0.35 * static[i, 3] - 0.25 * static[i, 1] + 0.25 * static[i, 6]
        series[i, :, 0] = wind_base + wind_offset + rng.normal(0, 0.05, size=hours)
        series[i, :, 1] = temp_base + heat_offset + rng.normal(0, 0.08, size=hours)
        static[i, 9] = series[i, :, 1].mean()
        static[i, 10] = series[i, :, 0].mean()

    np.savez_compressed(
        path,
        static=static,
        series=series,
        grid_id=grid_id,
        x=x,
        y=y,
        feature_names=DEFAULT_FEATURE_NAMES,
        variable_names=DEFAULT_VARIABLE_NAMES,
    )
    return path


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    payload = np.load(path, allow_pickle=False)
    required = {"static", "series"}
    missing = required.difference(payload.files)
    if missing:
        raise ValueError(f"Dataset is missing arrays: {sorted(missing)}")
    return {name: payload[name] for name in payload.files}


def build_windows(
    static: np.ndarray,
    series: np.ndarray,
    window: int = 24,
    horizon: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding windows from static=(grid, feature), series=(grid, hour, 2)."""
    if series.ndim != 3 or series.shape[-1] != 2:
        raise ValueError("series must have shape (grid, hour, 2) with variables [w10, t2].")
    if static.ndim != 2 or static.shape[0] != series.shape[0]:
        raise ValueError("static must have shape (grid, feature) and match the series grid dimension.")
    if series.shape[1] < window + horizon:
        raise ValueError("series does not contain enough hours for the requested window and horizon.")

    x_static: list[np.ndarray] = []
    x_seq: list[np.ndarray] = []
    y: list[np.ndarray] = []
    for grid in range(series.shape[0]):
        for end in range(window, series.shape[1] - horizon + 1):
            x_static.append(static[grid])
            x_seq.append(series[grid, end - window : end, :])
            y.append(series[grid, end : end + horizon, :])
    return (
        np.asarray(x_static, dtype="float32"),
        np.asarray(x_seq, dtype="float32"),
        np.asarray(y, dtype="float32"),
    )


def split_grids(
    static: np.ndarray,
    series: np.ndarray,
    test_size: float = 0.30,
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    indices = np.arange(static.shape[0])
    rng.shuffle(indices)
    test_count = max(1, int(round(static.shape[0] * test_size)))
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]
    if train_idx.size == 0:
        raise ValueError("Not enough grids for the requested train/test split.")
    return (static[train_idx], series[train_idx]), (static[test_idx], series[test_idx])
