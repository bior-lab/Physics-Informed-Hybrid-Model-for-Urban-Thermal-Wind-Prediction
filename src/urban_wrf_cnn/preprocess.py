from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import numpy as np


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyYAML is required to read YAML config files.") from exc
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def save_prediction(path: str | Path, prediction: np.ndarray | dict[str, np.ndarray], metadata: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = metadata or {}
    if path.suffix.lower() == ".nc":
        if isinstance(prediction, dict):
            raise ValueError("NetCDF output currently expects a single prediction array.")
        try:
            import xarray as xr
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("Install urban-wrf-cnn[netcdf] to write NetCDF outputs.") from exc
        ds = xr.Dataset(
            {
                "w10": (("sample", "hour"), prediction[..., 0]),
                "t2": (("sample", "hour"), prediction[..., 1]),
            },
            attrs={key: str(value) for key, value in metadata.items()},
        )
        ds.to_netcdf(path)
    elif isinstance(prediction, dict):
        payload = {
            key: np.asarray(value).astype("float32") if np.asarray(value).dtype.kind in {"f", "i", "u"} else np.asarray(value)
            for key, value in prediction.items()
        }
        np.savez_compressed(path, **payload, metadata=json.dumps(metadata))
    else:
        np.savez_compressed(path, prediction=prediction.astype("float32"), metadata=json.dumps(metadata))
    return path
