from __future__ import annotations

import numpy as np


def summarize_prediction(prediction: np.ndarray) -> dict[str, float]:
    """Return lightweight summary statistics without requiring a plotting backend."""
    return {
        "w10_min": float(np.min(prediction[..., 0])),
        "w10_max": float(np.max(prediction[..., 0])),
        "t2_min": float(np.min(prediction[..., 1])),
        "t2_max": float(np.max(prediction[..., 1])),
    }
