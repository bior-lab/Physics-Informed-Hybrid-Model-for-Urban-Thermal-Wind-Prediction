"""UrbanWRF-CNN tools for WRF-LCZ driven thermal-wind boundary generation."""

__version__ = "0.2.0"

from .dataset import DEFAULT_FEATURE_NAMES, LEGACY_REVISION1_FEATURE_NAMES
from .models import UrbanWRFCNN

__all__ = ["UrbanWRFCNN", "DEFAULT_FEATURE_NAMES", "LEGACY_REVISION1_FEATURE_NAMES", "__version__"]
