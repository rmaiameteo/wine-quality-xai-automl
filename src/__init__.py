"""Wine Quality XAI-AutoML — open-source reference modules."""

from src.model import WineQualityModel
from src.optimizer import compute_vif, fit_linear
from src.scoring import composite_score
from src.transforms import power_transform, transform_feature

__all__ = [
    "power_transform",
    "transform_feature",
    "composite_score",
    "fit_linear",
    "compute_vif",
    "WineQualityModel",
]
