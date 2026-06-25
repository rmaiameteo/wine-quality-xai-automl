"""Robustness tests — extreme, negative, zero, and large-array inputs."""

import math

import numpy as np
import pandas as pd
import pytest

from src.model import WineQualityModel
from src.scoring import composite_score


@pytest.fixture
def model() -> WineQualityModel:
    return WineQualityModel.default()


class TestRobustness:
    def _avg_row(self, model: WineQualityModel) -> dict[str, float]:
        return dict(model.means)

    def test_prediction_extreme_values(self, model):
        row = {k: 1e6 for k in model.means}
        result = model.predict_one(row)
        assert math.isfinite(result)

    def test_prediction_negative_values(self, model):
        row = {k: -10.0 for k in model.means}
        result = model.predict_one(row)
        assert math.isfinite(result)

    def test_prediction_zeros(self, model):
        row = {k: 0.0 for k in model.means}
        result = model.predict_one(row)
        assert math.isfinite(result)

    def test_score_large_arrays(self):
        rng = np.random.RandomState(123)
        n = 100_000
        y_true = rng.randn(n) * 2 + 5
        y_pred = y_true + rng.randn(n) * 0.5
        score = composite_score(y_true, y_pred)
        assert math.isfinite(score)

    def test_prediction_all_same_value(self, model):
        row = {k: 42.0 for k in model.means}
        result = model.predict_one(row)
        assert math.isfinite(result)

    def test_prediction_very_small_values(self, model):
        row = {k: 1e-15 for k in model.means}
        result = model.predict_one(row)
        assert math.isfinite(result)

    def test_prediction_mixed_extreme(self, model):
        row = dict(model.means)
        row["alcohol"] = 1e6
        row["density"] = -1e6
        result = model.predict_one(row)
        assert math.isfinite(result)

    def test_score_identical_arrays(self):
        y = np.array([5.0, 5.0, 5.0, 5.0])
        score = composite_score(y, y)
        assert math.isfinite(score)

    def test_dataframe_with_extra_columns(self, model):
        row = dict(model.means)
        row["spurious_column"] = 999.0
        df = pd.DataFrame([row] * 3)
        result = model.predict(df)
        assert len(result) == 3
        for v in result:
            assert math.isfinite(v)
