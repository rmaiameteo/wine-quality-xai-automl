"""Tests for src.model — WineQualityModel loading, variables, prediction."""

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.model import WineQualityModel


@pytest.fixture
def model() -> WineQualityModel:
    return WineQualityModel.default()


# ── Model Loading ────────────────────────────────────────────────────────────

class TestModelLoading:
    def test_model_loads_successfully(self, model):
        assert model is not None

    def test_model_has_required_fields(self, model):
        assert hasattr(model, "target")
        assert hasattr(model, "intercept")
        assert hasattr(model, "components")
        assert hasattr(model, "means")
        assert hasattr(model, "stds")

    def test_target_correct(self, model):
        assert model.target == "quality"

    def test_intercept_finite(self, model):
        assert math.isfinite(model.intercept)

    def test_components_not_empty(self, model):
        assert len(model.components) > 0

    def test_feature_importance_sums_100(self, model):
        total = sum(model.feature_importance.values())
        assert total == pytest.approx(100.0, abs=0.1)


# ── Variables ────────────────────────────────────────────────────────────────

class TestVariables:
    def test_variables_returns_set(self, model):
        assert isinstance(model.variables, set)

    def test_target_not_in_variables(self, model):
        assert model.target not in model.variables


# ── Prediction ───────────────────────────────────────────────────────────────

class TestPrediction:
    def _avg_row(self, model: WineQualityModel) -> dict[str, float]:
        return dict(model.means)

    def test_prediction_returns_float(self, model):
        result = model.predict_one(self._avg_row(model))
        assert isinstance(result, float)

    def test_prediction_finite(self, model):
        result = model.predict_one(self._avg_row(model))
        assert math.isfinite(result)

    def test_average_client_near_intercept(self, model):
        result = model.predict_one(self._avg_row(model))
        assert result == pytest.approx(model.intercept, abs=0.15)

    def test_good_client_greater_than_bad(self, model):
        good = self._avg_row(model)
        good["alcohol"] = 13.0
        good["sulphates"] = 0.9
        good["volatile acidity"] = 0.3

        bad = self._avg_row(model)
        bad["alcohol"] = 9.0
        bad["sulphates"] = 0.4
        bad["volatile acidity"] = 0.9

        assert model.predict_one(good) > model.predict_one(bad)

    def test_sensitive_to_alcohol(self, model):
        row_low = self._avg_row(model)
        row_low["alcohol"] = 9.0
        row_high = self._avg_row(model)
        row_high["alcohol"] = 13.0
        assert model.predict_one(row_high) != model.predict_one(row_low)

    def test_missing_variable_uses_mean(self, model):
        full = self._avg_row(model)
        partial = {k: v for k, v in full.items() if k != "alcohol"}
        assert model.predict_one(partial) == pytest.approx(
            model.predict_one(full), abs=0.01
        )

    def test_rules_work(self, model):
        extreme = self._avg_row(model)
        extreme["alcohol"] = 100.0
        result = model.predict_one(extreme)
        assert result <= 10.0

    def test_predict_dataframe_returns_array(self, model):
        df = pd.DataFrame([self._avg_row(model)] * 5)
        result = model.predict(df)
        assert isinstance(result, np.ndarray)

    def test_predict_dataframe_consistent(self, model):
        row = self._avg_row(model)
        df = pd.DataFrame([row] * 3)
        result = model.predict(df)
        expected = model.predict_one(row)
        np.testing.assert_allclose(result, expected, atol=1e-10)


# ── Persistence ──────────────────────────────────────────────────────────────

class TestPersistence:
    def test_save_load_roundtrip(self, model):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            loaded = WineQualityModel.load(path)
            assert loaded.target == model.target
            assert loaded.intercept == model.intercept
            assert len(loaded.components) == len(model.components)

    def test_to_dict_from_dict(self, model):
        d = model.to_dict()
        restored = WineQualityModel.from_dict(d)
        assert restored.predict_one(dict(model.means)) == pytest.approx(
            model.predict_one(dict(model.means)), abs=1e-10
        )


# ── Edge cases for uncovered branches ────────────────────────────────────────

class TestModelEdgeCases:
    def test_predict_empty_row_uses_all_means(self, model):
        result = model.predict_one({})
        assert math.isfinite(result)

    def test_predict_partial_features(self, model):
        row = {"alcohol": 12.0, "sulphates": 0.8}
        result = model.predict_one(row)
        assert math.isfinite(result)

    def test_model_no_rules(self):
        model = WineQualityModel.default()
        model.rules = []
        row = dict(model.means)
        row["alcohol"] = 100.0
        result = model.predict_one(row)
        assert math.isfinite(result)

    def test_predict_with_nan_produces_intercept(self):
        model = WineQualityModel.default()
        model.rules = []  # remove clamp so NaN can propagate
        row = {k: float("nan") for k in model.means}
        result = model.predict_one(row)
        assert result == model.intercept

    def test_variables_no_overlap_with_target(self, model):
        for comp in model.components:
            assert model.target not in comp.variables

    def test_feature_importance_all_positive(self, model):
        for name, imp in model.feature_importance.items():
            assert imp >= 0, f"{name} has negative importance"

    def test_predict_dataframe_length(self, model):
        rows = [dict(model.means)] * 7
        df = pd.DataFrame(rows)
        result = model.predict(df)
        assert len(result) == 7

    def test_component_contribution_interaction(self, model):
        row = dict(model.means)
        row["residual sugar"] = 5.0
        row["citric acid"] = 0.5
        result = model.predict_one(row)
        assert math.isfinite(result)
