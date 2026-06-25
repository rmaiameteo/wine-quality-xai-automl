"""Tests for src.scoring — composite scoring metric."""

import numpy as np
import pytest

from src.scoring import bias, composite_score, compute_diagnostics, r_squared, rmse


class TestScoringMetric:
    def test_score_perfect_prediction(self):
        y = np.array([3.0, 5.0, 7.0, 9.0])
        score = composite_score(y, y)
        assert score == pytest.approx(0.35 + 0.20 + 0.15, abs=1e-6)

    def test_score_constant_prediction(self):
        y_true = np.array([3.0, 5.0, 7.0, 9.0])
        y_pred = np.full_like(y_true, np.mean(y_true))
        score = composite_score(y_true, y_pred)
        assert score < composite_score(y_true, y_true)

    def test_score_constant_target(self):
        y_true = np.full(10, 5.0)
        y_pred = np.full(10, 5.0)
        score = composite_score(y_true, y_pred)
        assert np.isfinite(score)

    def test_score_with_bias(self):
        y_true = np.array([3.0, 5.0, 7.0, 9.0])
        y_unbiased = y_true.copy()
        y_biased = y_true + 1.0
        assert composite_score(y_true, y_unbiased) > composite_score(y_true, y_biased)

    def test_score_monotonically_better(self):
        y_true = np.array([3.0, 5.0, 7.0, 9.0])
        noise_small = y_true + np.array([0.1, -0.1, 0.1, -0.1])
        noise_large = y_true + np.array([1.0, -1.0, 1.0, -1.0])
        assert composite_score(y_true, noise_small) > composite_score(y_true, noise_large)


class TestScoringEdgeCases:
    def test_mismatched_length_raises(self):
        with pytest.raises(ValueError, match="same length"):
            composite_score([1.0, 2.0], [1.0])

    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="not be empty"):
            composite_score([], [])

    def test_custom_weights(self):
        y_true = np.array([3.0, 5.0, 7.0, 9.0])
        weights = {"r2": 1.0, "slope": 0.0, "var_ratio": 0.0, "bias": 0.0, "rmse": 0.0}
        score = composite_score(y_true, y_true, weights=weights)
        assert score == pytest.approx(1.0, abs=1e-10)

    def test_single_element(self):
        score = composite_score([5.0], [5.0])
        assert np.isfinite(score)


class TestDiagnostics:
    def test_compute_diagnostics_keys(self):
        y = np.array([1.0, 2.0, 3.0])
        d = compute_diagnostics(y, y)
        assert set(d.keys()) == {"r2", "slope", "var_ratio", "bias", "rmse", "score"}

    def test_compute_diagnostics_perfect(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        d = compute_diagnostics(y, y)
        assert d["r2"] == pytest.approx(1.0)
        assert d["bias"] == pytest.approx(0.0)
        assert d["rmse"] == pytest.approx(0.0)

    def test_compute_diagnostics_with_error(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 2.5, 3.5])
        d = compute_diagnostics(y_true, y_pred)
        assert d["bias"] == pytest.approx(0.5)
        assert d["rmse"] > 0


class TestIndividualDiagnostics:
    def test_r_squared_perfect(self):
        y = np.array([1.0, 2.0, 3.0])
        assert r_squared(y, y) == pytest.approx(1.0)

    def test_r_squared_zero_ss_tot_perfect(self):
        y = np.full(5, 3.0)
        assert r_squared(y, y) == 1.0

    def test_r_squared_zero_ss_tot_imperfect(self):
        y_true = np.full(5, 3.0)
        y_pred = np.array([3.0, 3.1, 2.9, 3.0, 3.0])
        assert r_squared(y_true, y_pred) == 0.0

    def test_rmse_zero(self):
        y = np.array([1.0, 2.0, 3.0])
        assert rmse(y, y) == 0.0

    def test_bias_positive(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 3.0, 4.0])
        assert bias(y_true, y_pred) == pytest.approx(1.0)
