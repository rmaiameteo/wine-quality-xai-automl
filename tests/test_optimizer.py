"""Tests for src.optimizer — linear fitting and VIF."""

import numpy as np
import pytest

from src.optimizer import compute_vif, fit_linear


class TestFitLinear:
    def test_fit_linear_perfect(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = 2.0 * x + 3.0
        result = fit_linear(x, y)
        assert result["coef"] == pytest.approx(2.0, abs=1e-10)
        assert result["intercept"] == pytest.approx(3.0, abs=1e-10)
        assert result["r2"] == pytest.approx(1.0, abs=1e-10)

    def test_fit_zero_variance(self):
        x = np.full(5, 3.0)
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = fit_linear(x, y)
        assert result["coef"] == 0.0
        assert result["intercept"] == pytest.approx(np.mean(y))


class TestVIF:
    def test_vif_no_existing(self):
        candidate = np.array([1.0, 2.0, 3.0])
        assert compute_vif(candidate, None) == 1.0

    def test_vif_independent_low(self):
        rng = np.random.RandomState(42)
        n = 200
        candidate = rng.randn(n)
        existing = rng.randn(n, 3)
        vif = compute_vif(candidate, existing)
        assert vif < 2.0

    def test_vif_collinear_high(self):
        rng = np.random.RandomState(42)
        n = 200
        base = rng.randn(n)
        candidate = base + rng.randn(n) * 0.01
        existing = base.reshape(-1, 1)
        vif = compute_vif(candidate, existing)
        assert vif > 10.0


class TestVIFEdgeCases:
    def test_vif_1d_existing(self):
        rng = np.random.RandomState(42)
        n = 100
        candidate = rng.randn(n)
        existing = rng.randn(n)  # 1-D, not 2-D
        vif = compute_vif(candidate, existing)
        assert vif >= 1.0

    def test_vif_empty_existing(self):
        candidate = np.array([1.0, 2.0, 3.0])
        existing = np.empty((3, 0))
        assert compute_vif(candidate, existing) == 1.0

    def test_vif_constant_candidate(self):
        candidate = np.full(50, 5.0)
        existing = np.random.RandomState(0).randn(50, 2)
        vif = compute_vif(candidate, existing)
        assert vif == 1.0


class TestFitLinearEdgeCases:
    def test_fit_with_noise(self):
        rng = np.random.RandomState(0)
        x = np.linspace(0, 10, 100)
        y = 3.0 * x + 1.0 + rng.randn(100) * 0.1
        result = fit_linear(x, y)
        assert result["coef"] == pytest.approx(3.0, abs=0.1)
        assert result["intercept"] == pytest.approx(1.0, abs=0.2)
        assert 0 < result["r2"] <= 1.0

    def test_fit_negative_slope(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = -2.0 * x + 10.0
        result = fit_linear(x, y)
        assert result["coef"] == pytest.approx(-2.0, abs=1e-10)

    def test_fit_single_point(self):
        result = fit_linear([5.0], [3.0])
        assert result["coef"] == 0.0
        assert result["intercept"] == pytest.approx(3.0)
