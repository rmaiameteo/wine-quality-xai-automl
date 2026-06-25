"""Tests for src.transforms — sign-preserving power transforms."""

import numpy as np
import pytest

from src.transforms import power_transform, transform_feature

# ── power_transform ──────────────────────────────────────────────────────────

class TestPowerTransformBasics:
    """Core contract: identity, sign, zero."""

    def test_power1_identity(self):
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.5])
        result = power_transform(x, power=1.0)
        np.testing.assert_allclose(result, x)

    def test_preserves_sign(self):
        x = np.array([-3.0, -0.5, 0.5, 3.0])
        for p in [1.0, 1.5, 2.0, 3.0]:
            result = power_transform(x, power=p)
            np.testing.assert_array_equal(np.sign(result), np.sign(x))

    def test_zero_always_zero(self):
        for p in [0.5, 1.0, 2.0, 3.0]:
            result = power_transform([0.0], power=p)
            assert result[0] == 0.0

    def test_power2_squared_sign(self):
        x = np.array([-3.0, -1.0, 1.0, 3.0])
        result = power_transform(x, power=2.0)
        expected = np.array([-9.0, -1.0, 1.0, 9.0])
        np.testing.assert_allclose(result, expected)


# ── transform_feature ────────────────────────────────────────────────────────

class TestTransformFeature:
    def test_transform_feature_p1(self):
        values = np.array([10.0, 12.0, 14.0])
        mean, std = 12.0, 2.0
        result = transform_feature(values, power=1.0, mean=mean, std=std)
        expected = (values - mean) / std
        np.testing.assert_allclose(result, expected)

    def test_transform_feature_zero_std(self):
        values = np.array([5.0, 5.0, 5.0])
        result = transform_feature(values, power=1.0, mean=5.0, std=0.0)
        np.testing.assert_allclose(result, [0.0, 0.0, 0.0])

    def test_transform_feature_power2(self):
        values = np.array([10.0, 14.0])
        mean, std = 12.0, 2.0
        result = transform_feature(values, power=2.0, mean=mean, std=std)
        centred = (values - mean) / std  # [-1, 1]
        expected = np.sign(centred) * np.abs(centred) ** 2  # [-1, 1]
        np.testing.assert_allclose(result, expected)


class TestPowerTransformEdgeCases:
    def test_negative_power_raises(self):
        with pytest.raises(ValueError, match="positive"):
            power_transform([1.0, 2.0], power=-1.0)

    def test_zero_power_raises(self):
        with pytest.raises(ValueError, match="positive"):
            power_transform([1.0], power=0.0)

    def test_scalar_input(self):
        result = power_transform(2.5, power=2.0)
        assert result.shape == ()
        np.testing.assert_allclose(result, 6.25)

    def test_fractional_power(self):
        result = power_transform([4.0, -4.0], power=0.5)
        np.testing.assert_allclose(result, [2.0, -2.0])

    def test_large_values(self):
        result = power_transform([1e10, -1e10], power=1.0)
        np.testing.assert_allclose(result, [1e10, -1e10])
