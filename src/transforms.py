"""Sign-preserving power transforms used by the XAI-AutoML framework.

The core idea: raise a value to a given power while **preserving its sign**.
This lets the model capture non-linear relationships (quadratic, cubic, …)
without flipping the direction of the effect.

    transform(x, p) = sign(x) * |x|^p

Properties guaranteed for every finite input:
  * power 1 → identity
  * zero input → zero output
  * sign is always preserved
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def power_transform(x: ArrayLike, power: float) -> np.ndarray:
    """Apply a sign-preserving power transform.

    Parameters
    ----------
    x : array-like
        Input values (scalar, list, or ndarray).
    power : float
        Exponent to apply.  Must be > 0.

    Returns
    -------
    np.ndarray
        Transformed values with the same shape as *x*.

    Raises
    ------
    ValueError
        If *power* is not positive.
    """
    if power <= 0:
        raise ValueError(f"power must be positive, got {power}")

    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.abs(x) ** power


def transform_feature(
    values: ArrayLike,
    power: float,
    mean: float,
    std: float,
) -> np.ndarray:
    """Centre, scale, then apply a sign-preserving power transform.

    The three-step pipeline:
      1. Centre by subtracting *mean*.
      2. Scale by dividing by *std* (skip when std ≈ 0).
      3. Apply :func:`power_transform` with the given *power*.

    Parameters
    ----------
    values : array-like
        Raw feature values.
    power : float
        Exponent for the power transform.
    mean : float
        Feature mean (used for centring).
    std : float
        Feature standard deviation (used for scaling).

    Returns
    -------
    np.ndarray
        Transformed feature values.
    """
    values = np.asarray(values, dtype=float)
    centred = values - mean
    if std > 1e-12:
        centred = centred / std
    return power_transform(centred, power)
