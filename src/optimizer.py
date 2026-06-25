"""Optimizer utilities: linear fitting and Variance Inflation Factor (VIF).

These helpers support the XAI-AutoML component-selection loop:

* :func:`fit_linear` — OLS fit of a single candidate column against the
  residual target, returning coefficient and intercept.
* :func:`compute_vif` — VIF of a candidate column against all columns
  already selected, used to reject multicollinear components.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def fit_linear(
    x: ArrayLike,
    y: ArrayLike,
) -> dict[str, float]:
    """Ordinary least-squares fit of *y* on a single predictor *x*.

    Parameters
    ----------
    x, y : array-like
        1-D arrays of the same length.

    Returns
    -------
    dict
        ``{"coef": float, "intercept": float, "r2": float}``

    Notes
    -----
    When the variance of *x* is zero the coefficient is set to 0 and the
    intercept equals the mean of *y* (the best constant predictor).
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    x_mean = np.mean(x)
    y_mean = np.mean(y)

    x_centred = x - x_mean
    y_centred = y - y_mean

    var_x = np.dot(x_centred, x_centred)

    if var_x < 1e-30:
        return {"coef": 0.0, "intercept": float(y_mean), "r2": 0.0}

    coef = float(np.dot(x_centred, y_centred) / var_x)
    intercept = float(y_mean - coef * x_mean)

    y_pred = coef * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum(y_centred ** 2)
    r2 = 0.0 if ss_tot < 1e-30 else float(1.0 - ss_res / ss_tot)

    return {"coef": coef, "intercept": intercept, "r2": r2}


def compute_vif(
    candidate: ArrayLike,
    existing: ArrayLike | None = None,
) -> float:
    """Variance Inflation Factor of *candidate* against *existing* columns.

    VIF = 1 / (1 - R²)  where R² comes from regressing *candidate* on the
    *existing* columns via ordinary least squares.

    Parameters
    ----------
    candidate : array-like, shape (n,)
        The column being evaluated.
    existing : array-like, shape (n, p) or None
        Matrix of already-selected columns.  If ``None`` or empty, VIF = 1.

    Returns
    -------
    float
        VIF value.  1.0 means no collinearity; values > 5–10 are
        traditionally considered problematic.
    """
    candidate = np.asarray(candidate, dtype=float).ravel()

    if existing is None:
        return 1.0

    existing = np.asarray(existing, dtype=float)
    if existing.ndim == 1:
        existing = existing.reshape(-1, 1)
    if existing.shape[1] == 0:
        return 1.0

    # Add intercept column
    n = existing.shape[0]
    X = np.column_stack([np.ones(n), existing])

    # OLS: candidate ~ existing
    try:
        beta, _, _, _ = np.linalg.lstsq(X, candidate, rcond=None)
    except np.linalg.LinAlgError:
        return 1.0

    predicted = X @ beta
    ss_res = np.sum((candidate - predicted) ** 2)
    ss_tot = np.sum((candidate - np.mean(candidate)) ** 2)

    if ss_tot < 1e-30:
        return 1.0

    r2 = 1.0 - ss_res / ss_tot
    r2 = min(r2, 1.0 - 1e-15)  # avoid division by zero

    return float(1.0 / (1.0 - r2))
