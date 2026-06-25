"""Proprietary composite scoring metric for the XAI-AutoML framework.

The metric combines five diagnostics into a single number so that model
selection considers more than just RMSE:

    composite = w_r2 * R²
              + w_slope * (1 - |slope - 1|)
              + w_varratio * (1 - |σ_pred/σ_obs - 1|)
              - w_bias * |bias|
              - w_rmse * RMSE

Higher is better.  A perfect prediction returns R² = 1, slope = 1,
variance ratio = 1, bias = 0, RMSE = 0 → score = w_r2 + w_slope + w_varratio.

Default weights (from benchmark):
    w_r2 = 0.35, w_slope = 0.20, w_varratio = 0.15,
    w_bias = 0.10, w_rmse = 0.20

These weights are *not* tuned on any data — they encode the judgement that
explainability-relevant diagnostics (slope, variance ratio) matter alongside
accuracy.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

# ── Default weights ──────────────────────────────────────────────────────────
DEFAULT_WEIGHTS: dict[str, float] = {
    "r2": 0.35,
    "slope": 0.20,
    "var_ratio": 0.15,
    "bias": 0.10,
    "rmse": 0.20,
}


# ── Individual diagnostics ───────────────────────────────────────────────────

def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination (R²)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0.0:
        return 0.0 if ss_res > 0 else 1.0
    return float(1.0 - ss_res / ss_tot)


def regression_slope(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """OLS slope of y_pred regressed on y_true (ideal = 1)."""
    x = y_pred - np.mean(y_pred)
    y = y_true - np.mean(y_true)
    denom = np.dot(x, x)
    if denom == 0.0:
        return 0.0
    return float(np.dot(x, y) / denom)


def variance_ratio(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Ratio σ_pred / σ_obs (ideal = 1)."""
    std_pred = np.std(y_pred, ddof=0)
    std_obs = np.std(y_true, ddof=0)
    if std_obs == 0.0:
        return 0.0
    return float(std_pred / std_obs)


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean prediction error (bias = mean(pred) - mean(obs))."""
    return float(np.mean(y_pred) - np.mean(y_true))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ── Composite score ──────────────────────────────────────────────────────────

def composite_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    weights: dict[str, float] | None = None,
) -> float:
    """Compute the composite scoring metric.

    Parameters
    ----------
    y_true, y_pred : array-like
        Observed and predicted values (1-D, same length).
    weights : dict, optional
        Override the default component weights.

    Returns
    -------
    float
        Composite score (higher is better).
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("inputs must not be empty")

    w = {**DEFAULT_WEIGHTS, **(weights or {})}

    r2 = r_squared(y_true, y_pred)
    sl = regression_slope(y_true, y_pred)
    vr = variance_ratio(y_true, y_pred)
    b = bias(y_true, y_pred)
    r = rmse(y_true, y_pred)

    score = (
        w["r2"] * r2
        + w["slope"] * max(0.0, 1.0 - abs(sl - 1.0))
        + w["var_ratio"] * max(0.0, 1.0 - abs(vr - 1.0))
        - w["bias"] * abs(b)
        - w["rmse"] * r
    )
    return float(score)


def compute_diagnostics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> dict[str, float]:
    """Return all individual diagnostics as a dict."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return {
        "r2": r_squared(y_true, y_pred),
        "slope": regression_slope(y_true, y_pred),
        "var_ratio": variance_ratio(y_true, y_pred),
        "bias": bias(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "score": composite_score(y_true, y_pred),
    }
