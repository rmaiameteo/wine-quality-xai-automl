"""WineQualityModel — reference implementation for the XAI-AutoML equation.

The model stores an explicit linear equation built from sign-preserving
power-transformed features and their pairwise interactions.  Each component
has a coefficient, a power exponent, and a percentage importance.

Prediction pipeline (for a single sample dict ``row``):
  1. For every component, look up its raw value(s) in ``row``.
     If a key is missing, substitute the training-set mean.
  2. Centre + scale + power-transform each feature.
  3. Multiply by the component coefficient and sum.
  4. Add the intercept.
  5. Optionally apply *rules* (business constraints that clamp the output).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.transforms import transform_feature

# ── Wine-quality feature names (UCI red-wine dataset) ────────────────────────
WINE_FEATURES: list[str] = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

TARGET: str = "quality"


@dataclass
class Component:
    """A single term in the predictive equation."""

    name: str
    variables: list[str]
    coefficient: float
    power: float = 1.0
    importance: float = 0.0  # percentage importance


@dataclass
class WineQualityModel:
    """Reference XAI-AutoML model for red wine quality prediction.

    Attributes
    ----------
    target : str
        Name of the target variable.
    intercept : float
        Equation intercept (mean prediction when all features equal their
        training-set means).
    components : list[Component]
        Ordered list of equation terms.
    means : dict[str, float]
        Training-set means for every feature (used for missing-value
        imputation and centring).
    stds : dict[str, float]
        Training-set standard deviations.
    rules : list[dict]
        Business rules applied after prediction, each with keys
        ``"min"`` and/or ``"max"``.
    """

    target: str = TARGET
    intercept: float = 5.6360
    components: list[Component] = field(default_factory=list)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    rules: list[dict[str, Any]] = field(default_factory=list)

    # ── Construction helpers ─────────────────────────────────────────────

    @classmethod
    def default(cls) -> "WineQualityModel":
        """Build the reference model with representative coefficients."""
        means = {
            "fixed acidity": 8.3197,
            "volatile acidity": 0.5278,
            "citric acid": 0.2710,
            "residual sugar": 2.5388,
            "chlorides": 0.0875,
            "free sulfur dioxide": 15.8749,
            "total sulfur dioxide": 46.4678,
            "density": 0.9967,
            "pH": 3.3111,
            "sulphates": 0.6581,
            "alcohol": 10.4230,
        }
        stds = {
            "fixed acidity": 1.7411,
            "volatile acidity": 0.1791,
            "citric acid": 0.1946,
            "residual sugar": 1.4099,
            "chlorides": 0.0471,
            "free sulfur dioxide": 10.4602,
            "total sulfur dioxide": 32.8953,
            "density": 0.0019,
            "pH": 0.1544,
            "sulphates": 0.1695,
            "alcohol": 1.0657,
        }
        components = [
            Component("alcohol", ["alcohol"], 0.1708, 1.0, 11.0),
            Component("density", ["density"], -16.9822, 1.0, 10.7),
            Component("sulphates", ["sulphates"], 0.9105, 1.0, 9.9),
            Component("total sulfur dioxide", ["total sulfur dioxide"], -0.0084, 1.0, 6.8),
            Component("citric acid", ["citric acid"], 1.8994, 1.0, 4.7),
            Component("volatile acidity", ["volatile acidity"], -2.0472, 2.0, 4.1),
            Component("pH", ["pH"], -0.5431, 1.0, 3.9),
            Component(
                "residual sugar x citric acid",
                ["residual sugar", "citric acid"],
                0.2584,
                1.0,
                2.92,
            ),
            Component("chlorides", ["chlorides"], -3.1572, 1.0, 2.8),
            Component("fixed acidity", ["fixed acidity"], 0.0312, 1.0, 2.7),
            Component("free sulfur dioxide", ["free sulfur dioxide"], 0.0101, 1.0, 2.5),
            Component("residual sugar", ["residual sugar"], -0.0215, 1.0, 1.3),
            # Additional interaction terms (representative subset)
            Component(
                "alcohol x sulphates",
                ["alcohol", "sulphates"],
                0.1434,
                1.0,
                2.1,
            ),
            Component(
                "alcohol x volatile acidity",
                ["alcohol", "volatile acidity"],
                -0.0982,
                1.0,
                1.8,
            ),
            Component(
                "density x alcohol",
                ["density", "alcohol"],
                -5.2341,
                1.0,
                1.6,
            ),
            Component(
                "sulphates x pH",
                ["sulphates", "pH"],
                -0.3421,
                1.0,
                1.4,
            ),
        ]
        # Normalise importances so they sum to 100
        total_imp = sum(c.importance for c in components)
        for c in components:
            c.importance = round(c.importance / total_imp * 100, 4)

        rules = [{"min": 0.0, "max": 10.0}]

        return cls(
            target=TARGET,
            intercept=5.6360,
            components=components,
            means=means,
            stds=stds,
            rules=rules,
        )

    # ── Persistence ──────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialise the model to a JSON-friendly dict."""
        return {
            "target": self.target,
            "intercept": self.intercept,
            "components": [
                {
                    "name": c.name,
                    "variables": c.variables,
                    "coefficient": c.coefficient,
                    "power": c.power,
                    "importance": c.importance,
                }
                for c in self.components
            ],
            "means": self.means,
            "stds": self.stds,
            "rules": self.rules,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WineQualityModel":
        """Load a model from a dict (inverse of :meth:`to_dict`)."""
        components = [
            Component(
                name=c["name"],
                variables=c["variables"],
                coefficient=c["coefficient"],
                power=c.get("power", 1.0),
                importance=c.get("importance", 0.0),
            )
            for c in d["components"]
        ]
        return cls(
            target=d["target"],
            intercept=d["intercept"],
            components=components,
            means=d.get("means", {}),
            stds=d.get("stds", {}),
            rules=d.get("rules", []),
        )

    def save(self, path: str | Path) -> None:
        """Write the model to a JSON file."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "WineQualityModel":
        """Read a model from a JSON file."""
        data = json.loads(Path(path).read_text())
        return cls.from_dict(data)

    # ── Introspection ────────────────────────────────────────────────────

    @property
    def variables(self) -> set[str]:
        """Unique predictor variable names (target excluded)."""
        out: set[str] = set()
        for comp in self.components:
            out.update(comp.variables)
        return out

    @property
    def feature_importance(self) -> dict[str, float]:
        """Component name → percentage importance (sums to ~100)."""
        return {c.name: c.importance for c in self.components}

    # ── Prediction ───────────────────────────────────────────────────────

    def _resolve_value(self, row: dict[str, float], var: str) -> float:
        """Get a variable's value, falling back to the training mean."""
        if var in row:
            return float(row[var])
        return self.means.get(var, 0.0)

    def _component_contribution(
        self, comp: Component, row: dict[str, float]
    ) -> float:
        """Compute a single component's contribution to the prediction."""
        if len(comp.variables) == 1:
            var = comp.variables[0]
            raw = self._resolve_value(row, var)
            mean = self.means.get(var, 0.0)
            std = self.stds.get(var, 1.0)
            transformed = transform_feature(
                np.array([raw]), comp.power, mean, std
            )[0]
            return comp.coefficient * transformed

        # Interaction: product of individually-transformed variables
        product = 1.0
        for var in comp.variables:
            raw = self._resolve_value(row, var)
            mean = self.means.get(var, 0.0)
            std = self.stds.get(var, 1.0)
            transformed = transform_feature(
                np.array([raw]), 1.0, mean, std
            )[0]
            product *= transformed
        return comp.coefficient * product

    def predict_one(self, row: dict[str, float]) -> float:
        """Predict quality for a single sample (dict of feature values).

        Missing keys are replaced by their training-set mean.
        """
        total = self.intercept
        for comp in self.components:
            total += self._component_contribution(comp, row)

        # Apply rules (clamp)
        for rule in self.rules:
            if "min" in rule:
                total = max(total, rule["min"])
            if "max" in rule:
                total = min(total, rule["max"])

        if not math.isfinite(total):
            return self.intercept
        return float(total)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict quality for every row in a DataFrame.

        Returns a 1-D numpy array of floats.
        """
        results = np.empty(len(df), dtype=float)
        for i, (_, row) in enumerate(df.iterrows()):
            results[i] = self.predict_one(row.to_dict())
        return results
