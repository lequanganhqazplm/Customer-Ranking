"""Ridge spend regression with training-only feature standardization."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.spend_regression import SpendRankRegressor


class RidgeRegressionRankModel(SpendRankRegressor):
    def __init__(self, alpha=1.0, fit_intercept=True, random_state=42):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.random_state = random_state

    def _make_pipeline(self):
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and non-negative.")
        return Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept, random_state=self.random_state)),
        ])

    @property
    def scaler_(self):
        if not hasattr(self, "pipeline_"):
            raise AttributeError("RidgeRegressionRankModel is not fitted.")
        return self.pipeline_.named_steps["scaler"]

    def get_coefficients(self):
        """Coefficients apply to standardized features, not original units."""
        self._check_is_fitted()
        return pd.DataFrame({
            "Feature": self.feature_names_in_, "Coefficient": self.estimator_.coef_,
        }).sort_values("Coefficient", key=abs, ascending=False).reset_index(drop=True)
