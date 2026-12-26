"""Shared spend-to-rank contract for the new regression estimators."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from src.feature_engineering import FEATURE_COLUMNS, assign_customer_rank, fit_rank_thresholds
from src.models.linear_regression_model import _validate_target_vector


class SpendRankRegressor(RegressorMixin, BaseEstimator):
    """Fit a self-contained sklearn pipeline on historical features only.

    Concrete subclasses supply the estimator; the spend clipping and rank
    conversion follow LinearRegressionRankModel without modifying it.
    """

    def fit(self, X, y, thresholds=None):
        features = self._features(X)
        target = _validate_target_vector(y)
        if len(features) != len(target):
            raise ValueError("Feature and target counts must match.")
        learned = fit_rank_thresholds(target)
        if thresholds is not None and thresholds != learned:
            raise ValueError("Thresholds must match the positive training spends.")
        pipeline = self._make_pipeline()
        pipeline.fit(features, target)
        self.pipeline_ = pipeline
        self.estimator_ = pipeline.named_steps["regressor"]
        self.thresholds_ = learned
        self.feature_names_in_ = tuple(FEATURE_COLUMNS)
        self.n_features_in_ = len(FEATURE_COLUMNS)
        return self

    def predict(self, X):
        self._check_is_fitted()
        predicted = np.asarray(self.pipeline_.predict(self._features(X)), dtype=float)
        if predicted.ndim != 1 or not np.isfinite(predicted).all():
            raise ValueError("Spend predictions must be finite and one-dimensional.")
        return np.maximum(predicted, 0.0)

    def predict_rank(self, X):
        self._check_is_fitted()
        return np.asarray(assign_customer_rank(self.predict(X), self.thresholds_.q50, self.thresholds_.q85))

    def _check_is_fitted(self):
        if not hasattr(self, "pipeline_"):
            raise ValueError(f"{type(self).__name__} must be fitted before prediction.")

    @staticmethod
    def _features(X):
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("X must be a non-empty DataFrame of historical features.")
        if tuple(X.columns) != FEATURE_COLUMNS:
            raise ValueError(f"X must contain exactly these ordered historical features: {list(FEATURE_COLUMNS)}")
        values = X.apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError("Historical features must contain finite numeric values.")
        return values
