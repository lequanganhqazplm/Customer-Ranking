"""Random Forest spend regressor, independent of the rank classifier."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.models.spend_regression import SpendRankRegressor


class RandomForestRegressorRankModel(SpendRankRegressor):
    def __init__(self, n_estimators=100, max_depth=10, min_samples_split=2,
                 min_samples_leaf=2, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _make_pipeline(self):
        return Pipeline([("regressor", RandomForestRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            min_samples_split=self.min_samples_split, min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state, n_jobs=self.n_jobs,
        ))])

    @property
    def feature_importances_(self):
        self._check_is_fitted()
        return self.estimator_.feature_importances_
