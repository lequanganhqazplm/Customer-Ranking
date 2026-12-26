"""Logistic Regression rank classifier and isolated training runner.

Example, using an output directory that does not already exist:
    python -m src.models.train_logistic_regression --output-dir outputs/runs/rank-logistic_regression-run-01
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import src.data_loader as data_loader
from src.evaluation_sets import evaluation_set_id as _registered_evaluation_set_id
from src.evaluate import evaluate_classification, make_model_result, write_model_results
from src.feature_engineering import FEATURE_COLUMNS, RANK_ORDER, build_customer_dataset, split_customer_dataset
from src.predict import build_model_input
from src.preprocessing import clean_transactions


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_C = 1.0
DEFAULT_MAX_ITER = 1000
DEFAULT_SOLVER = "lbfgs"
DEFAULT_CLASS_WEIGHT = None


class LogisticRegressionRankClassifier(ClassifierMixin, BaseEstimator):
    """Fit a scaled LogisticRegression classifier on the agreed historical features."""

    def __init__(
        self,
        C: float = DEFAULT_C,
        max_iter: int = DEFAULT_MAX_ITER,
        solver: str = DEFAULT_SOLVER,
        class_weight: str | dict | None = DEFAULT_CLASS_WEIGHT,
        random_state: int = 42,
    ):
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.solver = solver
        self.class_weight = class_weight
        self.random_state = int(random_state)

    def fit(self, X, y):
        if not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("C must be a finite positive number.")
        if self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")
        features = _validate_features(X)
        labels = _validate_labels(y, len(features))
        if len(np.unique(labels)) < 2:
            raise ValueError("Logistic Regression requires at least two distinct rank classes in y.")

        self.feature_names_in_ = np.asarray(FEATURE_COLUMNS, dtype=object)
        self.n_features_in_ = len(FEATURE_COLUMNS)
        self.scaler_ = StandardScaler()
        scaled_features = self.scaler_.fit_transform(features)
        self.estimator_ = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            solver=self.solver,
            class_weight=self.class_weight,
            random_state=self.random_state,
        )
        self.estimator_.fit(scaled_features, labels)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        self._check_is_fitted()
        features = _validate_features(X)
        self._check_columns(features)
        scaled_features = self.scaler_.transform(features)
        predictions = self.estimator_.predict(scaled_features)
        invalid = sorted(set(predictions) - set(RANK_ORDER))
        if invalid:
            raise ValueError(
                f"Logistic Regression predicted ranks outside the four customer ranks: {invalid}"
            )
        return predictions

    def predict_proba(self, X):
        self._check_is_fitted()
        features = _validate_features(X)
        self._check_columns(features)
        scaled_features = self.scaler_.transform(features)
        return self.estimator_.predict_proba(scaled_features)

    def _check_is_fitted(self):
        if not hasattr(self, "estimator_") or not hasattr(self, "scaler_"):
            raise ValueError("LogisticRegressionRankClassifier must be fitted before prediction.")

    def _check_columns(self, features: pd.DataFrame):
        if tuple(features.columns) != tuple(self.feature_names_in_):
            raise ValueError("Prediction feature columns must match the fitted feature columns and order.")


def _validate_features(X) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("X must be a non-empty DataFrame with the agreed historical features.")
    if tuple(X.columns) != tuple(FEATURE_COLUMNS):
        raise ValueError(f"X must contain exactly these ordered features: {list(FEATURE_COLUMNS)}")
    values = X.apply(pd.to_numeric, errors="coerce")
    array = values.to_numpy(dtype=float)
    if values.isna().any().any() or not np.isfinite(array).all():
        raise ValueError("Historical feature columns must contain finite numeric values.")
    return values


def _validate_labels(y, row_count: int) -> np.ndarray:
    labels = np.asarray(y, dtype=object)
    if labels.ndim != 1 or len(labels) != row_count:
        raise ValueError("y must be one-dimensional and match the number of feature rows.")
    if len(labels) == 0 or pd.isna(labels).any():
        raise ValueError("y must contain non-missing rank labels.")
    invalid = sorted(set(labels.tolist()) - set(RANK_ORDER))
    if invalid:
        raise ValueError(f"y contains labels outside the four customer ranks: {invalid}")
    return labels


def train_logistic_regression_rank_model(
    dataset: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    C: float = DEFAULT_C,
    max_iter: int = DEFAULT_MAX_ITER,
    solver: str = DEFAULT_SOLVER,
    class_weight: str | dict | None = DEFAULT_CLASS_WEIGHT,
):
    """Fit Logistic Regression on the customer-level training split and evaluate the fixed holdout."""
    if not isinstance(dataset, pd.DataFrame) or dataset.empty:
        raise ValueError("dataset must be a non-empty customer DataFrame.")
    required = {"CustomerID", "FutureSpend", "CustomerRank", "ReturnedNext90Days"}
    missing = sorted(required - set(dataset.columns))
    if missing:
        raise KeyError(f"Missing target or identifier columns: {', '.join(missing)}")
    if dataset["CustomerID"].isna().any() or dataset["CustomerID"].duplicated().any():
        raise ValueError("CustomerID must be present and unique before model training.")
    if dataset["FutureSpend"].isna().any():
        raise ValueError("FutureSpend must be present for train-only ranking thresholds.")
    missing_features = [column for column in FEATURE_COLUMNS if column not in dataset.columns]
    if missing_features:
        raise KeyError(f"Missing feature columns: {', '.join(missing_features)}")

    train, test, thresholds = split_customer_dataset(
        dataset,
        test_size=test_size,
        random_state=random_state,
    )
    if train.empty or test.empty:
        raise ValueError("Logistic Regression training and evaluation both require customer rows.")

    X_train = build_model_input(train)
    X_test = build_model_input(test)
    model = LogisticRegressionRankClassifier(
        C=C,
        max_iter=max_iter,
        solver=solver,
        class_weight=class_weight,
        random_state=random_state,
    )
    started = time.perf_counter()
    model.fit(X_train, train["CustomerRank"])
    training_time = time.perf_counter() - started

    evaluation_set_id = _evaluation_set_id(test["CustomerID"], thresholds)
    started = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_time = time.perf_counter() - started
    metrics = evaluate_classification(test["CustomerRank"], predictions)
    result_row = make_model_result(
        "Logistic Regression",
        "Classification",
        metrics,
        training_time=training_time,
        prediction_time=prediction_time,
        evaluation_set_id=evaluation_set_id,
    )
    test_predictions = pd.DataFrame(
        {
            "CustomerID": test["CustomerID"].to_numpy(),
            "CustomerRank_true": test["CustomerRank"].to_numpy(),
            "CustomerRank_predicted": predictions,
        }
    )

    train_ids = train["CustomerID"].tolist()
    test_ids = test["CustomerID"].tolist()
    if set(train_ids) & set(test_ids):
        raise RuntimeError("Customer ID leakage detected between train and test.")
    metadata = {
        "model": "Logistic Regression",
        "model_type": "Classification",
        "random_state": random_state,
        "test_size": test_size,
        "n_train_customers": len(train),
        "n_test_customers": len(test),
        "evaluation_set_id": evaluation_set_id,
        "feature_columns": list(FEATURE_COLUMNS),
        "rank_thresholds": thresholds.as_dict(),
        "model_parameters": {
            "C": C,
            "max_iter": max_iter,
            "solver": solver,
            "class_weight": class_weight,
            "random_state": random_state,
            "scaler": "StandardScaler",
        },
        "train_rank_distribution": _rank_distribution(train["CustomerRank"]),
        "test_rank_distribution": _rank_distribution(test["CustomerRank"]),
        "prediction_window_start": _attr_iso(dataset, "prediction_start"),
        "observation_end": _attr_iso(dataset, "observation_end"),
        "temporal_scope": "single cutoff; not a multi-period backtest",
    }
    return {
        "model": model,
        "metrics": metrics,
        "result_row": result_row,
        "predictions": test_predictions,
        "metadata": metadata,
        "train_customer_ids": train_ids,
        "test_customer_ids": test_ids,
        "thresholds": thresholds,
    }


def save_experiment(result: dict, output_dir: Path | str):
    """Write all Logistic Regression artifacts into a new directory only."""
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"Refusing to write into an existing run directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()

    joblib.dump(result["model"], destination / "model.joblib")
    write_model_results([result["result_row"]], destination / "ranking_metrics.csv")
    result["predictions"].to_csv(
        destination / "test_predictions.csv",
        index=False,
        encoding="utf-8",
        mode="x",
    )
    with (destination / "run_metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(result["metadata"], stream, ensure_ascii=False, indent=2)
    return destination


def run_training(
    transactions: pd.DataFrame,
    *,
    prediction_days: int = 90,
    test_size: float = 0.2,
    random_state: int = 42,
    C: float = DEFAULT_C,
    max_iter: int = DEFAULT_MAX_ITER,
    solver: str = DEFAULT_SOLVER,
    class_weight: str | dict | None = DEFAULT_CLASS_WEIGHT,
):
    """Build and evaluate a Logistic Regression run entirely in memory; intended for UI/tests/notebooks."""
    clean = clean_transactions(transactions)
    dataset = build_customer_dataset(
        clean,
        prediction_days=prediction_days,
        test_size=test_size,
        random_state=random_state,
    )
    result = train_logistic_regression_rank_model(
        dataset,
        test_size=test_size,
        random_state=random_state,
        C=C,
        max_iter=max_iter,
        solver=solver,
        class_weight=class_weight,
    )
    result["dataset"] = dataset
    return result


def _evaluation_set_id(customer_ids, thresholds=None):
    return _registered_evaluation_set_id(customer_ids, thresholds)


def _rank_distribution(values):
    counts = values.value_counts().reindex(RANK_ORDER, fill_value=0)
    total = int(counts.sum())
    return {
        rank: {
            "count": int(counts[rank]),
            "percent": float(counts[rank] / total * 100) if total else 0.0,
        }
        for rank in RANK_ORDER
    }


def _attr_iso(dataset, key):
    value = dataset.attrs.get(key)
    return value.isoformat() if hasattr(value, "isoformat") else value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and evaluate a Logistic Regression classifier for the four CustomerRank classes."
    )
    parser.add_argument("--output-dir", required=True, help="New run folder inside outputs/runs.")
    parser.add_argument("--data", default=None, help="Path to Online Retail.xlsx.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--C", type=float, default=DEFAULT_C)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--solver", choices=("lbfgs", "liblinear", "newton-cg", "sag", "saga"), default=DEFAULT_SOLVER)
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    if output_dir.exists():
        parser.error(f"output directory already exists; choose a new directory: {output_dir}")
    safe_root = (PROJECT_ROOT / "outputs" / "runs").resolve()
    try:
        output_dir.resolve().relative_to(safe_root)
    except ValueError:
        parser.error(f"output directory must be a new run folder inside {safe_root}")

    transactions = data_loader.load_data(args.data)
    class_weight = None if args.class_weight == "none" else args.class_weight
    result = run_training(
        transactions,
        test_size=args.test_size,
        random_state=args.random_state,
        C=args.C,
        max_iter=args.max_iter,
        solver=args.solver,
        class_weight=class_weight,
    )
    saved_to = save_experiment(result, output_dir)
    print(f"Completed Logistic Regression rank evaluation: {saved_to}")
    print(pd.DataFrame([result["result_row"]]).to_string(index=False))


if __name__ == "__main__":
    main()
