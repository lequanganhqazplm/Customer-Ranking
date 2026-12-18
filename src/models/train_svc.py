"""SVC (Support Vector Classifier) rank classifier and isolated training runner.

Example, using an output directory that does not already exist:
    python -m src.models.train_svc --output-dir outputs/runs/rank-svc-run-01
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import src.data_loader as data_loader
from src.evaluate import evaluate_classification, make_model_result, write_model_results
from src.feature_engineering import FEATURE_COLUMNS, RANK_ORDER, build_customer_dataset, split_customer_dataset
from src.predict import build_model_input
from src.preprocessing import clean_transactions


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_C = 1.0
DEFAULT_KERNEL = "rbf"
DEFAULT_GAMMA = "scale"


class SVCRankClassifier(ClassifierMixin, BaseEstimator):
    """Fit a scaled Support Vector Classifier on the agreed historical features."""

    def __init__(
        self,
        C: float = DEFAULT_C,
        kernel: str = DEFAULT_KERNEL,
        gamma: str | float = DEFAULT_GAMMA,
        random_state: int = 42,
        probability: bool = False,
    ):
        self.C = float(C)
        self.kernel = kernel
        self.gamma = gamma
        self.random_state = int(random_state)
        self.probability = bool(probability)

    def fit(self, X, y):
        if not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("C must be a finite positive number.")
        features = _validate_features(X)
        labels = _validate_labels(y, len(features))
        if len(np.unique(labels)) < 2:
            raise ValueError("SVC requires at least two distinct rank classes in y.")

        self.feature_names_in_ = np.asarray(FEATURE_COLUMNS, dtype=object)
        self.n_features_in_ = len(FEATURE_COLUMNS)
        self.scaler_ = StandardScaler()
        scaled_features = self.scaler_.fit_transform(features)
        svc_kwargs = {
            "C": self.C,
            "kernel": self.kernel,
            "gamma": self.gamma,
            "random_state": self.random_state,
        }
        if self.probability:
            svc_kwargs["probability"] = True
        self.estimator_ = SVC(**svc_kwargs)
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
            raise ValueError(f"SVC predicted ranks outside the four customer ranks: {invalid}")
        return predictions

    def predict_proba(self, X):
        self._check_is_fitted()
        if not self.probability:
            raise ValueError("predict_proba requires probability=True when initializing SVCRankClassifier.")
        features = _validate_features(X)
        self._check_columns(features)
        scaled_features = self.scaler_.transform(features)
        return self.estimator_.predict_proba(scaled_features)

    def _check_is_fitted(self):
        if not hasattr(self, "estimator_") or not hasattr(self, "scaler_"):
            raise ValueError("SVCRankClassifier must be fitted before prediction.")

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


def train_svc_rank_model(
    dataset: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    C: float = DEFAULT_C,
    kernel: str = DEFAULT_KERNEL,
    gamma: str | float = DEFAULT_GAMMA,
    probability: bool = False,
):
    """Fit SVC on the customer-level training split and evaluate the fixed holdout."""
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
        raise ValueError("SVC training and evaluation both require customer rows.")

    X_train = build_model_input(train)
    X_test = build_model_input(test)
    model = SVCRankClassifier(
        C=C,
        kernel=kernel,
        gamma=gamma,
        random_state=random_state,
        probability=probability,
    )
    started = time.perf_counter()
    model.fit(X_train, train["CustomerRank"])
    training_time = time.perf_counter() - started

    evaluation_set_id = _evaluation_set_id(test["CustomerID"])
    started = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_time = time.perf_counter() - started
    metrics = evaluate_classification(test["CustomerRank"], predictions)
    result_row = make_model_result(
        "SVC",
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
        "model": "SVC",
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
            "kernel": kernel,
            "gamma": gamma,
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
    """Write all SVC artifacts into a new directory only."""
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
    kernel: str = DEFAULT_KERNEL,
    gamma: str | float = DEFAULT_GAMMA,
    probability: bool = False,
):
    """Build and evaluate an SVC run entirely in memory; intended for UI/tests/notebooks."""
    clean = clean_transactions(transactions)
    dataset = build_customer_dataset(
        clean,
        prediction_days=prediction_days,
        test_size=test_size,
        random_state=random_state,
    )
    result = train_svc_rank_model(
        dataset,
        test_size=test_size,
        random_state=random_state,
        C=C,
        kernel=kernel,
        gamma=gamma,
        probability=probability,
    )
    result["dataset"] = dataset
    return result


def _evaluation_set_id(customer_ids):
    normalized = sorted(str(value) for value in customer_ids)
    digest = hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()
    return digest[:16]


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
        description="Train and evaluate an SVC classifier for the four CustomerRank classes."
    )
    parser.add_argument("--output-dir", required=True, help="New run folder inside outputs/runs.")
    parser.add_argument("--data", default=None, help="Path to Online Retail.xlsx.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--C", type=float, default=DEFAULT_C)
    parser.add_argument("--kernel", choices=("linear", "poly", "rbf", "sigmoid"), default=DEFAULT_KERNEL)
    parser.add_argument("--gamma", default=DEFAULT_GAMMA)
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
    result = run_training(
        transactions,
        test_size=args.test_size,
        random_state=args.random_state,
        C=args.C,
        kernel=args.kernel,
        gamma=args.gamma,
    )
    saved_to = save_experiment(result, output_dir)
    print(f"Completed SVC rank evaluation: {saved_to}")
    print(pd.DataFrame([result["result_row"]]).to_string(index=False))


if __name__ == "__main__":
    main()
