"""Agglomerative Clustering rank classifier and isolated training runner.

Example, using an output directory that does not already exist:
    python "src/models/train_Agglomerative _Clustering.py" --output-dir outputs/runs/rank-agglomerative-run-01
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
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances_argmin
from sklearn.preprocessing import StandardScaler

import src.data_loader as data_loader
from src.evaluate import evaluate_classification, evaluate_clustering, make_model_result, write_model_results
from src.feature_engineering import FEATURE_COLUMNS, RANK_ORDER, build_customer_dataset, split_customer_dataset
from src.models.kmeans_model import ClusterRankMapper
from src.preprocessing import clean_transactions


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_N_CLUSTERS = 4
DEFAULT_LINKAGE = "ward"
DEFAULT_METRIC = "euclidean"


class AgglomerativeRankClassifier(ClassifierMixin, BaseEstimator):
    """Scale and cluster train features with Agglomerative Clustering, then order clusters by train RFM."""

    def __init__(
        self,
        n_clusters: int = DEFAULT_N_CLUSTERS,
        linkage: str = DEFAULT_LINKAGE,
        metric: str = DEFAULT_METRIC,
    ):
        self.n_clusters = int(n_clusters)
        self.linkage = linkage
        self.metric = metric

    def fit(self, X):
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("AgglomerativeRankClassifier.fit requires a non-empty DataFrame with RFM columns.")
        if tuple(X.columns) != tuple(FEATURE_COLUMNS):
            raise ValueError(f"X must contain exactly these ordered features: {list(FEATURE_COLUMNS)}")
        values = X.apply(pd.to_numeric, errors="coerce")
        array = values.to_numpy(dtype=float)
        if values.isna().any().any() or not np.isfinite(array).all():
            raise ValueError("Historical feature columns must contain finite numeric values.")
        if self.n_clusters < 4:
            raise ValueError("At least four clusters are required to map to all four customer ranks.")
        if len(array) < self.n_clusters:
            raise ValueError(f"Need at least {self.n_clusters} training customers for Agglomerative Clustering.")
        if self.linkage == "ward" and self.metric != "euclidean":
            raise ValueError("Ward linkage only supports euclidean metric.")

        self.feature_names_in_ = tuple(FEATURE_COLUMNS)
        self.n_features_in_ = len(FEATURE_COLUMNS)
        self.scaler_ = StandardScaler().fit(array)
        scaled = self.scaler_.transform(array)

        self.model_ = AgglomerativeClustering(
            n_clusters=self.n_clusters,
            linkage=self.linkage,
            metric=self.metric,
        )
        cluster_ids = self.model_.fit_predict(scaled)
        unique_clusters = np.sort(np.unique(cluster_ids))
        if len(unique_clusters) < 4:
            raise ValueError("Agglomerative Clustering produced fewer than four non-empty training clusters.")

        self.cluster_ids_ = unique_clusters
        self.cluster_centers_ = np.vstack(
            [scaled[cluster_ids == cluster_id].mean(axis=0) for cluster_id in unique_clusters]
        )
        self.rank_mapper_ = ClusterRankMapper().fit(cluster_ids, values)
        self.training_cluster_ids_ = cluster_ids.copy()
        self.training_scaled_ = scaled.copy()
        self.classes_ = np.asarray(RANK_ORDER, dtype=object)
        return self

    def predict_clusters(self, X):
        self._check_is_fitted()
        values = _validate_features(X, self.feature_names_in_)
        scaled = self.scaler_.transform(values.to_numpy(dtype=float))
        nearest_indices = pairwise_distances_argmin(scaled, self.cluster_centers_, metric="euclidean")
        return self.cluster_ids_[nearest_indices]

    def predict_with_status(self, X):
        clusters = self.predict_clusters(X)
        ranks, unmapped = self.rank_mapper_.map_with_status(clusters)
        return {
            "clusters": clusters,
            "ranks": ranks,
            "unmapped_clusters": unmapped,
        }

    def predict(self, X):
        output = self.predict_with_status(X)
        if output["unmapped_clusters"]:
            raise ValueError(
                f"No train-derived business mapping for cluster IDs: {output['unmapped_clusters']}"
            )
        return output["ranks"]

    def cluster_diagnostics(self) -> dict:
        self._check_is_fitted()
        return evaluate_clustering(self.training_scaled_, self.training_cluster_ids_)

    def _check_is_fitted(self):
        if not hasattr(self, "cluster_centers_") or not hasattr(self, "rank_mapper_"):
            raise ValueError("AgglomerativeRankClassifier must be fitted before prediction.")


def _validate_features(X, expected_columns) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("X must be a non-empty DataFrame with the agreed historical features.")
    if tuple(X.columns) != tuple(expected_columns):
        raise ValueError(f"Prediction feature columns must match the fitted feature columns: {list(expected_columns)}")
    values = X.apply(pd.to_numeric, errors="coerce")
    array = values.to_numpy(dtype=float)
    if values.isna().any().any() or not np.isfinite(array).all():
        raise ValueError("Historical feature columns must contain finite numeric values.")
    return values


def train_agglomerative_rank_model(
    dataset: pd.DataFrame,
    *,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    linkage: str = DEFAULT_LINKAGE,
    metric: str = DEFAULT_METRIC,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Fit Agglomerative Clustering on train rows and evaluate the mapped four ranks on test."""
    if not isinstance(dataset, pd.DataFrame) or dataset.empty:
        raise ValueError("dataset must be a non-empty customer DataFrame.")
    required_targets = {"CustomerID", "FutureSpend", "CustomerRank", "ReturnedNext90Days"}
    missing_targets = sorted(required_targets - set(dataset.columns))
    if missing_targets:
        raise KeyError(f"Missing target columns: {', '.join(missing_targets)}")
    missing_features = [column for column in FEATURE_COLUMNS if column not in dataset.columns]
    if missing_features:
        raise KeyError(f"Missing feature columns: {', '.join(missing_features)}")
    if dataset["CustomerID"].isna().any() or dataset["CustomerID"].duplicated().any():
        raise ValueError("CustomerID must be present and unique before model training.")

    train, test, thresholds = split_customer_dataset(dataset, test_size=test_size, random_state=random_state)
    if len(train) < n_clusters:
        raise ValueError(f"Training split has {len(train)} customers, fewer than {n_clusters} clusters.")
    if test.empty:
        raise ValueError("Agglomerative Clustering evaluation requires test customer rows.")

    model = AgglomerativeRankClassifier(n_clusters=n_clusters, linkage=linkage, metric=metric)
    started = time.perf_counter()
    model.fit(train[list(FEATURE_COLUMNS)])
    training_time = time.perf_counter() - started

    evaluation_set_id = _evaluation_set_id(test["CustomerID"])
    started = time.perf_counter()
    output = model.predict_with_status(test[list(FEATURE_COLUMNS)])
    prediction_time = time.perf_counter() - started
    if output["unmapped_clusters"]:
        raise ValueError(
            "Agglomerative Clustering predicted cluster IDs without a train-derived rank mapping: "
            f"{output['unmapped_clusters']}"
        )

    metrics = evaluate_classification(test["CustomerRank"], output["ranks"])
    result_row = make_model_result(
        "Agglomerative Clustering",
        "Clustering",
        metrics,
        training_time=training_time,
        prediction_time=prediction_time,
        evaluation_set_id=evaluation_set_id,
    )
    predictions = pd.DataFrame(
        {
            "CustomerID": test["CustomerID"].to_numpy(),
            "CustomerRank_true": test["CustomerRank"].to_numpy(),
            "CustomerRank_predicted": output["ranks"],
            "Cluster": output["clusters"],
        }
    )
    diagnostics = model.cluster_diagnostics()

    train_ids = train["CustomerID"].tolist()
    test_ids = test["CustomerID"].tolist()
    if set(train_ids) & set(test_ids):
        raise RuntimeError("Customer ID leakage detected between train and test.")

    metadata = {
        "model": "Agglomerative Clustering",
        "model_type": "Clustering",
        "random_state": random_state,
        "test_size": test_size,
        "n_clusters": n_clusters,
        "n_train_customers": len(train),
        "n_test_customers": len(test),
        "evaluation_set_id": evaluation_set_id,
        "feature_columns": list(FEATURE_COLUMNS),
        "rank_thresholds": thresholds.as_dict(),
        "model_parameters": {
            "n_clusters": n_clusters,
            "linkage": linkage,
            "metric": metric,
            "scaler": "StandardScaler",
        },
        "cluster_to_rank": dict(model.rank_mapper_.cluster_to_rank_),
        "cluster_mapping_strategy": model.rank_mapper_.mapping_strategy_,
        "cluster_mapping_formula": model.rank_mapper_.mapping_formula_,
        "cluster_profiles_train": model.rank_mapper_.cluster_profiles_.to_dict(orient="records"),
        "train_only_clustering_diagnostics": diagnostics,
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
        "predictions": predictions,
        "metadata": metadata,
        "train_customer_ids": train_ids,
        "test_customer_ids": test_ids,
        "thresholds": thresholds,
        "cluster_diagnostics": diagnostics,
    }


def save_experiment(result: dict, output_dir: Path | str):
    """Write all Agglomerative Clustering artifacts into a new directory only."""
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
    n_clusters: int = DEFAULT_N_CLUSTERS,
    linkage: str = DEFAULT_LINKAGE,
    metric: str = DEFAULT_METRIC,
):
    """Build and evaluate an Agglomerative Clustering run entirely in memory; intended for UI/tests/notebooks."""
    clean = clean_transactions(transactions)
    dataset = build_customer_dataset(
        clean,
        prediction_days=prediction_days,
        test_size=test_size,
        random_state=random_state,
    )
    result = train_agglomerative_rank_model(
        dataset,
        n_clusters=n_clusters,
        linkage=linkage,
        metric=metric,
        test_size=test_size,
        random_state=random_state,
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
        description="Train and evaluate Agglomerative Clustering for the four CustomerRank classes."
    )
    parser.add_argument("--output-dir", required=True, help="New run folder inside outputs/runs.")
    parser.add_argument("--data", default=None, help="Path to Online Retail.xlsx.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-clusters", type=int, default=DEFAULT_N_CLUSTERS)
    parser.add_argument("--linkage", choices=("ward", "complete", "average", "single"), default=DEFAULT_LINKAGE)
    parser.add_argument("--metric", default=DEFAULT_METRIC)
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
        n_clusters=args.n_clusters,
        linkage=args.linkage,
        metric=args.metric,
    )
    saved_to = save_experiment(result, output_dir)
    print(f"Completed Agglomerative Clustering rank evaluation: {saved_to}")
    print(pd.DataFrame([result["result_row"]]).to_string(index=False))


if __name__ == "__main__":
    main()
