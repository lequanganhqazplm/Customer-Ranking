"""Synthetic-only tests for the Agglomerative Clustering CustomerRank pipeline."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.evaluate import COMMON_METRICS
from src.feature_engineering import FEATURE_COLUMNS, RANK_ORDER, split_customer_dataset
from src.train import _evaluation_set_id as kmeans_evaluation_set_id


def _load_agg_module():
    path = Path(__file__).resolve().parents[1] / "src" / "models" / "train_Agglomerative _Clustering.py"
    spec = importlib.util.spec_from_file_location("train_agglomerative_clustering", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


agg_module = _load_agg_module()


def synthetic_transactions(customer_count=64):
    rows = []
    base_date = pd.Timestamp("2020-01-01")
    group_spends = (20.0, 100.0, 600.0, 3000.0)
    for customer_number in range(customer_count):
        customer_id = 20000 + customer_number
        group = customer_number % 4
        history_day = 10 + group * 15
        for purchase in range(1 + group):
            rows.append(
                {
                    "InvoiceNo": f"H-{customer_id}-{purchase}",
                    "StockCode": f"SKU-{group}-{purchase}",
                    "InvoiceDate": base_date + pd.Timedelta(days=history_day + purchase),
                    "Quantity": 1 + purchase,
                    "UnitPrice": 5.0 + group * 8 + customer_number % 7,
                    "CustomerID": customer_id,
                }
            )
        if customer_number % 6 != 0:
            amount = group_spends[group] + (customer_number % 8) * (2 + group * 3)
            rows.append(
                {
                    "InvoiceNo": f"F-{customer_id}",
                    "StockCode": f"FUTURE-{group}",
                    "InvoiceDate": base_date + pd.Timedelta(days=150),
                    "Quantity": 1,
                    "UnitPrice": amount,
                    "CustomerID": customer_id,
                }
            )

    rows.append(
        {
            "InvoiceNo": "OBSERVATION-END",
            "StockCode": "END",
            "InvoiceDate": base_date + pd.Timedelta(days=180),
            "Quantity": 1,
            "UnitPrice": 1.0,
            "CustomerID": 99999,
        }
    )
    return pd.DataFrame(rows)


@pytest.fixture
def trained_result():
    return agg_module.run_training(synthetic_transactions(), random_state=42, n_clusters=4, linkage="ward")


def test_agg_training_split_thresholds_and_evaluation_set(trained_result):
    dataset = trained_result["dataset"]
    train, test, thresholds = split_customer_dataset(dataset, test_size=0.2, random_state=42)

    assert not set(train["CustomerID"]) & set(test["CustomerID"])
    assert set(trained_result["train_customer_ids"]) == set(train["CustomerID"])
    assert set(trained_result["test_customer_ids"]) == set(test["CustomerID"])
    assert trained_result["thresholds"] == thresholds
    assert trained_result["metadata"]["rank_thresholds"] == thresholds.as_dict()
    assert trained_result["result_row"]["Evaluation_Set_ID"] == kmeans_evaluation_set_id(test["CustomerID"])


def test_agg_produces_common_metrics_and_clustering_diagnostics(trained_result):
    row = trained_result["result_row"]
    assert row["Model"] == "Agglomerative Clustering"
    assert row["ModelType"] == "Clustering"
    assert row["Status"] == "completed"
    for metric in COMMON_METRICS:
        assert 0.0 <= row[metric] <= 1.0
    predictions = trained_result["predictions"]
    assert set(predictions["CustomerRank_predicted"]).issubset(set(RANK_ORDER))
    assert trained_result["cluster_diagnostics"]["n_clusters"] == 4
    assert trained_result["cluster_diagnostics"]["Silhouette_Score"] is not None


def test_save_experiment_writes_agg_artifacts(tmp_path, trained_result):
    run_dir = tmp_path / "agg-run"
    saved = agg_module.save_experiment(trained_result, run_dir)

    assert saved == run_dir
    assert (run_dir / "model.joblib").is_file()
    assert (run_dir / "ranking_metrics.csv").is_file()
    assert (run_dir / "test_predictions.csv").is_file()
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["model"] == "Agglomerative Clustering"
    assert metadata["model_type"] == "Clustering"
    assert set(metadata["feature_columns"]) == set(FEATURE_COLUMNS)
