"""Synthetic-only tests for the SVC CustomerRank pipeline."""

import json

import pandas as pd
import pytest

from src.evaluate import COMMON_METRICS
from src.feature_engineering import FEATURE_COLUMNS, RANK_ORDER, split_customer_dataset
from src.models.train_svc import SVCRankClassifier, run_training, save_experiment
from src.predict import build_model_input
from src.train import _evaluation_set_id as kmeans_evaluation_set_id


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
    return run_training(synthetic_transactions(), random_state=42, C=1.0, kernel="rbf")


def test_svc_training_split_thresholds_and_evaluation_set(trained_result):
    dataset = trained_result["dataset"]
    train, test, thresholds = split_customer_dataset(dataset, test_size=0.2, random_state=42)

    assert not set(train["CustomerID"]) & set(test["CustomerID"])
    assert set(trained_result["train_customer_ids"]) == set(train["CustomerID"])
    assert set(trained_result["test_customer_ids"]) == set(test["CustomerID"])
    assert trained_result["thresholds"] == thresholds
    assert trained_result["metadata"]["rank_thresholds"] == thresholds.as_dict()
    assert trained_result["result_row"]["Evaluation_Set_ID"] == kmeans_evaluation_set_id(test["CustomerID"])


def test_svc_produces_common_metrics_and_valid_predictions(trained_result):
    row = trained_result["result_row"]
    assert row["Model"] == "SVC"
    assert row["ModelType"] == "Classification"
    assert row["Status"] == "completed"
    for metric in COMMON_METRICS:
        assert 0.0 <= row[metric] <= 1.0
    predictions = trained_result["predictions"]
    assert set(predictions["CustomerRank_predicted"]).issubset(set(RANK_ORDER))
    assert trained_result["metadata"]["model_parameters"]["C"] == 1.0
    assert trained_result["metadata"]["model_parameters"]["kernel"] == "rbf"


def test_svc_classifier_rejects_invalid_c_and_missing_fit():
    model = SVCRankClassifier(C=0.0)
    dataset = run_training(synthetic_transactions(), random_state=42)["dataset"]
    X = build_model_input(dataset)
    with pytest.raises(ValueError, match="positive"):
        model.fit(X, dataset["CustomerRank"])

    unfitted = SVCRankClassifier(C=1.0)
    with pytest.raises(ValueError, match="must be fitted"):
        unfitted.predict(X)


def test_save_experiment_writes_svc_artifacts(tmp_path, trained_result):
    run_dir = tmp_path / "svc-run"
    saved = save_experiment(trained_result, run_dir)

    assert saved == run_dir
    assert (run_dir / "model.joblib").is_file()
    assert (run_dir / "ranking_metrics.csv").is_file()
    assert (run_dir / "test_predictions.csv").is_file()
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["model"] == "SVC"
    assert metadata["model_type"] == "Classification"
    assert set(metadata["feature_columns"]) == set(FEATURE_COLUMNS)
