"""Synthetic-only integration tests for Gradient Boosting training and artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.dashboard_helpers import (
    MODEL_CATALOG,
    comparable_model_results, comparable_run_results, load_gb_run,
    validate_gb_predictions, validated_feature_importances,
)
from src.evaluate import COMMON_METRICS
from src.feature_engineering import FEATURE_COLUMNS, split_customer_dataset
from src.train_gradient_boosting import run_training, save_experiment, train_gradient_boosting_rank_model


def synthetic_transactions(customer_count=80):
    rows = []
    base_date = pd.Timestamp("2020-01-01")
    group_spends = (20.0, 100.0, 600.0, 3000.0)
    for number in range(customer_count):
        customer_id = 30000 + number
        group = number % 4
        for purchase in range(1 + group):
            rows.append({
                "InvoiceNo": f"H-{customer_id}-{purchase}",
                "StockCode": f"SKU-{group}-{purchase}",
                "InvoiceDate": base_date + pd.Timedelta(days=10 + group * 15 + purchase),
                "Quantity": 1 + purchase,
                "UnitPrice": 5.0 + group * 8 + number % 7,
                "CustomerID": customer_id,
            })
        if number % 6 != 0:
            spend = group_spends[group] + (number % 8) * (2 + group * 3)
            rows.append({
                "InvoiceNo": f"F-{customer_id}", "StockCode": f"FUTURE-{group}",
                "InvoiceDate": base_date + pd.Timedelta(days=150), "Quantity": 1,
                "UnitPrice": spend, "CustomerID": customer_id,
            })
    rows.append({
        "InvoiceNo": "OBSERVATION-END", "StockCode": "END",
        "InvoiceDate": base_date + pd.Timedelta(days=180), "Quantity": 1,
        "UnitPrice": 1.0, "CustomerID": 99999,
    })
    return pd.DataFrame(rows)


@pytest.fixture
def trained_result():
    return run_training(
        synthetic_transactions(), random_state=42,
        n_estimators=10, min_samples_split=8, min_samples_leaf=2,
    )


def test_pipeline_uses_customer_split_and_complete_classification_metrics(trained_result):
    train, test, thresholds = split_customer_dataset(trained_result["dataset"], random_state=42)
    assert not set(train.CustomerID) & set(test.CustomerID)
    assert set(trained_result["train_customer_ids"]) == set(train.CustomerID)
    assert set(trained_result["test_customer_ids"]) == set(test.CustomerID)
    assert trained_result["thresholds"] == thresholds
    assert set(COMMON_METRICS).issubset(trained_result["metrics"])
    assert all(np.isfinite(trained_result["metrics"][metric]) for metric in COMMON_METRICS)
    assert trained_result["metadata"]["evaluation_set_id"] == trained_result["result_row"]["Evaluation_Set_ID"]


def test_pipeline_records_model_metadata_predictions_and_feature_importance(trained_result):
    metadata = trained_result["metadata"]
    assert metadata["model"] == "Gradient Boosting"
    assert metadata["feature_columns"] == list(FEATURE_COLUMNS)
    assert metadata["n_train_customers"] + metadata["n_test_customers"] == len(trained_result["dataset"])
    assert metadata["model_parameters"] == {
        "n_estimators": 10, "learning_rate": 0.1, "max_depth": 3,
        "min_samples_split": 8, "min_samples_leaf": 2, "random_state": 42,
    }
    assert len(metadata["feature_importances"]) == len(FEATURE_COLUMNS)
    assert metadata["training_time_seconds"] >= 0
    assert metadata["prediction_time_seconds"] >= 0
    assert set(trained_result["predictions"]["CustomerRank_predicted"]).issubset(
        {"Diamond", "Gold", "Silver", "Bronze"}
    )


def test_save_refuses_existing_run_and_dashboard_loads_saved_artifacts(trained_result, tmp_path):
    destination = tmp_path / "rank-gradient-boosting-run-01"
    save_experiment(trained_result, destination)
    assert {item.name for item in destination.iterdir()} == {
        "model.joblib", "ranking_metrics.csv", "test_predictions.csv", "run_metadata.json",
    }
    metadata, predictions, loaded_path, error = load_gb_run(tmp_path)
    assert error is None
    assert loaded_path == destination
    assert metadata["model"] == "Gradient Boosting"
    assert len(predictions) == metadata["n_test_customers"]
    validated, error = validate_gb_predictions(trained_result["predictions"])
    assert error is None
    assert len(validated) == len(trained_result["predictions"])

    sentinel = destination / "run_metadata.json"
    before = sentinel.read_bytes()
    with pytest.raises(FileExistsError):
        save_experiment(trained_result, destination)
    assert sentinel.read_bytes() == before


def test_dashboard_loader_reports_invalid_or_incomplete_run(tmp_path):
    run_path = tmp_path / "incomplete"
    run_path.mkdir()
    (run_path / "ranking_metrics.csv").write_text("Model\nGradient Boosting\n", encoding="utf-8")
    (run_path / "run_metadata.json").write_text(
        json.dumps({"model": "Gradient Boosting", "n_test_customers": 1, "evaluation_set_id": "abc", "feature_columns": list(FEATURE_COLUMNS)}),
        encoding="utf-8",
    )
    metadata, predictions, loaded_path, error = load_gb_run(tmp_path)
    assert metadata["model"] == "Gradient Boosting"
    assert predictions is None and loaded_path == run_path
    assert "dự đoán" in error


def test_shared_training_dispatch_accepts_gradient_boosting_alias(monkeypatch):
    import src.train as shared_train
    import src.train_gradient_boosting as gradient_boosting

    observed = {}

    def fake_train(dataset, *, test_size, random_state):
        observed["dataset_size"] = len(dataset)
        return {"metadata": {"model": "Gradient Boosting"}}

    monkeypatch.setattr(gradient_boosting, "train_gradient_boosting_rank_model", fake_train)
    result = shared_train.run_training(
        synthetic_transactions(), model_name="gb", test_size=0.25, random_state=7,
    )

    assert observed["dataset_size"] == len(result["dataset"])
    assert result["metadata"]["model"] == "Gradient Boosting"


def test_test_targets_cannot_change_thresholds_fitted_model_or_predictions(trained_result):
    original = trained_result
    changed = original["dataset"].copy()
    mask = changed.CustomerID.isin(original["test_customer_ids"])
    changed.loc[mask, "FutureSpend"] = changed.loc[mask, "FutureSpend"] * 100000 + 1e6
    changed["CustomerRank"] = "Diamond"  # Pipeline must regenerate labels from train thresholds.
    result = train_gradient_boosting_rank_model(
        changed, n_estimators=10, min_samples_split=8, min_samples_leaf=2,
    )
    assert result["thresholds"] == original["thresholds"]
    assert result["metadata"]["train_rank_distribution"] == original["metadata"]["train_rank_distribution"]
    assert result["predictions"].CustomerRank_predicted.tolist() == original["predictions"].CustomerRank_predicted.tolist()
    np.testing.assert_array_equal(result["model"].feature_importances_, original["model"].feature_importances_)
    X = changed[list(FEATURE_COLUMNS)]
    np.testing.assert_array_equal(result["model"].predict_proba(X), original["model"].predict_proba(X))


def test_fit_receives_only_training_rows_and_history(monkeypatch):
    from src.models.gradient_boosting_model import GradientBoostingRankClassifier

    observed = {}
    fit = GradientBoostingRankClassifier.fit

    def spy(self, X, y):
        observed["X"], observed["y"] = X.copy(), y.copy()
        return fit(self, X, y)

    monkeypatch.setattr(GradientBoostingRankClassifier, "fit", spy)
    result = run_training(synthetic_transactions(), n_estimators=5)
    train, test, _ = split_customer_dataset(result["dataset"])
    pd.testing.assert_frame_equal(observed["X"], train[list(FEATURE_COLUMNS)])
    pd.testing.assert_series_equal(observed["y"], train.CustomerRank)
    assert not set(observed["X"].index) & set(test.index)
    assert not hasattr(result["model"], "scaler_")


@pytest.mark.parametrize("damage", [
    "metric", "customer_id", "rank", "test_count", "feature_order", "model_name",
    "metric_model", "evaluation_id", "thresholds", "distribution", "missing_model", "empty_predictions",
])
def test_inconsistent_gradient_boosting_artifacts_are_rejected(trained_result, tmp_path, damage):
    folder = save_experiment(trained_result, tmp_path / "run")
    metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(folder / "ranking_metrics.csv")
    predictions = pd.read_csv(folder / "test_predictions.csv")
    if damage == "metric":
        metrics.loc[0, "Accuracy"] = 1 - metrics.loc[0, "Accuracy"]
        if metrics.loc[0, "Accuracy"] == trained_result["result_row"]["Accuracy"]:
            metrics.loc[0, "Accuracy"] = 0.123
    elif damage == "customer_id":
        predictions.loc[0, "CustomerID"] = 999123
    elif damage == "rank":
        predictions.loc[0, "CustomerRank_predicted"] = "VIP"
    elif damage == "test_count":
        metadata["n_test_customers"] += 1
    elif damage == "feature_order":
        metadata["feature_columns"].reverse()
    elif damage == "model_name":
        metadata["model"] = "Random Forest"
    elif damage == "metric_model":
        metrics.loc[0, "Model"] = "KNN"
    elif damage == "evaluation_id":
        metrics.loc[0, "Evaluation_Set_ID"] = "wrong"
    elif damage == "thresholds":
        metadata["rank_thresholds"]["q85"] = -1
    elif damage == "distribution":
        metadata["test_rank_distribution"]["Gold"]["count"] += 1
    elif damage == "missing_model":
        # Only a newly generated file inside this test's temporary run.
        (folder / "model.joblib").rename(folder / "unavailable.joblib")
    elif damage == "empty_predictions":
        predictions = predictions.iloc[:0]
    metrics.to_csv(folder / "ranking_metrics.csv", index=False)
    predictions.to_csv(folder / "test_predictions.csv", index=False)
    (folder / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    _, loaded, path, error = load_gb_run(tmp_path)
    assert loaded is None and path == folder and error


def test_unrelated_broken_run_cannot_hide_gradient_boosting(trained_result, tmp_path):
    folder = save_experiment(trained_result, tmp_path / "gb")
    unrelated = tmp_path / "other-model"
    unrelated.mkdir()
    (unrelated / "ranking_metrics.csv").write_text("Model\nSVC\n", encoding="utf-8")
    (unrelated / "run_metadata.json").write_text("{broken", encoding="utf-8")
    metadata, predictions, path, error = load_gb_run(tmp_path)
    assert error is None and path == folder
    assert metadata["model"] == "Gradient Boosting" and len(predictions) > 0


@pytest.mark.parametrize("damage", ["nan", "negative", "unknown_feature", "duplicate", "unsupported"])
def test_feature_importances_are_only_displayed_when_supported_and_valid(trained_result, damage):
    metadata = json.loads(json.dumps(trained_result["metadata"]))
    assert validated_feature_importances(metadata, "Gradient Boosting") is not None
    name = "Gradient Boosting"
    if damage == "nan":
        metadata["feature_importances"][0]["Importance"] = float("nan")
    elif damage == "negative":
        metadata["feature_importances"][0]["Importance"] = -0.1
    elif damage == "unknown_feature":
        metadata["feature_importances"][0]["Feature"] = "FutureSpend"
    elif damage == "duplicate":
        metadata["feature_importances"].append(metadata["feature_importances"][0])
    else:
        name = metadata["model"] = "KNN"
    assert validated_feature_importances(metadata, name) is None


@pytest.mark.parametrize("mismatch", [None, "threshold", "window", "true_labels", "customer"])
def test_comparison_requires_same_actual_holdout_and_label_definition(trained_result, mismatch):
    from src.train_decision_tree import run_training as train_dt

    other = train_dt(synthetic_transactions())
    if mismatch == "threshold":
        other["metadata"]["rank_thresholds"]["q50"] += 1
    elif mismatch == "window":
        other["metadata"]["prediction_window_start"] = "2019-12-01"
    elif mismatch == "true_labels":
        old = other["predictions"].loc[0, "CustomerRank_true"]
        other["predictions"].loc[0, "CustomerRank_true"] = "Bronze" if old != "Bronze" else "Diamond"
    elif mismatch == "customer":
        other["predictions"].loc[0, "CustomerID"] = 9999
    rows, _, _ = comparable_model_results(pd.DataFrame([trained_result["result_row"], other["result_row"]]))
    valid, excluded = comparable_run_results(rows, {
        "Gradient Boosting": (trained_result["metadata"], trained_result["predictions"]),
        "Decision Tree": (other["metadata"], other["predictions"]),
    })
    assert len(valid) == (2 if mismatch is None else 1)
    assert excluded == ([] if mismatch is None else ["Decision Tree"])


@pytest.mark.parametrize("shared", [False, True])
def test_gradient_boosting_cli_runs_in_isolated_root_and_protects_existing_run(tmp_path, monkeypatch, shared):
    import src.train as common
    import src.train_gradient_boosting as gradient_boosting

    module = common if shared else gradient_boosting
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("src.data_loader.load_data", lambda path=None: synthetic_transactions())
    monkeypatch.setattr(common, "load_data", lambda path=None: synthetic_transactions())
    args = ["--output-dir", "outputs/runs/gb-cli"]
    args += ["--model", "gb"] if shared else ["--n-estimators", "10"]
    module.main(args)
    destination = tmp_path / "outputs" / "runs" / "gb-cli"
    metadata = json.loads((destination / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["model"] == "Gradient Boosting"
    before = {path.name: path.read_bytes() for path in destination.iterdir()}
    with pytest.raises(SystemExit):
        module.main(args)
    assert before == {path.name: path.read_bytes() for path in destination.iterdir()}
    with pytest.raises(SystemExit):
        module.main(["--output-dir", str(tmp_path / "outside-runs")])
    assert not (tmp_path / "outside-runs").exists()


def test_dashboard_binds_metrics_to_gradient_boosting_run_not_standalone_csv(trained_result, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    save_experiment(trained_result, tmp_path / "runs" / "gb")
    (tmp_path / "metrics").mkdir()
    unrelated = dict(trained_result["result_row"])
    unrelated["Accuracy"] = 0.123456  # Deliberately inconsistent test fixture, never a product result.
    pd.DataFrame([unrelated]).to_csv(tmp_path / "metrics" / "ranking_metrics.csv", index=False)
    monkeypatch.setenv("CUSTOMER_RANKING_OUTPUTS_ROOT", str(tmp_path))
    monkeypatch.setenv("CUSTOMER_RANKING_DATA_ROOT", str(tmp_path / "empty-data"))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=30).run()
    next(widget for widget in app.button if widget.label == "Phân hạng khách hàng").click().run()
    model_index = next(index for index, item in enumerate(MODEL_CATALOG) if item["name"] == "Gradient Boosting")
    app.button(key=f"ui_page_model_model_option_{model_index}").click().run()
    assert not app.exception
    accuracy = next(metric for metric in app.metric if metric.label == "Độ chính xác (Accuracy)")
    assert accuracy.value == f"{trained_result['result_row']['Accuracy']:.3f}"
    distribution = next(table.value for table in app.dataframe if "Thực tế" in table.value and "Dự đoán" in table.value)
    assert len(distribution) == 4
    assert distribution["Thực tế"].sum() == len(trained_result["predictions"])


def test_dashboard_distinguishes_invalid_gradient_boosting_run_from_untrained_model(trained_result, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    folder = save_experiment(trained_result, tmp_path / "runs" / "gb")
    (folder / "test_predictions.csv").write_text("invalid,csv\n", encoding="utf-8")
    monkeypatch.setenv("CUSTOMER_RANKING_OUTPUTS_ROOT", str(tmp_path))
    monkeypatch.setenv("CUSTOMER_RANKING_DATA_ROOT", str(tmp_path / "empty-data"))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=30).run()
    next(widget for widget in app.button if widget.label == "Phân hạng khách hàng").click().run()
    model_index = next(index for index, item in enumerate(MODEL_CATALOG) if item["name"] == "Gradient Boosting")
    app.button(key=f"ui_page_model_model_option_{model_index}").click().run()
    assert not app.exception
    assert len(app.metric) == 8
    assert [metric.value for metric in app.metric[:5]] == ["N/A"] * 5
    assert any("không đầy đủ hoặc không hợp lệ" in item.value for item in app.warning)
    next(widget for widget in app.button if widget.label == "Bảng so sánh mô hình").click().run()
    status = next(table.value for table in app.dataframe if "Trạng thái" in table.value)
    row = status.loc[status["Mô hình"].eq("Tăng cường gradient (Gradient Boosting)")].iloc[0]
    assert row["Trạng thái"] == "Đã chạy nhưng chưa có kết quả hợp lệ"
    assert any("Chưa có kết quả đánh giá hợp lệ để so sánh" in item.value for item in app.info)
