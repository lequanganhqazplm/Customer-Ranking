"""Input validation and read-only inference for all ten trained model types."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.evaluate import evaluate_classification
from src.feature_engineering import FEATURE_COLUMNS, RANK_ORDER
from src.inference import ACTUAL_RANK_COLUMN, MODEL_SPECS, load_trained_artifact, predict_customers, validate_customer_input
from src.prediction_dashboard import read_customer_csv
from src.train import run_training, save_experiment
from test_gradient_boosting_pipeline import synthetic_transactions


KEYS = ["kmeans", "logreg", "dt", "rf", "gb", "knn", "svc", "lr", "ridge", "rfr"]


@pytest.fixture(scope="module", params=list(zip(MODEL_SPECS, KEYS)), ids=list(MODEL_SPECS))
def trained(request):
    name, key = request.param
    return name, run_training(synthetic_transactions(), model_name=key)


def input_rows(count=2):
    return pd.DataFrame({
        "CustomerID": [f"user-{index}" for index in range(count)],
        "Recency": [2] * count, "Frequency": [2] * count, "Monetary": [100.0] * count,
        "TotalQuantity": [20] * count, "UniqueProducts": [5] * count, "AvgOrderValue": [50.0] * count,
    })


@pytest.mark.parametrize("count", [1, 3])
def test_one_and_many_rows_use_exact_feature_schema(count):
    data = input_rows(count)
    X, ids, actual = validate_customer_input(data[list(reversed(data.columns))])
    assert tuple(X.columns) == FEATURE_COLUMNS and len(X) == count
    assert ids.tolist() == data.CustomerID.tolist()
    assert actual.isna().all()
    _, ids, _ = validate_customer_input(data.drop(columns="CustomerID"))
    assert ids.isna().all()


@pytest.mark.parametrize("column,value", [
    ("Recency", -1), ("Recency", 1.5), ("Frequency", 0), ("Frequency", 2.5),
    ("Monetary", -1), ("Monetary", np.inf), ("Monetary", "oops"),
    ("TotalQuantity", np.nan), ("UniqueProducts", 0), ("AvgOrderValue", 55), ("Frequency", True),
])
def test_invalid_feature_values_are_rejected(column, value):
    data = input_rows().astype(object)
    data.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_customer_input(data)


@pytest.mark.parametrize("column", ["FutureSpend", "FutureFrequency", "CustomerRank", "ClusterID"])
def test_targets_and_clusters_cannot_enter_features(column):
    data = input_rows()
    data[column] = 100
    with pytest.raises(ValueError, match="Schema"):
        validate_customer_input(data)


def test_missing_columns_duplicate_ids_and_invalid_actual_labels():
    with pytest.raises(ValueError):
        validate_customer_input(pd.DataFrame())
    with pytest.raises(ValueError, match="Schema"):
        validate_customer_input(input_rows().drop(columns="Frequency"))
    data = input_rows()
    data.CustomerID = "same"
    with pytest.raises(ValueError, match="CustomerID"):
        validate_customer_input(data)
    data = input_rows()
    data[ACTUAL_RANK_COLUMN] = ["VIP", None]
    with pytest.raises(ValueError, match="Hạng thực tế"):
        validate_customer_input(data)


def test_csv_is_in_memory_and_preserves_optional_identifier():
    data = input_rows(1)
    data.CustomerID = "0007"
    loaded = read_customer_csv(data.to_csv(index=False).encode("utf-8-sig"))
    assert loaded.CustomerID.iloc[0] == "0007"
    validate_customer_input(loaded)


def test_each_model_loads_correct_artifact_predicts_without_fit_or_writes(trained, tmp_path, monkeypatch):
    name, result = trained
    destination = save_experiment(result, tmp_path / "run")
    before = {path.name: path.read_bytes() for path in destination.iterdir()}
    artifact = load_trained_artifact(tmp_path, name)
    assert artifact.name == name
    assert type(artifact.model) is type(result["model"])

    def forbidden(*args, **kwargs):
        raise AssertionError("Inference must not fit a model or preprocessing")

    monkeypatch.setattr(artifact.model, "fit", forbidden)
    for component_name in ("scaler_", "estimator_", "model_", "pipeline_"):
        component = getattr(artifact.model, component_name, None)
        if component is not None:
            monkeypatch.setattr(component, "fit", forbidden)
            if hasattr(component, "fit_transform"):
                monkeypatch.setattr(component, "fit_transform", forbidden)
    data = input_rows(3)
    output = predict_customers(artifact, data)
    assert len(output["predictions"]) == 3
    assert output["metrics"] is None
    assert set(output["predictions"].CustomerRank_predicted).issubset(RANK_ORDER)
    single = predict_customers(artifact, data.iloc[:1])
    assert single["predictions"].CustomerRank_predicted.iloc[0] == output["predictions"].CustomerRank_predicted.iloc[0]
    if artifact.model_type == "Regression":
        np.testing.assert_allclose(output["predictions"].Spend_predicted, result["model"].predict(data[list(FEATURE_COLUMNS)]))
        assert artifact.model.thresholds_ == result["thresholds"]
    if artifact.model_type == "Clustering":
        assert "ClusterID" in output["predictions"]
        assert artifact.model.rank_mapper_.cluster_to_rank_ == result["model"].rank_mapper_.cluster_to_rank_
    probability_columns = [column for column in output["predictions"] if column.startswith("Probability_")]
    if probability_columns:
        np.testing.assert_allclose(output["predictions"][probability_columns].sum(axis=1), 1)
        probability_model = result["model"].estimator_ if name == "Decision Tree" else result["model"]
        expected = probability_model.predict_proba(data[list(FEATURE_COLUMNS)])
        for index, rank in enumerate(probability_model.classes_):
            np.testing.assert_allclose(output["predictions"][f"Probability_{rank}"], expected[:, index])
    if name == "SVC":
        assert not probability_columns  # Default training did not enable probabilities.
    assert before == {path.name: path.read_bytes() for path in destination.iterdir()}


def test_actual_labels_are_evaluation_only_and_partial_labels_do_not_create_metrics(trained, tmp_path):
    name, result = trained
    save_experiment(result, tmp_path / "run")
    artifact = load_trained_artifact(tmp_path, name)
    data = input_rows(4)
    baseline = predict_customers(artifact, data)
    data[ACTUAL_RANK_COLUMN] = list(RANK_ORDER)
    labeled = predict_customers(artifact, data)
    assert labeled["predictions"].CustomerRank_predicted.tolist() == baseline["predictions"].CustomerRank_predicted.tolist()
    expected = evaluate_classification(data[ACTUAL_RANK_COLUMN], labeled["predictions"].CustomerRank_predicted)
    assert labeled["metrics"] == expected
    data.loc[0, ACTUAL_RANK_COLUMN] = None
    partial = predict_customers(artifact, data)
    assert partial["metrics"] is None and partial["has_partial_labels"]


@pytest.mark.parametrize("name", MODEL_SPECS)
def test_missing_artifact_never_uses_another_model(name, tmp_path):
    with pytest.raises(FileNotFoundError, match=name):
        load_trained_artifact(tmp_path, name)


def test_forest_classifier_is_not_accepted_as_forest_regressor(tmp_path):
    result = run_training(synthetic_transactions(), model_name="rf")
    folder = save_experiment(result, tmp_path / "wrong-model")
    metadata = result["metadata"].copy()
    metadata.update(model="Random Forest Regressor", model_type="Regression")
    (folder / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="đúng lớp"):
        load_trained_artifact(tmp_path, "Random Forest Regressor")


@pytest.mark.parametrize("damage", ["threshold", "schema", "not_fitted", "no_model"])
def test_invalid_latest_artifact_is_reported_instead_of_falling_back(tmp_path, damage):
    result = run_training(synthetic_transactions(), model_name="ridge")
    save_experiment(result, tmp_path / "old-valid")
    folder = save_experiment(result, tmp_path / "new-invalid")
    metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
    if damage == "threshold":
        metadata["rank_thresholds"]["q50"] += 1
    elif damage == "schema":
        metadata["feature_columns"].reverse()
    elif damage == "not_fitted":
        joblib.dump(type(result["model"])(), folder / "model.joblib")
    else:
        (folder / "model.joblib").rename(folder / "missing.joblib")
    (folder / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError):
        load_trained_artifact(tmp_path, "Ridge Regression")


def test_svc_probabilities_only_appear_when_enabled_during_training(tmp_path):
    from src.models.train_svc import train_svc_rank_model

    dataset = run_training(synthetic_transactions(), model_name="svc")["dataset"]
    result = train_svc_rank_model(dataset, probability=True)
    save_experiment(result, tmp_path / "svc")
    artifact = load_trained_artifact(tmp_path, "SVC")
    data = input_rows(2)
    predictions = predict_customers(artifact, data)["predictions"]
    expected = result["model"].predict_proba(data[list(FEATURE_COLUMNS)])
    for index, rank in enumerate(result["model"].classes_):
        np.testing.assert_allclose(predictions[f"Probability_{rank}"], expected[:, index])


def test_incomplete_kmeans_mapping_is_not_accepted(tmp_path):
    result = run_training(synthetic_transactions(), model_name="kmeans")
    folder = save_experiment(result, tmp_path / "kmeans")
    metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
    metadata["cluster_to_rank"].pop(next(iter(metadata["cluster_to_rank"])))
    (folder / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="ánh xạ"):
        load_trained_artifact(tmp_path, "K-Means")
