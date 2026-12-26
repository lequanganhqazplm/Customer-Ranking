"""Regression models share Linear Regression's target, split and rank rule."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score

from src.dashboard_helpers import load_spend_regression_run
from src.evaluate import evaluate_spend_regression
from src.feature_engineering import FEATURE_COLUMNS, RankThresholds, split_customer_dataset
from src.train import run_training, save_experiment
from src.train_spend_regression import train_spend_regression_rank_model
from test_gradient_boosting_pipeline import synthetic_transactions


@pytest.fixture(params=["ridge_regression", "random_forest_regressor"])
def regression(request):
    parameters = {"alpha": 2.5} if request.param == "ridge_regression" else {"n_estimators": 12, "max_depth": 4, "min_samples_leaf": 2, "n_jobs": 1}
    return request.param, parameters, run_training(synthetic_transactions(), model_name=request.param, model_params=parameters)


def test_regression_estimator_preprocessing_and_primary_metrics(regression):
    key, params, result = regression
    model = result["model"]
    train, test, thresholds = split_customer_dataset(result["dataset"])
    assert isinstance(model.estimator_, Ridge if key == "ridge_regression" else RandomForestRegressor)
    assert model.thresholds_ == thresholds
    assert not set(train.CustomerID) & set(test.CustomerID)
    assert tuple(model.feature_names_in_) == FEATURE_COLUMNS
    for name, value in params.items():
        assert model.estimator_.get_params()[name] == value
    if key == "ridge_regression":
        np.testing.assert_allclose(model.scaler_.mean_, train[list(FEATURE_COLUMNS)].mean())
        assert len(model.get_coefficients()) == 6
    else:
        assert not hasattr(model, "scaler_")
        np.testing.assert_allclose(model.feature_importances_, model.estimator_.feature_importances_)
    predictions = result["predictions"]
    true, pred = predictions.Spend_true, predictions.Spend_predicted
    metrics = result["regression_metrics"]
    assert metrics["MAE"] == pytest.approx(mean_absolute_error(true, pred))
    assert metrics["RMSE"] == pytest.approx(np.sqrt(mean_squared_error(true, pred)))
    assert metrics["Median_AE"] == pytest.approx(median_absolute_error(true, pred))
    assert metrics["R2"] == pytest.approx(r2_score(true, pred))
    assert metrics["Rank_Accuracy"] == result["result_row"]["Accuracy"]
    assert (pred >= 0).all()


def test_regression_holdout_values_never_fit_scaler_estimator_or_thresholds(regression):
    key, params, result = regression
    original = result["dataset"]
    changed = original.copy()
    mask = changed.CustomerID.isin(result["test_customer_ids"])
    changed.loc[mask, "FutureSpend"] = 1e8
    changed.loc[mask, list(FEATURE_COLUMNS)] *= 100
    altered = train_spend_regression_rank_model(changed, model_name=key, model_params=params)
    assert altered["thresholds"] == result["thresholds"]
    X = original[list(FEATURE_COLUMNS)]
    np.testing.assert_allclose(altered["model"].predict(X), result["model"].predict(X))
    if key == "ridge_regression":
        np.testing.assert_array_equal(altered["model"].scaler_.mean_, result["model"].scaler_.mean_)


def test_regression_save_reload_validates_spend_and_rank_artifacts(regression, tmp_path):
    key, _, result = regression
    destination = save_experiment(result, tmp_path / key)
    before = {path.name: path.read_bytes() for path in destination.iterdir()}
    loaded = joblib.load(destination / "model.joblib")
    X = result["dataset"][list(FEATURE_COLUMNS)]
    np.testing.assert_allclose(loaded.predict(X), result["model"].predict(X))
    assert loaded.predict_rank(X).tolist() == result["model"].predict_rank(X).tolist()
    metadata, predictions, path, error = load_spend_regression_run(tmp_path, result["metadata"]["model"])
    assert error is None and path == destination
    assert metadata["target"] == "FutureSpend"
    assert len(predictions) == len(result["predictions"])
    with pytest.raises(FileExistsError):
        save_experiment(result, destination)
    assert before == {path.name: path.read_bytes() for path in destination.iterdir()}


@pytest.mark.parametrize("damage", ["metric", "rank", "spend", "type"])
def test_regression_loader_rejects_mismatched_artifacts(regression, tmp_path, damage):
    _, _, result = regression
    destination = save_experiment(result, tmp_path / "run")
    metadata = json.loads((destination / "run_metadata.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(destination / "test_predictions.csv")
    if damage == "metric":
        metadata["regression_metrics"]["MAE"] += 123
    elif damage == "type":
        metadata["model_type"] = "Classification"
    elif damage == "rank":
        predictions.loc[0, "CustomerRank_predicted"] = "Bronze" if predictions.loc[0, "CustomerRank_predicted"] != "Bronze" else "Diamond"
    else:
        predictions.loc[0, "Spend_true"] = -1
    predictions.to_csv(destination / "test_predictions.csv", index=False)
    (destination / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    _, predictions, _, error = load_spend_regression_run(tmp_path, result["metadata"]["model"])
    assert predictions is None and error


def test_regression_metrics_edge_cases_and_negative_prediction_clipping():
    thresholds = RankThresholds(10, 20, 3)
    metrics = evaluate_spend_regression([0, 10, 20], [-100, 8, 22], thresholds)
    assert metrics["MAE"] == pytest.approx(4 / 3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(8 / 3))
    assert evaluate_spend_regression([2], [3], thresholds)["R2"] is None
    for true, pred in [([], []), ([1], [1, 2]), ([np.nan], [1]), ([1], [np.inf]), ([-1], [0])]:
        with pytest.raises(ValueError):
            evaluate_spend_regression(true, pred, thresholds)


@pytest.mark.parametrize("model,key,args", [
    ("Ridge Regression", "ridge", ["--alpha", "3"]),
    ("Random Forest Regressor", "rfr", ["--n-estimators", "12", "--max-depth", "none", "--min-samples-leaf", "3"]),
])
def test_regression_cli_uses_configured_parameters_and_safe_outputs(model, key, args, tmp_path, monkeypatch):
    import src.train as common
    monkeypatch.setattr(common, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(common, "load_data", lambda path=None: synthetic_transactions())
    arguments = ["--model", key, "--output-dir", f"outputs/runs/{key}", *args]
    common.main(arguments)
    metadata = json.loads((tmp_path / "outputs" / "runs" / key / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["model"] == model
    if key == "ridge":
        assert metadata["model_parameters"]["alpha"] == 3
    else:
        assert metadata["model_parameters"]["n_estimators"] == 12
        assert metadata["model_parameters"]["max_depth"] is None
    with pytest.raises(SystemExit):
        common.main(arguments)
