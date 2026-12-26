"""Synthetic-only tests for the Logistic Regression CustomerRank pipeline."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard_helpers import load_logistic_regression_run
from src.feature_engineering import FEATURE_COLUMNS, RANK_ORDER, split_customer_dataset
from src.models.train_logistic_regression import (
    LogisticRegressionRankClassifier,
    run_training,
    save_experiment,
    train_logistic_regression_rank_model,
)
from test_gradient_boosting_pipeline import synthetic_transactions


def test_estimator_uses_sklearn_logistic_regression_and_standard_scaler():
    result = run_training(synthetic_transactions(), C=2.0, max_iter=500, solver="lbfgs", class_weight="balanced")
    model = result["model"]
    assert isinstance(model, LogisticRegressionRankClassifier)
    assert isinstance(model.scaler_, StandardScaler)
    assert isinstance(model.estimator_, LogisticRegression)
    assert model.estimator_.C == pytest.approx(2.0)
    assert model.estimator_.max_iter == 500
    assert model.estimator_.solver == "lbfgs"
    assert model.estimator_.class_weight == "balanced"
    assert tuple(model.feature_names_in_) == FEATURE_COLUMNS
    assert set(model.classes_).issubset(set(RANK_ORDER))


def test_logistic_regression_predicts_all_four_ranks_and_matches_five_metrics():
    result = run_training(synthetic_transactions(), test_size=0.25, random_state=42)
    predictions = result["predictions"]
    assert set(predictions["CustomerRank_true"]).issubset(set(RANK_ORDER))
    assert set(predictions["CustomerRank_predicted"]).issubset(set(RANK_ORDER))
    assert set(result["model"].classes_) == set(RANK_ORDER)

    probas = result["model"].predict_proba(
        result["dataset"].set_index("CustomerID").loc[result["test_customer_ids"], list(FEATURE_COLUMNS)]
    )
    assert probas.shape == (len(predictions), 4)
    np.testing.assert_allclose(probas.sum(axis=1), 1.0, atol=1e-6)

    yt = predictions["CustomerRank_true"].to_numpy()
    yp = predictions["CustomerRank_predicted"].to_numpy()
    expected = {
        "Accuracy": accuracy_score(yt, yp),
        "Precision_Macro": precision_score(yt, yp, labels=list(RANK_ORDER), average="macro", zero_division=0),
        "Recall_Macro": recall_score(yt, yp, labels=list(RANK_ORDER), average="macro", zero_division=0),
        "F1_Macro": f1_score(yt, yp, labels=list(RANK_ORDER), average="macro", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(yt, yp),
    }
    for metric, value in expected.items():
        assert result["metrics"][metric] == pytest.approx(value)
        assert result["result_row"][metric] == pytest.approx(value)
    assert result["metadata"]["model"] == "Logistic Regression"
    assert result["metadata"]["model_type"] == "Classification"
    assert result["metadata"]["test_size"] == pytest.approx(0.25)
    assert result["metadata"]["evaluation_set_id"] == result["result_row"]["Evaluation_Set_ID"]


def test_scaler_and_model_do_not_leak_test_data():
    dataset = run_training(synthetic_transactions())["dataset"]
    train, test, thresholds = split_customer_dataset(dataset, test_size=0.2, random_state=42)
    base = train_logistic_regression_rank_model(dataset, test_size=0.2, random_state=42)
    np.testing.assert_allclose(base["model"].scaler_.mean_, train[list(FEATURE_COLUMNS)].mean())
    assert not (set(base["train_customer_ids"]) & set(base["test_customer_ids"]))

    mutated = dataset.copy()
    mutated.attrs = dict(dataset.attrs)
    is_test = mutated["CustomerID"].isin(test["CustomerID"])
    mutated.loc[is_test, "FutureSpend"] = 999999.0
    mutated.loc[is_test, "CustomerRank"] = "Diamond"
    altered = train_logistic_regression_rank_model(mutated, test_size=0.2, random_state=42)

    assert altered["thresholds"] == thresholds
    np.testing.assert_allclose(altered["model"].scaler_.mean_, base["model"].scaler_.mean_)
    np.testing.assert_allclose(altered["model"].estimator_.coef_, base["model"].estimator_.coef_)
    assert altered["predictions"]["CustomerRank_predicted"].tolist() == (
        base["predictions"]["CustomerRank_predicted"].tolist()
    )


def test_save_and_reload_artifacts_isolated_from_linear_regression(tmp_path):
    result = run_training(synthetic_transactions())
    destination = save_experiment(result, tmp_path / "runs" / "rank-logistic_regression-01")
    with pytest.raises(FileExistsError):
        save_experiment(result, destination)

    metadata, predictions, loaded_path, error = load_logistic_regression_run(tmp_path / "runs")
    assert error is None
    assert loaded_path == destination
    assert metadata["model"] == "Logistic Regression"
    assert metadata["model_type"] == "Classification"
    assert predictions["CustomerID"].tolist() == result["predictions"]["CustomerID"].astype(int).astype(str).tolist()
    assert predictions["CustomerRank_predicted"].tolist() == result["predictions"]["CustomerRank_predicted"].tolist()

    reloaded = joblib.load(destination / "model.joblib")
    X_test = result["dataset"].set_index("CustomerID").loc[result["test_customer_ids"], list(FEATURE_COLUMNS)]
    assert reloaded.predict(X_test).tolist() == result["predictions"]["CustomerRank_predicted"].tolist()

    # Ensure loader ignores Linear Regression runs.
    other_dir = tmp_path / "other_runs" / "rank-linear_regression-01"
    other_dir.mkdir(parents=True)
    (other_dir / "ranking_metrics.csv").write_text("Model\nLinear Regression\n", encoding="utf-8")
    (other_dir / "run_metadata.json").write_text(
        json.dumps({"model": "Linear Regression", "model_type": "Regression"}), encoding="utf-8"
    )
    (other_dir / "test_predictions.csv").write_text(
        "CustomerID,CustomerRank_true,CustomerRank_predicted\n1,Diamond,Diamond\n", encoding="utf-8"
    )
    meta_none, preds_none, path_none, err_none = load_logistic_regression_run(tmp_path / "other_runs")
    assert (meta_none, preds_none, path_none, err_none) == (None, None, None, None)


def test_validation_rejects_invalid_hyperparameters_and_features():
    with pytest.raises(ValueError, match="C must be a finite positive number"):
        LogisticRegressionRankClassifier(C=0.0).fit(
            pd.DataFrame({col: [1.0, 2.0] for col in FEATURE_COLUMNS}), ["Bronze", "Diamond"]
        )
    with pytest.raises(ValueError, match="max_iter must be a positive integer"):
        LogisticRegressionRankClassifier(max_iter=0).fit(
            pd.DataFrame({col: [1.0, 2.0] for col in FEATURE_COLUMNS}), ["Bronze", "Diamond"]
        )
    with pytest.raises(ValueError, match="must be fitted before prediction"):
        LogisticRegressionRankClassifier().predict(
            pd.DataFrame({col: [1.0] for col in FEATURE_COLUMNS})
        )
