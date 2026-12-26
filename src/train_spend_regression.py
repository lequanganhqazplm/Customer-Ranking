"""Shared training for Ridge and Random Forest Regressor; Linear Regression stays intact."""

import time

import pandas as pd

from src.evaluate import evaluate_regression, evaluate_spend_regression, make_model_result
from src.feature_engineering import FEATURE_COLUMNS, assign_customer_rank, split_customer_dataset
from src.models.ridge_regression_model import RidgeRegressionRankModel
from src.models.random_forest_regressor_model import RandomForestRegressorRankModel
from src.predict import build_model_input
from src.train import _attr_iso, _evaluation_set_id, _rank_distribution


REGRESSORS = {
    "ridge_regression": ("Ridge Regression", RidgeRegressionRankModel),
    "random_forest_regressor": ("Random Forest Regressor", RandomForestRegressorRankModel),
}


def train_spend_regression_rank_model(dataset, *, model_name, test_size=0.2, random_state=42, model_params=None):
    if model_name not in REGRESSORS:
        raise ValueError(f"Unsupported spend regression model: {model_name}")
    if not isinstance(dataset, pd.DataFrame) or dataset.empty:
        raise ValueError("dataset must be a non-empty customer DataFrame.")
    display_name, model_class = REGRESSORS[model_name]
    train, test, thresholds = split_customer_dataset(dataset, test_size=test_size, random_state=random_state)
    if train.empty or test.empty:
        raise ValueError("Regression training and evaluation require non-empty customer splits.")
    X_train, X_test = build_model_input(train), build_model_input(test)
    params = dict(model_params or {})
    if "random_state" in params and params["random_state"] != random_state:
        raise ValueError("Set random_state through the shared training argument.")
    params["random_state"] = random_state
    model = model_class(**params)
    started = time.perf_counter()
    model.fit(X_train, train["FutureSpend"], thresholds=thresholds)
    training_time = time.perf_counter() - started
    started = time.perf_counter()
    spend = model.predict(X_test)
    ranks = assign_customer_rank(spend, thresholds.q50, thresholds.q85)
    prediction_time = time.perf_counter() - started
    metrics = evaluate_regression(test["FutureSpend"], spend, thresholds)
    spend_metrics = evaluate_spend_regression(test["FutureSpend"], spend, thresholds)
    evaluation_id = _evaluation_set_id(test["CustomerID"], thresholds)
    row = make_model_result(
        display_name, "Regression", metrics, training_time=training_time,
        prediction_time=prediction_time, evaluation_set_id=evaluation_id,
    )
    predictions = pd.DataFrame({
        "CustomerID": test["CustomerID"].to_numpy(),
        "CustomerRank_true": test["CustomerRank"].to_numpy(),
        "CustomerRank_predicted": ranks,
        "Spend_true": test["FutureSpend"].to_numpy(),
        "Spend_predicted": spend,
    })
    metadata = {
        "model": display_name, "model_type": "Regression", "target": "FutureSpend",
        "feature_columns": list(FEATURE_COLUMNS), "model_parameters": model.get_params(),
        "random_state": random_state, "test_size": test_size,
        "n_train_customers": len(train), "n_test_customers": len(test),
        "evaluation_set_id": evaluation_id, "rank_thresholds": thresholds.as_dict(),
        "regression_metrics": spend_metrics,
        "train_rank_distribution": _rank_distribution(train["CustomerRank"]),
        "test_rank_distribution": _rank_distribution(test["CustomerRank"]),
        "prediction_window_start": _attr_iso(dataset, "prediction_start"),
        "observation_end": _attr_iso(dataset, "observation_end"),
        "temporal_scope": "single cutoff; not a multi-period backtest",
        "spend_prediction_policy": "clip at zero, matching Linear Regression",
    }
    if isinstance(model, RidgeRegressionRankModel):
        metadata["coefficients"] = model.get_coefficients().to_dict(orient="records")
        metadata["coefficient_scale"] = "standardized historical features"
    else:
        metadata["feature_importances"] = [
            {"Feature": feature, "Importance": float(value)}
            for feature, value in zip(FEATURE_COLUMNS, model.feature_importances_)
        ]
    return {
        "model": model, "metrics": metrics, "regression_metrics": spend_metrics,
        "result_row": row, "predictions": predictions, "metadata": metadata,
        "train_customer_ids": train["CustomerID"].tolist(),
        "test_customer_ids": test["CustomerID"].tolist(), "thresholds": thresholds,
    }
