"""Exercise all ten estimators through training, persistence, and the UI.

Every run uses synthetic transactions and pytest's temporary directories.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard_helpers import MODEL_CATALOG, comparable_model_results, comparable_run_results
from src.evaluate import COMMON_METRICS, evaluate_classification
from src.feature_engineering import FEATURE_COLUMNS, split_customer_dataset
from src.train import run_training, save_experiment
from test_gradient_boosting_pipeline import synthetic_transactions


def navigate(app, page_name):
    next(widget for widget in app.button if widget.label == page_name).click().run()


def select_model(app, model_name):
    index = next(index for index, item in enumerate(MODEL_CATALOG) if item["name"] == model_name)
    app.button(key=f"ui_page_model_model_option_{index}").click().run()


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    ("kmeans", "K-Means", "K-Means (phân cụm)"),
    ("logistic_regression", "Logistic Regression", "Hồi quy logistic (Logistic Regression)"),
    ("decision_tree", "Decision Tree", "Cây quyết định (Decision Tree)"),
    ("random_forest", "Random Forest", "Rừng ngẫu nhiên (Random Forest)"),
    ("gradient_boosting", "Gradient Boosting", "Tăng cường gradient (Gradient Boosting)"),
    ("knn", "KNN", "Láng giềng gần nhất (KNN)"),
    ("svc", "SVC", "Máy véc-tơ hỗ trợ (SVC)"),
    ("linear_regression", "Linear Regression", "Hồi quy tuyến tính (Linear Regression)"),
    ("ridge_regression", "Ridge Regression", "Hồi quy Ridge (Ridge Regression)"),
    ("random_forest_regressor", "Random Forest Regressor", "Rừng ngẫu nhiên hồi quy (Random Forest Regressor)"),
]


@pytest.mark.parametrize("key,name,display", MODELS, ids=[row[0] for row in MODELS])
def test_each_model_trains_on_shared_holdout_and_reloads_in_fresh_process(key, name, display, tmp_path):
    result = run_training(synthetic_transactions(), model_name=key)
    train, test, thresholds = split_customer_dataset(result["dataset"])
    assert result["metadata"]["model"] == name
    assert result["train_customer_ids"] == train.CustomerID.tolist()
    assert result["test_customer_ids"] == test.CustomerID.tolist()
    assert not set(train.CustomerID) & set(test.CustomerID)
    assert result["thresholds"] == thresholds
    assert tuple(result["model"].feature_names_in_) == FEATURE_COLUMNS
    if hasattr(result["model"], "scaler_"):
        np.testing.assert_allclose(result["model"].scaler_.mean_, train[list(FEATURE_COLUMNS)].mean())
    expected = evaluate_classification(
        result["predictions"].CustomerRank_true, result["predictions"].CustomerRank_predicted,
    )
    for metric in COMMON_METRICS:
        assert result["result_row"][metric] == pytest.approx(expected[metric])

    destination = save_experiment(result, tmp_path / key)
    before = {path.name: path.read_bytes() for path in destination.iterdir()}
    with pytest.raises(FileExistsError):
        save_experiment(result, destination)
    assert before == {path.name: path.read_bytes() for path in destination.iterdir()}

    # A same-process load misses non-importable module names in pickled models.
    code = """
import json, sys, joblib
import pandas as pd
from pathlib import Path
from src.feature_engineering import FEATURE_COLUMNS
from src.predict import predict_customer_rank
folder = Path(sys.argv[1])
metadata = json.loads((folder / 'run_metadata.json').read_text(encoding='utf-8'))
model = joblib.load(folder / 'model.joblib')
X = pd.DataFrame(json.load(sys.stdin), columns=list(FEATURE_COLUMNS))
predictions = predict_customer_rank(model, X, metadata['model_type'], metadata['rank_thresholds'])
print(json.dumps(predictions.tolist()))
"""
    process = subprocess.run(
        [sys.executable, "-c", code, str(destination)],
        input=test[list(FEATURE_COLUMNS)].to_json(orient="records"),
        text=True, capture_output=True, cwd=PROJECT_ROOT, timeout=60,
    )
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == result["predictions"].CustomerRank_predicted.tolist()


@pytest.mark.parametrize("key,name,display", MODELS, ids=[row[0] for row in MODELS])
def test_workspace_trains_each_model_and_displays_its_own_results(key, name, display, tmp_path, monkeypatch):
    data_root, output_root = tmp_path / "data", tmp_path / "outputs"
    raw = data_root / "raw" / "Online Retail.xlsx"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"synthetic loader fixture")
    monkeypatch.setenv("CUSTOMER_RANKING_DATA_ROOT", str(data_root))
    monkeypatch.setenv("CUSTOMER_RANKING_OUTPUTS_ROOT", str(output_root))
    monkeypatch.setattr("src.data_loader.load_data", lambda path=None: synthetic_transactions())
    monkeypatch.setattr("streamlit.rerun", lambda: None)
    app = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=30).run()
    navigate(app, "Phân hạng khách hàng")
    model_buttons = [app.button(key=f"ui_page_model_model_option_{index}") for index in range(10)]
    assert len(model_buttons) == len(MODEL_CATALOG) == 10
    assert all(
        ("K-Means" if model_name == "K-Means" else display_name) in button.label
        for (_, model_name, display_name), button in zip(MODELS, model_buttons)
    )
    select_model(app, name)
    next(widget for widget in app.button if widget.label == "Bắt đầu huấn luyện").click().run()
    assert not app.exception
    assert not app.error
    folders = list((output_root / "runs").iterdir())
    assert len(folders) == 1
    folder = folders[0]
    assert folder.name.startswith(f"rank-{key}-")
    metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(folder / "ranking_metrics.csv").iloc[0]
    assert metadata["model"] == metrics["Model"] == name

    navigate(app, "Phân hạng khách hàng")
    select_model(app, name)
    assert not app.exception
    assert not app.error
    assert any("Phân bố và dự đoán" in item.value for item in app.subheader) or name == "K-Means"
    if name in {"Decision Tree", "Random Forest", "Gradient Boosting"}:
        assert any("Mức độ đóng góp" in item.value for item in app.subheader)
    elif name in {"KNN", "SVC", "Logistic Regression"}:
        assert not any("Mức độ đóng góp" in item.value for item in app.subheader)

    navigate(app, "Bảng so sánh mô hình")
    assert not app.exception
    tables = [table.value for table in app.dataframe] + [table.value for table in app.table]
    comparison = next(table for table in tables if "Độ chính xác (Accuracy)" in table)
    assert comparison["Mô hình"].tolist() == [display]
    assert comparison.iloc[0]["Độ chính xác (Accuracy)"] == pytest.approx(metrics.Accuracy)
    statuses = next(table for table in tables if "Trạng thái" in table)
    assert len(statuses) == len(MODEL_CATALOG) == 10
    assert (statuses["Trạng thái"] == "Chưa triển khai").sum() == 0
    assert any("Hiện mới có một mô hình được đánh giá" in item.value for item in app.info)
    for page in ("Tổng quan",):
        navigate(app, page)
        assert not app.exception


def test_unknown_model_cannot_silently_train_kmeans():
    with pytest.raises(ValueError, match="Unsupported model_name"):
        run_training(synthetic_transactions(), model_name="not-a-model")


def test_all_ten_results_are_comparable_on_same_customers_labels_and_window():
    results = [run_training(synthetic_transactions(), model_name=key) for key, _, _ in MODELS]
    rows = pd.DataFrame([result["result_row"] for result in results])
    assert rows.Evaluation_Set_ID.nunique() == 1
    runs = {result["metadata"]["model"]: (result["metadata"], result["predictions"]) for result in results}
    same_set, excluded, warning = comparable_model_results(rows)
    compared, contract_excluded = comparable_run_results(same_set, runs)
    assert not excluded and not warning and not contract_excluded
    assert len(compared) == 10
    assert set(compared.Model) == {name for _, name, _ in MODELS}
