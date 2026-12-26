"""Streamlit interaction tests for the manual prediction page."""

from pathlib import Path
import io

import pytest
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.inference import ACTUAL_RANK_COLUMN, MODEL_SPECS
from src.train import run_training, save_experiment
from test_gradient_boosting_pipeline import synthetic_transactions
from test_inference import input_rows


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
PAGE = "Phân hạng khách hàng"


def navigate(app, page_name):
    button = next(item for item in app.button if item.label == page_name)
    button.click().run()


def open_page(tmp_path, monkeypatch):
    monkeypatch.setenv("CUSTOMER_RANKING_OUTPUTS_ROOT", str(tmp_path))
    monkeypatch.setenv("CUSTOMER_RANKING_DATA_ROOT", str(tmp_path / "empty-data"))
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    navigate(app, PAGE)
    app.button(key="nav_rank_source_1").click().run()
    assert not app.exception
    return app


def select_model(app, model_name):
    index = list(MODEL_SPECS).index(model_name)
    app.button(key=f"prediction_model_model_option_{index}").click().run()


def enter_rows(app, rows):
    # AppTest exposes data_editor edits through its widget session state.
    # Browser edit events encode empty cells as JSON null, not float NaN.
    records = rows.astype(object).where(pd.notna(rows), None).to_dict(orient="records")
    app.session_state["prediction_editor_manual"] = {
        "edited_rows": {0: records[0]}, "added_rows": records[1:], "deleted_rows": [],
    }


def test_manual_page_lists_exact_ten_models_and_disables_missing_artifacts(tmp_path, monkeypatch):
    app = open_page(tmp_path, monkeypatch)
    selector = [app.button(key=f"prediction_model_model_option_{index}") for index in range(len(MODEL_SPECS))]
    expected = [
        "K-Means", "Hồi quy logistic (Logistic Regression)", "Cây quyết định (Decision Tree)",
        "Rừng ngẫu nhiên (Random Forest)", "Tăng cường gradient (Gradient Boosting)",
        "Láng giềng gần nhất (KNN)", "Máy véc-tơ hỗ trợ (SVC)", "Hồi quy tuyến tính (Linear Regression)",
        "Hồi quy Ridge (Ridge Regression)", "Rừng ngẫu nhiên hồi quy (Random Forest Regressor)",
    ]
    assert len(selector) == len(expected) == 10
    assert all(name in button.label for name, button in zip(expected, selector))
    for name in MODEL_SPECS:
        select_model(app, name)
        assert not app.exception
        assert next(button for button in app.button if button.label == "Chạy kiểm thử").disabled
        assert any("Chưa có artifact" in warning.value for warning in app.warning)
        assert not app.metric


@pytest.mark.parametrize("key,name", [("kmeans", "K-Means"), ("dt", "Decision Tree"), ("ridge", "Ridge Regression")])
def test_user_edits_rows_predicts_and_evaluates_only_when_all_labels_exist(key, name, tmp_path, monkeypatch):
    run = run_training(synthetic_transactions(), model_name=key)
    destination = save_experiment(run, tmp_path / "runs" / "model")
    before = {path.name: path.read_bytes() for path in destination.iterdir()}
    app = open_page(tmp_path, monkeypatch)
    select_model(app, name)
    rows = input_rows(2)
    enter_rows(app, rows)
    next(button for button in app.button if button.label == "Chạy kiểm thử").click().run()
    assert not app.exception and not app.error
    assert any(metric.label == "Tổng số khách hàng đã kiểm thử" and metric.value == "2" for metric in app.metric)
    assert not any(metric.label == "Độ chính xác (Accuracy)" for metric in app.metric)
    assert any("Không có hạng thực tế" in info.value for info in app.info)
    assert len(app.get("download_button")) == 1
    distribution = next(table.value for table in app.dataframe if "Số khách hàng" in table.value)
    assert len(distribution) == 4 and distribution["Số khách hàng"].sum() == 2
    rows[ACTUAL_RANK_COLUMN] = ["Gold", "Bronze"]
    enter_rows(app, rows)
    next(button for button in app.button if button.label == "Chạy kiểm thử").click().run()
    assert not app.exception and not app.error
    assert any(metric.label == "Độ chính xác (Accuracy)" for metric in app.metric)

    rows.loc[0, ACTUAL_RANK_COLUMN] = None
    enter_rows(app, rows)
    next(button for button in app.button if button.label == "Chạy kiểm thử").click().run()
    assert not app.exception and not app.error
    assert not any(metric.label == "Độ chính xác (Accuracy)" for metric in app.metric)
    assert any("Chưa có đủ hạng thực tế" in info.value for info in app.info)

    # Changed input invalidates previous results even before another prediction.
    rows.loc[0, "Frequency"] = 0
    enter_rows(app, rows)
    app.run()
    assert not app.metric
    next(button for button in app.button if button.label == "Chạy kiểm thử").click().run()
    assert not app.exception
    assert any("Frequency" in error.value for error in app.error)
    assert before == {path.name: path.read_bytes() for path in destination.iterdir()}


@pytest.mark.parametrize("damage", ["empty", "missing_feature", "text_feature", "numeric_label", "future_column"])
def test_csv_input_errors_are_reported_without_crashing(damage, tmp_path, monkeypatch):
    save_experiment(run_training(synthetic_transactions(), model_name="kmeans"), tmp_path / "runs" / "model")
    data = input_rows(1)
    if damage == "missing_feature":
        data = data.drop(columns="Monetary")
    elif damage == "text_feature":
        data["Monetary"] = "invalid"
    elif damage == "numeric_label":
        data[ACTUAL_RANK_COLUMN] = 123
    elif damage == "future_column":
        data["FutureSpend"] = 100
    content = b"" if damage == "empty" else data.to_csv(index=False).encode("utf-8-sig")
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: io.BytesIO(content) if kwargs.get("key") == "prediction_csv" else None)
    app = open_page(tmp_path, monkeypatch)
    assert not app.exception
    button = next(button for button in app.button if button.label == "Chạy kiểm thử")
    if damage == "empty":
        assert button.disabled and app.error
    else:
        button.click().run()
        assert not app.exception and app.error
    assert not app.metric


def test_deleting_editor_row_and_switching_model_clears_previous_results(tmp_path, monkeypatch):
    save_experiment(run_training(synthetic_transactions(), model_name="kmeans"), tmp_path / "runs" / "model")
    app = open_page(tmp_path, monkeypatch)
    enter_rows(app, input_rows(1))
    next(button for button in app.button if button.label == "Chạy kiểm thử").click().run()
    assert app.metric[0].value == "1"
    app.session_state["prediction_editor_manual"] = {"edited_rows": {}, "added_rows": [], "deleted_rows": [0]}
    app.run()
    assert not app.metric
    next(button for button in app.button if button.label == "Chạy kiểm thử").click().run()
    assert not app.exception and app.error
    enter_rows(app, input_rows(1))
    next(button for button in app.button if button.label == "Chạy kiểm thử").click().run()
    assert app.metric[0].value == "1"
    select_model(app, "SVC")
    assert not app.exception and not app.metric
    assert next(button for button in app.button if button.label == "Chạy kiểm thử").disabled
