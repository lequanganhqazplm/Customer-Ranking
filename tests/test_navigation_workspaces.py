"""Navigation, draft persistence and source-safe training regression coverage."""

import io
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard_training import validate_training_csv
from src.inference import MODEL_SPECS, load_trained_artifact, predict_customers
from src.train import run_training, save_experiment
from test_gradient_boosting_pipeline import synthetic_transactions
from test_inference import input_rows
from test_model_integration import MODELS
from test_prediction_dashboard import enter_rows


APP = Path(__file__).resolve().parents[1] / "app.py"
NEW = "Phân hạng từ dữ liệu mới"
PRELOADED = "Phân hạng từ dữ liệu được nạp sẵn"


def open_ranking(tmp_path, monkeypatch):
    monkeypatch.setenv("CUSTOMER_RANKING_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("CUSTOMER_RANKING_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.button(key="nav_Phân hạng khách hàng").click().run()
    assert not app.exception
    return app


def select_model(app, state_key, model_name):
    index = list(MODEL_SPECS).index(model_name)
    app.button(key=f"{state_key}_model_option_{index}").click().run()


def test_navigation_retains_independent_models_parameters_drafts_and_predictions(tmp_path, monkeypatch):
    save_experiment(run_training(synthetic_transactions(), model_name="kmeans"), tmp_path / "outputs" / "runs" / "fixture")
    app = open_ranking(tmp_path, monkeypatch)
    assert [b.label for b in app.button if b.key.startswith("nav_") and not b.key.startswith("nav_rank_source_")] == [
        "Tổng quan", "Phân hạng khách hàng", "Bảng so sánh mô hình",
    ]
    assert not app.sidebar.button and not app.sidebar.selectbox
    select_model(app, "ui_page_model", "SVC")
    app.number_input(key="preloaded_train_svc_c").set_value(2.5).run()
    app.button(key="nav_rank_source_1").click().run()
    assert app.session_state["prediction_model"] == "K-Means"
    assert app.button(key="new_train_button").disabled
    enter_rows(app, input_rows(2))
    app.button(key="run_customer_prediction").click().run()
    assert not app.exception and not app.error
    before = app.session_state["customer_prediction_result"]["output"]["predictions"].copy()
    for page in ("Tổng quan", "Bảng so sánh mô hình", "Phân hạng khách hàng"):
        app.button(key=f"nav_{page}").click().run()
        assert not app.exception
    assert app.session_state["ranking_source"] == NEW
    pd.testing.assert_frame_equal(app.session_state["customer_prediction_result"]["output"]["predictions"], before)
    assert any(metric.label == "Tổng số khách hàng đã kiểm thử" and metric.value == "2" for metric in app.metric)
    app.button(key="nav_rank_source_0").click().run()
    assert app.session_state["ui_page_model"] == "SVC"
    assert app.number_input(key="preloaded_train_svc_c").value == 2.5
    assert "Tổng số khách hàng đã kiểm thử" not in [metric.label for metric in app.metric]
    app.button(key="nav_rank_source_1").click().run()
    assert app.session_state["prediction_model"] == "K-Means"
    assert len(app.session_state["customer_input_drafts"]["prediction_editor_manual"]) == 2


@pytest.mark.parametrize("key,name,display", MODELS, ids=[model[0] for model in MODELS])
def test_new_workspace_trains_selected_pipeline_and_keeps_preloaded_runs_separate(key, name, display, tmp_path, monkeypatch):
    content = synthetic_transactions().to_csv(index=False).encode("utf-8")
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: io.BytesIO(content) if kwargs.get("key") == "new_training_csv" else None)
    app = open_ranking(tmp_path, monkeypatch)
    app.button(key="nav_rank_source_1").click().run()
    select_model(app, "prediction_model", name)
    assert not app.exception
    assert not app.button(key="new_train_button").disabled
    app.button(key="new_train_button").click().run()
    assert not app.exception and not app.error
    folders = list((tmp_path / "outputs" / "new_customer_runs").iterdir())
    assert len(folders) == 1
    assert json.loads((folders[0] / "run_metadata.json").read_text(encoding="utf-8"))["model"] == name
    assert not (tmp_path / "outputs" / "runs").exists()
    artifact = load_trained_artifact(folders[0].parent, name)
    assert len(predict_customers(artifact, input_rows(2))["predictions"]) == 2
    assert not app.button(key="run_customer_prediction").disabled
    app.button(key="nav_Bảng so sánh mô hình").click().run()
    assert any("Chưa có kết quả đánh giá hợp lệ để so sánh" in item.value for item in app.info)


@pytest.mark.parametrize("with_labels", [False, True])
def test_feature_only_upload_never_becomes_training_data(with_labels, tmp_path, monkeypatch):
    rows = input_rows(2)
    if with_labels:
        rows["Hạng thực tế"] = ["Gold", "Bronze"]
    content = rows.to_csv(index=False).encode("utf-8")
    with pytest.raises(ValueError, match="dữ liệu giao dịch"):
        validate_training_csv(content, .2, "K-Means")
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: io.BytesIO(content) if kwargs.get("key") == "new_training_csv" else None)
    app = open_ranking(tmp_path, monkeypatch)
    app.button(key="nav_rank_source_1").click().run()
    assert not app.exception and app.button(key="new_train_button").disabled
    assert not (tmp_path / "outputs").exists()
