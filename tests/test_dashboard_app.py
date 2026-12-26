"""Streamlit AppTest smoke checks against the current local reports."""

from streamlit.testing.v1 import AppTest
import pytest

from src.dashboard_helpers import MODEL_CATALOG
from pathlib import Path


def navigate(app, page_name):
    button = next(item for item in app.button if item.label == page_name)
    button.click().run()


def select_model(app, index):
    app.button(key=f"ui_page_model_model_option_{index}").click().run()


def test_navigation_and_every_model_choice_run_without_streamlit_exceptions():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=30).run()
    assert not app.exception

    navigate(app, "Phân hạng khách hàng")
    assert not app.exception
    displayed_names = [
        "K-Means (phân cụm)",
        "Hồi quy logistic (Logistic Regression)",
        "Cây quyết định (Decision Tree)",
        "Rừng ngẫu nhiên (Random Forest)",
        "Tăng cường gradient (Gradient Boosting)",
        "Láng giềng gần nhất (KNN)",
        "Máy véc-tơ hỗ trợ (SVC)",
        "Hồi quy tuyến tính (Linear Regression)",
        "Hồi quy Ridge (Ridge Regression)",
        "Rừng ngẫu nhiên hồi quy (Random Forest Regressor)",
    ]
    model_options = [app.button(key=f"ui_page_model_model_option_{index}") for index in range(len(MODEL_CATALOG))]
    assert len(model_options) == len(displayed_names) == 10
    selector_names = ["K-Means", *displayed_names[1:]]
    assert all(name in option.label for name, option in zip(selector_names, model_options))
    expected_types = {
        "Clustering": "Phân cụm không giám sát",
        "Classification": "Phân loại có giám sát",
        "Regression": "Hồi quy",
    }
    for item, option in zip(MODEL_CATALOG, model_options):
        assert expected_types[item["type"]] in option.label

    assert len(app.sidebar) == 0
    assert any(item.value == "Huấn luyện mô hình" for item in app.subheader)
    assert next(widget for widget in app.button if widget.label == "Bắt đầu huấn luyện")

    expected_metric_labels = [
        "Độ chính xác (Accuracy)",
        "Độ chính xác TB các hạng (Macro Precision)",
        "Nhận diện TB các hạng (Macro Recall)",
        "Điểm F1 TB các hạng (Macro F1)",
        "Độ chính xác cân bằng (Balanced Accuracy)",
    ]
    for model_index, (model_info, display_name) in enumerate(zip(MODEL_CATALOG, displayed_names)):
        select_model(app, model_index)
        assert not app.exception
        assert any(element.value == display_name for element in app.subheader)
        assert "Thông tin dữ liệu" in [element.value for element in app.subheader]
        assert "Đánh giá mô hình" in [element.value for element in app.subheader]
        assert [metric.label for metric in app.metric[:5]] == expected_metric_labels
        if not model_info["implemented"]:
            assert any("Chưa triển khai" in item.value for item in app.info)
            assert [metric.value for metric in app.metric[:5]] == ["N/A"] * 5
        if model_info["type"] == "Regression" and app.metric[0].value != "N/A":
            reg_labels = [metric.label for metric in app.metric]
            assert reg_labels == expected_metric_labels + [
                "Mẫu huấn luyện",
                "Mẫu kiểm tra",
                "Mã tập đánh giá",
                "Sai số tuyệt đối TB (MAE)",
                "Sai số toàn phương (RMSE)",
                "Sai số trung vị (Median AE)",
                "Hệ số xác định (R²)",
            ]

    select_model(app, 2)
    assert not app.exception
    assert any("Cây quyết định (Decision Tree)" in element.value for element in app.subheader)

    select_model(app, 0)
    assert not app.exception
    if (Path(__file__).resolve().parents[1] / "outputs" / "runs" / "rank-kmeans-rfm-map-20261028" / "test_predictions.csv").is_file():
        assert any("Silhouette" in metric.label for metric in app.metric)
        assert any("Đặc điểm cụm và hạng được gán" in element.value for element in app.subheader)
        assert all("Evaluation_Set_ID" not in item.value for item in app.caption)
        profile = next(
            table.value for table in app.dataframe
            if {"Mã cụm", "Hạng được gán", "Số khách hàng trong tập huấn luyện"}.issubset(set(table.value.columns))
        )
        assert len(profile) == 4

    for page_name in ("Bảng so sánh mô hình", "Tổng quan"):
        navigate(app, page_name)
        assert not app.exception
        if page_name == "Bảng so sánh mô hình":
            status_table = next(
                table.value for table in app.dataframe
                if {"Mô hình", "Trạng thái"}.issubset(set(table.value.columns))
            )
            expected_unimplemented = sum(not model["implemented"] for model in MODEL_CATALOG)
            assert len(status_table) == len(MODEL_CATALOG)
            assert (status_table["Trạng thái"] == "Chưa triển khai").sum() == expected_unimplemented

            visible_captions = [item.value for item in app.caption]
            assert all("Evaluation_Set_ID" not in caption for caption in visible_captions)


def test_empty_data_and_evaluation_states_are_clear_and_do_not_crash(tmp_path, monkeypatch):
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setenv("CUSTOMER_RANKING_DATA_ROOT", str(tmp_path / "empty-data"))
    monkeypatch.setenv("CUSTOMER_RANKING_OUTPUTS_ROOT", str(tmp_path / "empty-outputs"))

    app = AppTest.from_file(app_path, default_timeout=30).run()
    assert not app.exception
    assert any("Chưa có dữ liệu đặc trưng" in item.value for item in app.warning)

    navigate(app, "Phân hạng khách hàng")
    select_model(app, 1)
    assert not app.exception
    assert any("Chưa có kết quả đánh giá Logistic Regression" in item.value for item in app.info)
    assert len(app.metric) == 8
    assert [metric.value for metric in app.metric[:5]] == ["N/A"] * 5

    navigate(app, "Bảng so sánh mô hình")
    assert not app.exception
    assert any("Chưa có kết quả đánh giá hợp lệ để so sánh" in item.value for item in app.info)


def test_customer_lookup_distinguishes_predicted_and_unpredicted_customers(tmp_path, monkeypatch):
    from src.dashboard_helpers import RANK_DISPLAY_NAMES
    from src.feature_engineering import FEATURE_COLUMNS
    from src.train import run_training, save_experiment
    from test_gradient_boosting_pipeline import synthetic_transactions

    project_root = Path(__file__).resolve().parents[1]
    result = run_training(synthetic_transactions(), model_name="kmeans")
    data_root, outputs_root = tmp_path / "data", tmp_path / "outputs"
    save_experiment(result, outputs_root / "runs" / "lookup-fixture")
    processed = data_root / "processed"
    processed.mkdir(parents=True)
    result["dataset"][["CustomerID", *FEATURE_COLUMNS]].to_csv(processed / "customer_features.csv", index=False)
    monkeypatch.setenv("CUSTOMER_RANKING_DATA_ROOT", str(data_root))
    monkeypatch.setenv("CUSTOMER_RANKING_OUTPUTS_ROOT", str(outputs_root))
    expected = result["predictions"].iloc[0]

    app = AppTest.from_file(project_root / "app.py").run()
    navigate(app, "Tổng quan")
    app.text_input[0].set_value(str(int(expected.CustomerID))).run()
    assert not app.exception
    assert next(metric for metric in app.metric if metric.label == "Hạng khách hàng dự đoán").value == RANK_DISPLAY_NAMES[expected.CustomerRank_predicted]
    assert next(metric for metric in app.metric if metric.label == "Mã cụm").value == f"Cụm {int(expected.Cluster)}"

    app.text_input[0].set_value(str(int(result["train_customer_ids"][0]))).run()
    assert not app.exception
    assert next(metric for metric in app.metric if metric.label == "Hạng khách hàng dự đoán").value == "Chưa có kết quả dự đoán"
    assert next(metric for metric in app.metric if metric.label == "Mã cụm").value == "Chưa có kết quả dự đoán"
