"""Streamlit dashboard for customer ranks, model results, and customer lookup."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from src.dashboard_helpers import (
    FEATURE_REPORT_COLUMNS,
    MODEL_CATALOG,
    MODEL_RESULT_COLUMNS,
    RANK_DISPLAY_NAMES,
    RANK_ORDER,
    available_model_results,
    comparable_model_results,
    comparable_run_results,
    load_dt_run,
    load_gb_run,
    load_knn_run,
    load_logistic_regression_run,
    load_rf_run,
    load_svc_run,
    load_spend_regression_run,
    read_csv_report,
    validate_feature_report,
    validate_model_results,
    validate_test_predictions,
    validated_feature_importances,
)
from src.dashboard_ui import (
    MODEL_LESSONS,
    RANKING_SOURCES,
    apply_dashboard_theme,
    render_bar_chart,
    render_method_note,
    render_scatter_chart,
    style_data_table,
    render_model_learning_panel,
    render_page_header,
    render_top_navigation,
    preserve_workspace_state,
)
from src.model_selector import render_model_selector
from src.evaluate import evaluate_classification, evaluate_spend_regression
from src.feature_engineering import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("CUSTOMER_RANKING_DATA_ROOT", PROJECT_ROOT / "data"))
OUTPUTS_ROOT = Path(os.environ.get("CUSTOMER_RANKING_OUTPUTS_ROOT", PROJECT_ROOT / "outputs"))
PROCESSED_DIR = DATA_ROOT / "processed"
METRICS_DIR = OUTPUTS_ROOT / "metrics"
RUNS_DIR = OUTPUTS_ROOT / "runs"

METRICS = (
    ("Accuracy", "Độ chính xác (Accuracy)"),
    ("Precision_Macro", "Độ chính xác TB các hạng (Macro Precision)"),
    ("Recall_Macro", "Nhận diện TB các hạng (Macro Recall)"),
    ("F1_Macro", "Điểm F1 TB các hạng (Macro F1)"),
    ("Balanced_Accuracy", "Độ chính xác cân bằng (Balanced Accuracy)"),
)
MODEL_DISPLAY_NAMES = {
    "K-Means": "K-Means (phân cụm)",
    "Logistic Regression": "Hồi quy logistic (Logistic Regression)",
    "Decision Tree": "Cây quyết định (Decision Tree)",
    "Random Forest": "Rừng ngẫu nhiên (Random Forest)",
    "Gradient Boosting": "Tăng cường gradient (Gradient Boosting)",
    "KNN": "Láng giềng gần nhất (KNN)",
    "SVC": "Máy véc-tơ hỗ trợ (SVC)",
    "Linear Regression": "Hồi quy tuyến tính (Linear Regression)",
    "Ridge Regression": "Hồi quy Ridge (Ridge Regression)",
    "Random Forest Regressor": "Rừng ngẫu nhiên hồi quy (Random Forest Regressor)",
}
MODEL_NAMES = [item["name"] for item in MODEL_CATALOG]
MODEL_TYPE_LABELS = {
    "K-Means": "Phân cụm không giám sát",
    "Logistic Regression": "Phân loại có giám sát",
    "Decision Tree": "Phân loại có giám sát",
    "Random Forest": "Phân loại có giám sát",
    "Gradient Boosting": "Phân loại có giám sát",
    "KNN": "Phân loại có giám sát",
    "SVC": "Phân loại có giám sát",
    "Linear Regression": "Hồi quy",
    "Ridge Regression": "Hồi quy",
    "Random Forest Regressor": "Hồi quy",
}
MODEL_SELECTOR_DISPLAY_NAMES = {
    **MODEL_DISPLAY_NAMES,
    "K-Means": "K-Means",
}
MODEL_KEY_BY_NAME = {
    "K-Means": "kmeans",
    "Logistic Regression": "logistic_regression",
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest",
    "Gradient Boosting": "gradient_boosting",
    "KNN": "knn",
    "SVC": "svc",
    "Linear Regression": "linear_regression",
    "Ridge Regression": "ridge_regression",
    "Random Forest Regressor": "random_forest_regressor",
}
MODEL_TYPE_NAMES = {
    "Clustering": "Phân cụm",
    "Classification": "Phân loại",
    "Regression": "Hồi quy",
}
FEATURE_NAMES = {
    "CustomerID": "Mã khách hàng",
    "CustomerRank_predicted": "Hạng khách hàng dự đoán",
    "ClusterID": "Mã cụm",
    "Recency": "Số ngày từ lần mua gần nhất",
    "Frequency": "Số hóa đơn",
    "Monetary": "Tổng tiền mua hàng (£)",
    "TotalQuantity": "Tổng số lượng sản phẩm",
    "UniqueProducts": "Số loại sản phẩm khác nhau",
    "AvgOrderValue": "Giá trị trung bình mỗi hóa đơn (£)",
}

st.set_page_config(page_title="Phân hạng khách hàng", layout="wide", initial_sidebar_state="collapsed")
apply_dashboard_theme()
preserve_workspace_state()


@st.cache_data(show_spinner=False)
def load_report(file_path: str, required_columns: tuple = ()):
    return read_csv_report(file_path, required_columns)


def load_ranking_results():
    """Load actual results and use only the newest saved result per model."""
    paths = []
    direct_path = METRICS_DIR / "ranking_metrics.csv"
    if direct_path.is_file():
        paths.append(direct_path)
    if RUNS_DIR.is_dir():
        paths.extend(
            sorted(
                RUNS_DIR.glob("*/ranking_metrics.csv"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
        )
    paths.sort(key=lambda path: path.stat().st_mtime, reverse=True)

    frames, warnings = [], []
    for path in paths:
        report, error = load_report(str(path), MODEL_RESULT_COLUMNS)
        if error:
            warnings.append("Một bảng kết quả không đọc được và đã được bỏ qua.")
            continue
        validated, message = validate_model_results(report)
        if validated is None:
            warnings.append("Một bảng kết quả thiếu dữ liệu cần thiết và đã được bỏ qua.")
            continue
        frames.append(validated)
        if message:
            warnings.append("Có kết quả không xác định được cùng tập kiểm tra.")

    if not frames:
        return None, warnings
    combined = pd.concat(frames, ignore_index=True)
    duplicates = combined.loc[combined["Model"].duplicated(keep=False), "Model"].unique().tolist()
    if duplicates:
        warnings.append("Có nhiều lần chạy cho cùng mô hình; chỉ dùng kết quả mới nhất.")
        combined = combined.drop_duplicates("Model", keep="first")
    validated, message = validate_model_results(combined)
    if message:
        warnings.append("Một số mô hình không thể xác nhận dùng chung tập kiểm tra.")
    return validated, list(dict.fromkeys(warnings))


def load_latest_rank_run():
    """Load the latest K-Means run that follows the current rank-mapping rule."""
    if not RUNS_DIR.is_dir():
        return None, None, None, None
    candidates = sorted(
        RUNS_DIR.glob("*/ranking_metrics.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for metrics_path in candidates:
        metadata_path = metrics_path.parent / "run_metadata.json"
        if not metadata_path.is_file():
            continue
        try:
            with metadata_path.open("r", encoding="utf-8") as stream:
                metadata = json.load(stream)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None, None, None, "Không đọc được thông tin kết quả K-Means."
        if not isinstance(metadata, dict) or metadata.get("model") != "K-Means":
            continue
        if metadata.get("cluster_mapping_strategy") != "train_rfm_percentile_composite":
            return None, None, None, "Kết quả K-Means cũ chưa có quy tắc ánh xạ hạng hiện hành."
        predictions, error = load_report(str(metrics_path.parent / "test_predictions.csv"))
        if error:
            return metadata, None, metrics_path.parent, "Chưa có bảng dự đoán để hiển thị."
        predictions, error = validate_test_predictions(predictions)
        return metadata, predictions, metrics_path.parent, error
    return None, None, None, None


customers, customers_error = load_report(str(PROCESSED_DIR / "customer_features.csv"), FEATURE_REPORT_COLUMNS)
if customers is not None:
    customers, customers_error = validate_feature_report(customers)

rank_results, rank_result_warnings = load_ranking_results()
rank_metadata, rank_predictions, rank_run_path, rank_run_error = load_latest_rank_run()
logreg_metadata, logreg_predictions, logreg_run_path, logreg_run_error = load_logistic_regression_run(RUNS_DIR)
dt_metadata, dt_predictions, dt_run_path, dt_run_error = load_dt_run(RUNS_DIR)
rf_metadata, rf_predictions, rf_run_path, rf_run_error = load_rf_run(RUNS_DIR)
gb_metadata, gb_predictions, gb_run_path, gb_run_error = load_gb_run(RUNS_DIR)
knn_metadata, knn_predictions, knn_run_path, knn_run_error = load_knn_run(RUNS_DIR)
svc_metadata, svc_predictions, svc_run_path, svc_run_error = load_svc_run(RUNS_DIR)
spend_runs = {name: load_spend_regression_run(RUNS_DIR, name)
              for name in ("Ridge Regression", "Random Forest Regressor")}
if rank_results is not None and not rank_results.empty and (
    rank_metadata is None or rank_predictions is None or rank_run_error
):
    stale_rank = rank_results["Model"].astype(str).eq("K-Means")
    if stale_rank.any():
        rank_results = rank_results.loc[~stale_rank].reset_index(drop=True)
        rank_result_warnings.append("K-Means chưa có kết quả ánh xạ và dự đoán hợp lệ nên đã được loại khỏi so sánh.")
if rank_results is not None and not rank_results.empty and (
    logreg_metadata is None or logreg_predictions is None or logreg_run_error
):
    stale_logreg = rank_results["Model"].astype(str).eq("Logistic Regression")
    if stale_logreg.any():
        rank_results = rank_results.loc[~stale_logreg].reset_index(drop=True)
        rank_result_warnings.append("Logistic Regression chưa có dự đoán hợp lệ nên đã được loại khỏi so sánh.")
if rank_results is not None and not rank_results.empty and (
    dt_metadata is None or dt_predictions is None or dt_run_error
):
    stale_dt = rank_results["Model"].astype(str).eq("Decision Tree")
    if stale_dt.any():
        rank_results = rank_results.loc[~stale_dt].reset_index(drop=True)
        rank_result_warnings.append("Decision Tree chưa có dự đoán hợp lệ nên đã được loại khỏi so sánh.")
if rank_results is not None and not rank_results.empty and (
    rf_metadata is None or rf_predictions is None or rf_run_error
):
    stale_rf = rank_results["Model"].astype(str).eq("Random Forest")
    if stale_rf.any():
        rank_results = rank_results.loc[~stale_rf].reset_index(drop=True)
        rank_result_warnings.append("Random Forest chưa có dự đoán hợp lệ nên đã được loại khỏi so sánh.")
if rank_results is not None and not rank_results.empty and (
    knn_metadata is None or knn_predictions is None or knn_run_error
):
    stale_knn = rank_results["Model"].astype(str).eq("KNN")
    if stale_knn.any():
        rank_results = rank_results.loc[~stale_knn].reset_index(drop=True)
        rank_result_warnings.append("KNN chưa có dự đoán hợp lệ nên đã được loại khỏi so sánh.")
if rank_results is not None and not rank_results.empty and (
    svc_metadata is None or svc_predictions is None or svc_run_error
):
    stale_svc = rank_results["Model"].astype(str).eq("SVC")
    if stale_svc.any():
        rank_results = rank_results.loc[~stale_svc].reset_index(drop=True)
        rank_result_warnings.append("SVC chưa có dự đoán hợp lệ nên đã được loại khỏi so sánh.")
# Bind Gradient Boosting metrics to the exact run validated with its predictions,
# even if a standalone metrics CSV or an older cached row has the same model name.
if rank_results is not None and not rank_results.empty:
    gb_rows = rank_results["Model"].eq("Gradient Boosting")
    if gb_run_error or gb_metadata is None or gb_predictions is None:
        if gb_rows.any():
            rank_results = rank_results.loc[~gb_rows].reset_index(drop=True)
            rank_result_warnings.append("Gradient Boosting chưa có kết quả hợp lệ nên đã được loại khỏi so sánh.")
    elif gb_rows.any():
        gb_metrics, _ = read_csv_report(gb_run_path / "ranking_metrics.csv", MODEL_RESULT_COLUMNS)
        rank_results.loc[gb_rows, list(MODEL_RESULT_COLUMNS)] = gb_metrics[list(MODEL_RESULT_COLUMNS)].to_numpy()
for name, (metadata, predictions, run_path, error) in spend_runs.items():
    if rank_results is None or rank_results.empty:
        continue
    rows = rank_results["Model"].eq(name)
    if error or metadata is None or predictions is None:
        if rows.any():
            rank_results = rank_results.loc[~rows].reset_index(drop=True)
            rank_result_warnings.append(f"{name} chưa có kết quả hợp lệ nên đã được loại khỏi so sánh.")
    elif rows.any():
        metrics, _ = read_csv_report(run_path / "ranking_metrics.csv", MODEL_RESULT_COLUMNS)
        rank_results.loc[rows, list(MODEL_RESULT_COLUMNS)] = metrics[list(MODEL_RESULT_COLUMNS)].to_numpy()
completed_results = available_model_results(rank_results)
comparison_results, excluded_models, comparison_warning = comparable_model_results(rank_results)

if customers is not None and rank_predictions is not None:
    feature_frame = customers.copy()
    feature_frame["CustomerID"] = feature_frame["CustomerID"].astype(str)
    predictions_for_join = rank_predictions[["CustomerID", "CustomerRank_predicted", "ClusterID"]].copy()
    customers_for_view = feature_frame.merge(
        predictions_for_join, on="CustomerID", how="left", validate="one_to_one"
    )
else:
    customers_for_view = customers.copy() if customers is not None else None
    if customers_for_view is not None:
        customers_for_view["CustomerRank_predicted"] = pd.NA
        customers_for_view["ClusterID"] = pd.NA


def rank_name(value):
    return RANK_DISPLAY_NAMES.get(value, "Chưa có kết quả dự đoán")


def model_display_name(value):
    return MODEL_DISPLAY_NAMES.get(value, value)


def model_status_rows():
    saved = {}
    if rank_results is not None and not rank_results.empty:
        saved = {row["Model"]: row for _, row in rank_results.iterrows()}
    rows = []
    run_errors = {
        "K-Means": rank_run_error, "Logistic Regression": logreg_run_error,
        "Decision Tree": dt_run_error,
        "Random Forest": rf_run_error, "Gradient Boosting": gb_run_error,
        "KNN": knn_run_error, "SVC": svc_run_error,
        **{name: run[3] for name, run in spend_runs.items()},
    }
    for model in MODEL_CATALOG:
        result = saved.get(model["name"])
        if result is None:
            if run_errors.get(model["name"]):
                status = "Đã chạy nhưng chưa có kết quả hợp lệ"
            else:
                status = "Đã triển khai, chưa có kết quả" if model["implemented"] else "Chưa triển khai"
        elif str(result["Status"]).lower() == "completed":
            status = "Đã đánh giá"
        else:
            status = "Đã chạy nhưng chưa có kết quả hợp lệ"
        rows.append(
            {
                "Mô hình": model_display_name(model["name"]),
                "Loại mô hình": MODEL_TYPE_NAMES.get(model["type"], model["type"]),
                "Trạng thái": status,
            }
        )
    return pd.DataFrame(rows)


def render_metric_cards(row):
    columns = st.columns(5)
    short_labels = tuple(label for _, label in METRICS)
    for column, (key, label), short_label in zip(columns, METRICS, short_labels):
        value = None if row is None else row.get(key)
        if value is None or not np.isfinite(float(value)):
            column.metric(short_label, "N/A", help=label)
        else:
            column.metric(short_label, f"{float(value):.3f}", help=label)


def model_run_context(model_name):
    """Return the already validated metadata, test predictions, and run error."""
    contexts = {
        "K-Means": (rank_metadata, rank_predictions, rank_run_error),
        "Logistic Regression": (logreg_metadata, logreg_predictions, logreg_run_error),
        "Decision Tree": (dt_metadata, dt_predictions, dt_run_error),
        "Random Forest": (rf_metadata, rf_predictions, rf_run_error),
        "Gradient Boosting": (gb_metadata, gb_predictions, gb_run_error),
        "KNN": (knn_metadata, knn_predictions, knn_run_error),
        "SVC": (svc_metadata, svc_predictions, svc_run_error),
        "Linear Regression": (lr_metadata, lr_predictions, None),
    }
    if model_name in spend_runs:
        metadata, predictions, _, error = spend_runs[model_name]
        return metadata, predictions, error
    return contexts.get(model_name, (None, None, None))


def render_model_data_summary(metadata, predictions):
    """Show the shared train/test and input-schema contract for every model."""
    st.subheader("Thông tin dữ liệu")
    train_count = metadata.get("n_train_customers") if metadata else None
    test_count = metadata.get("n_test_customers") if metadata else None
    if test_count is None and predictions is not None:
        test_count = len(predictions)
    evaluation_set_id = (
        metadata.get("Evaluation_Set_ID", metadata.get("evaluation_set_id", "N/A"))
        if metadata else "N/A"
    )
    first, second, third = st.columns([1, 1, 1.5], gap="medium")
    first.metric("Mẫu huấn luyện", f"{int(train_count):,}" if train_count is not None else "N/A")
    second.metric("Mẫu kiểm tra", f"{int(test_count):,}" if test_count is not None else "N/A")
    third.metric("Mã tập đánh giá", str(evaluation_set_id or "N/A"))
    render_method_note("Đặc trưng đầu vào dùng chung: " + " · ".join(FEATURE_COLUMNS) + ".")
    if metadata is None:
        st.caption("Chưa có metadata hợp lệ; số mẫu và thông tin tập đánh giá được hiển thị là N/A.")


def render_model_common_evaluation(model_name, predictions, run_error):
    """Render the five shared rank metrics before model-specific diagnostics."""
    st.subheader("Đánh giá mô hình")
    metrics, error = (None, run_error) if run_error else compute_common_metrics_from_predictions(predictions)
    render_metric_cards(metrics)
    if metrics is not None:
        st.caption("Năm chỉ số được tính từ nhãn thực tế và dự đoán đã lưu trên cùng tập kiểm tra.")
    elif run_error:
        st.warning(
            f"Chưa thể hiển thị kết quả {model_name} vì dữ liệu lần chạy không đầy đủ hoặc không hợp lệ. "
            f"Chi tiết: {run_error}"
        )
    else:
        reason = error or "Bảng dự đoán tập kiểm tra chưa sẵn sàng."
        st.info(f"Chưa có kết quả đánh giá {model_name}; {reason} Các chỉ số đang là N/A.")


def render_spend_regression_metrics(predictions, thresholds):
    """Render the shared four spend metrics for all regression model pages."""
    st.subheader("Chỉ số chuyên biệt: dự đoán chi tiêu")
    metrics = None
    error = None
    if predictions is None or not {"Spend_true", "Spend_predicted"}.issubset(predictions.columns):
        error = "Run thiếu chi tiêu thực tế hoặc dự đoán."
    elif thresholds is None:
        error = "Run thiếu ngưỡng phân hạng đã lưu cùng mô hình."
    else:
        try:
            metrics = evaluate_spend_regression(
                predictions["Spend_true"], predictions["Spend_predicted"], thresholds
            )
        except (TypeError, ValueError, KeyError) as exc:
            error = f"Không thể tính chỉ số hồi quy: {exc}"

    definitions = (
        ("MAE", "Sai số tuyệt đối TB (MAE)", True),
        ("RMSE", "Sai số toàn phương (RMSE)", True),
        ("Median_AE", "Sai số trung vị (Median AE)", True),
        ("R2", "Hệ số xác định (R²)", False),
    )
    columns = st.columns(4)
    for column, (key, label, currency) in zip(columns, definitions):
        value = None if metrics is None else metrics.get(key)
        formatted = "N/A" if value is None else (f"£{float(value):,.2f}" if currency else f"{float(value):.3f}")
        column.metric(label, formatted)
    if error:
        st.caption("N/A — " + error)
    elif metrics:
        for note in metrics.get("Metric_Notes", {}).values():
            st.caption(note)


def compute_common_metrics_from_predictions(predictions: pd.DataFrame | None):
    """Compute the 5 standardized rank metrics directly from test predictions."""
    if predictions is None or predictions.empty:
        return None, "Chưa có dữ liệu dự đoán trên tập kiểm tra để tính 5 chỉ số đánh giá chung."
    rank_columns = {"CustomerRank_true", "CustomerRank_predicted"}
    if not rank_columns.issubset(predictions.columns):
        return None, "Bảng dự đoán thiếu cột nhãn hạng thực tế hoặc dự đoán (CustomerRank_true / CustomerRank_predicted)."
    rank_true = predictions["CustomerRank_true"].astype("string").str.strip()
    rank_pred = predictions["CustomerRank_predicted"].astype("string").str.strip()
    if not (
        rank_true.notna().all()
        and rank_pred.notna().all()
        and rank_true.isin(RANK_ORDER).all()
        and rank_pred.isin(RANK_ORDER).all()
    ):
        return None, "Bảng dự đoán chứa nhãn hạng không hợp lệ hoặc bị thiếu."
    return evaluate_classification(rank_true.to_numpy(), rank_pred.to_numpy()), None


def render_rank_distribution_and_predictions(
    predictions: pd.DataFrame,
    *,
    extra_view_cols: dict[str, str] | None = None,
):
    """Render standardized actual vs predicted rank chart and customer details expander."""
    counts = []
    for rank in RANK_ORDER:
        counts.append(
            {
                "Hạng khách hàng": RANK_DISPLAY_NAMES[rank],
                "Thực tế": int(predictions["CustomerRank_true"].eq(rank).sum()),
                "Dự đoán": int(predictions["CustomerRank_predicted"].eq(rank).sum()),
            }
        )
    distribution = pd.DataFrame(counts)
    st.subheader("Phân bố và dự đoán")
    st.caption("Số khách hàng theo từng hạng trên tập kiểm tra.")
    render_bar_chart(
        distribution,
        x_col="Hạng khách hàng",
        y_cols=["Thực tế", "Dự đoán"],
        colors=["#98E3FF", "#4255FF"],
        height=320,
        y_title="Số khách hàng",
        value_format=",.0f",
        label_max_chars=18,
    )
    with st.expander("Bảng phân bố và dự đoán từng khách hàng"):
        st.dataframe(style_data_table(distribution), width="stretch", hide_index=True)
        base_cols = ["CustomerID", "CustomerRank_true", "CustomerRank_predicted"]
        view_cols = base_cols + [col for col in (extra_view_cols or {}) if col in predictions.columns]
        rename_map = {
            "CustomerID": "Mã khách hàng",
            "CustomerRank_true": "Hạng thực tế",
            "CustomerRank_predicted": "Hạng dự đoán",
            **(extra_view_cols or {}),
        }
        prediction_view = predictions[view_cols].rename(columns=rename_map).copy()
        prediction_view["Hạng thực tế"] = prediction_view["Hạng thực tế"].map(rank_name)
        prediction_view["Hạng dự đoán"] = prediction_view["Hạng dự đoán"].map(rank_name)
        if extra_view_cols:
            for col, new_name in extra_view_cols.items():
                if new_name in prediction_view.columns and "Mã cụm" in new_name:
                    prediction_view[new_name] = prediction_view[new_name].map(
                        lambda v: f"Cụm {int(v)}" if pd.notna(v) else "Chưa có kết quả"
                    )
                elif new_name in prediction_view.columns and "£" in new_name:
                    prediction_view[new_name] = prediction_view[new_name].map(
                        lambda v: f"£{float(v):,.2f}" if pd.notna(v) else ""
                    )
        st.dataframe(style_data_table(prediction_view), width="stretch", hide_index=True, height=360)
    st.caption("Kết quả phản ánh một lần chia tập kiểm tra; chưa phải đánh giá qua nhiều giai đoạn.")


def render_kmeans_model():
    if rank_metadata is None:
        st.info("Chưa có thông tin cụm từ lần đánh giá hiện hành.")
        return

    diagnostics = rank_metadata.get("train_only_clustering_diagnostics", {})
    silhouette = diagnostics.get("silhouette_score")
    inertia = diagnostics.get("inertia")
    profiles = pd.DataFrame(rank_metadata.get("cluster_profiles_train", []))
    st.subheader("Chỉ số chuyên biệt: phân cụm")
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Số cụm được tạo", str(len(profiles)))
    kpi2.metric(
        "Độ tách biệt của cụm (Silhouette Score)",
        f"{float(silhouette):.3f}" if silhouette is not None else "N/A",
    )
    kpi3.metric(
        "Tổng bình phương khoảng cách trong cụm (Inertia)",
        f"{float(inertia):,.2f}" if inertia is not None else "N/A",
    )
    st.caption("Hai chỉ số cụm được tính trên tập huấn luyện; chúng không đo độ chính xác của hạng khách hàng.")

    mapping = rank_metadata.get("cluster_to_rank", {})
    if mapping and not profiles.empty:
        profiles["Hạng được gán"] = profiles["ClusterID"].map(
            lambda cluster_id: mapping.get(str(int(cluster_id)), mapping.get(int(cluster_id)))
        )
        profiles["Hạng được gán"] = profiles["Hạng được gán"].map(rank_name)
        profile_columns = {
            "ClusterID": "Mã cụm",
            "n_train": "Số khách hàng trong tập huấn luyện",
            "BusinessValueScore": "Điểm đặc trưng",
            "Monetary_median": "Tổng tiền mua hàng trung vị (£)",
            "Frequency_median": "Số hóa đơn trung vị",
            "Recency_median": "Số ngày từ lần mua gần nhất trung vị",
        }
        profile_view = profiles.rename(columns=profile_columns)
        st.subheader("Đặc điểm cụm và hạng được gán")
        st.dataframe(style_data_table(profile_view), width="stretch", hide_index=True)
        st.caption(
            "Điểm đặc trưng kết hợp thứ hạng tương đối của tổng tiền, số hóa đơn và số ngày từ lần mua gần nhất "
            "trong tập huấn luyện; mua gần đây hơn được xem là tích cực hơn."
        )

        st.subheader("Điểm đặc trưng theo từng cụm (Business Value Score)")
        score_df = profile_view[["Hạng được gán", "Điểm đặc trưng"]].sort_values("Điểm đặc trưng")
        render_bar_chart(
            score_df,
            x_col="Hạng được gán",
            y_cols="Điểm đặc trưng",
            colors="#4255FF",
            height=320,
            y_title="Điểm đặc trưng",
            value_format=".3f",
            label_max_chars=18,
        )

    rank_distribution = []
    for split_key, split_label in (("train", "Huấn luyện"), ("test", "Kiểm tra")):
        for rank in RANK_ORDER:
            values = rank_metadata.get(f"{split_key}_rank_distribution", {}).get(rank, {})
            rank_distribution.append(
                {
                    "Tập dữ liệu": split_label,
                    "Hạng khách hàng": RANK_DISPLAY_NAMES[rank],
                    "Số khách hàng": values.get("count", 0),
                    "Tỷ lệ (%)": values.get("percent", 0.0),
                }
            )
    if rank_distribution:
        with st.expander("Phân bố hạng thực tế trong hai tập dữ liệu"):
            st.dataframe(style_data_table(pd.DataFrame(rank_distribution)), width="stretch", hide_index=True)

    if rank_predictions is not None and not rank_predictions.empty:
        render_rank_distribution_and_predictions(
            rank_predictions,
            extra_view_cols={"ClusterID": "Mã cụm"},
        )

        test_features = (
            customers_for_view.dropna(subset=["ClusterID"]).copy()
            if customers_for_view is not None
            else pd.DataFrame()
        )
        if not test_features.empty:
            chart_data = test_features[["Frequency", "Monetary", "ClusterID"]].copy()
            chart_data = chart_data.rename(columns={"Frequency": "Số hóa đơn", "Monetary": "Tổng tiền mua hàng (£)"})
            chart_data["Mã cụm"] = chart_data.pop("ClusterID").astype(int).map(lambda value: f"Cụm {value}")
            st.subheader("Phân bố khách theo số hóa đơn và tổng tiền mua hàng")
            render_scatter_chart(
                chart_data,
                x_col="Số hóa đơn",
                y_col="Tổng tiền mua hàng (£)",
                color_col="Mã cụm",
                height=340,
            )


def render_tree_classification_model(
    model_name: str,
    metadata: dict | None,
    predictions: pd.DataFrame | None,
):
    """Render analysis shared by the direct rank classifiers."""
    if metadata is None or predictions is None:
        return

    parameters = metadata.get("model_parameters")
    if isinstance(parameters, dict) and parameters:
        st.caption("Tham số mô hình: " + ", ".join(f"{key} = {value}" for key, value in parameters.items()))

    importances = validated_feature_importances(metadata, model_name)
    if importances is not None:
        importances = importances.copy()
        importances["Đặc trưng lịch sử"] = importances["Feature"].map(FEATURE_NAMES)
        importance_df = importances[["Đặc trưng lịch sử", "Importance"]].rename(
            columns={"Importance": "Mức độ đóng góp"}
        ).sort_values("Mức độ đóng góp")
        st.subheader("Mức độ đóng góp của các đặc trưng")
        render_bar_chart(
            importance_df,
            x_col="Đặc trưng lịch sử",
            y_cols="Mức độ đóng góp",
            colors="#4255FF",
            height=360,
            y_title="Mức độ đóng góp",
            value_format=".3f",
            label_max_chars=14,
            label_limit=130,
        )

    render_rank_distribution_and_predictions(predictions)


def render_logistic_regression_model():
    render_tree_classification_model(
        model_name="Logistic Regression",
        metadata=logreg_metadata,
        predictions=logreg_predictions,
    )


def render_decision_tree_model():
    render_tree_classification_model(
        model_name="Decision Tree",
        metadata=dt_metadata,
        predictions=dt_predictions,
    )


def render_random_forest_model():
    render_tree_classification_model(
        model_name="Random Forest",
        metadata=rf_metadata,
        predictions=rf_predictions,
    )


def render_gradient_boosting_model():
    render_tree_classification_model(
        model_name="Gradient Boosting",
        metadata=gb_metadata, predictions=gb_predictions,
    )
    if gb_predictions is not None and not gb_predictions.empty and not gb_run_error:
        matrix = confusion_matrix(
            gb_predictions["CustomerRank_true"], gb_predictions["CustomerRank_predicted"], labels=list(RANK_ORDER)
        )
        matrix_view = pd.DataFrame(
            matrix, index=[RANK_DISPLAY_NAMES[rank] for rank in RANK_ORDER],
            columns=[RANK_DISPLAY_NAMES[rank] for rank in RANK_ORDER],
        )
        matrix_view.index.name = "Hạng thực tế"
        matrix_view.columns.name = "Hạng dự đoán"
        with st.expander("Ma trận nhầm lẫn giữa các hạng"):
            st.caption("Hàng là hạng thực tế, cột là hạng dự đoán; mỗi ô là số khách hàng.")
            st.dataframe(style_data_table(matrix_view), width="stretch")


def render_knn_model():
    render_tree_classification_model(
        model_name="KNN",
        metadata=knn_metadata,
        predictions=knn_predictions,
    )


def render_svc_model():
    render_tree_classification_model(
        model_name="SVC",
        metadata=svc_metadata,
        predictions=svc_predictions,
    )


def load_latest_linear_regression_run():
    """Load latest Linear Regression run metadata and test predictions."""
    if not RUNS_DIR.is_dir():
        return None, None
    candidates = sorted(
        RUNS_DIR.glob("*/run_metadata.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for meta_path in candidates:
        try:
            with meta_path.open("r", encoding="utf-8") as stream:
                metadata = json.load(stream)
            if metadata.get("model") == "Linear Regression":
                pred_path = meta_path.parent / "test_predictions.csv"
                preds = pd.read_csv(pred_path) if pred_path.is_file() else None
                return metadata, preds
        except Exception:
            continue
    return None, None


def render_linear_regression_model():
    thresholds = lr_metadata.get("rank_thresholds") if lr_metadata else None
    render_spend_regression_metrics(lr_predictions, thresholds)
    if lr_metadata is None:
        return
    if thresholds:
        q50 = float(thresholds.get("q50", 0))
        q85 = float(thresholds.get("q85", 0))
        st.caption(
            f"Tham số mô hình: fit_intercept = True. Ngưỡng phân hạng train-only: "
            f"P50 (Silver -> Gold) = £{q50:,.2f}, P85 (Gold -> Diamond) = £{q85:,.2f}"
        )

    coefs = pd.DataFrame(lr_metadata.get("coefficients", []))
    if not coefs.empty and {"Feature", "Coefficient"}.issubset(coefs.columns):
        st.subheader("Trọng số ảnh hưởng của các đặc trưng (Feature Coefficients)")
        st.write("Dấu của hệ số mô tả mối liên hệ trong mô hình đã chuẩn hóa; không chứng minh quan hệ nhân quả.")
        coef_sorted = coefs.sort_values("Coefficient", ascending=True).copy()
        coef_sorted["Đặc trưng"] = coef_sorted["Feature"].map(lambda f: FEATURE_NAMES.get(f, f))
        coef_df = coef_sorted[["Đặc trưng", "Coefficient"]].rename(columns={"Coefficient": "Hệ số (Beta)"})
        render_bar_chart(
            coef_df,
            x_col="Đặc trưng",
            y_cols="Hệ số (Beta)",
            colors="#4255FF",
            height=360,
            y_title="Hệ số (Beta)",
            value_format=",.2f",
            label_max_chars=14,
            label_limit=130,
        )
        with st.expander("Xem bảng trọng số hệ số hồi quy"):
            coef_display = coefs.copy()
            coef_display["Tên đặc trưng"] = coef_display["Feature"].map(lambda f: FEATURE_NAMES.get(f, f))
            coef_display["Hệ số (Beta)"] = coef_display["Coefficient"].map(lambda v: f"{v:,.2f}")
            st.dataframe(style_data_table(coef_display[["Tên đặc trưng", "Feature", "Hệ số (Beta)"]]), width="stretch", hide_index=True)

    if lr_predictions is not None and not lr_predictions.empty and {"CustomerRank_true", "CustomerRank_predicted"}.issubset(lr_predictions.columns):
        extra_cols = {}
        if "Spend_true" in lr_predictions.columns:
            extra_cols["Spend_true"] = "Chi tiêu thực tế (£)"
        if "Spend_predicted" in lr_predictions.columns:
            extra_cols["Spend_predicted"] = "Chi tiêu dự đoán (£)"
        render_rank_distribution_and_predictions(lr_predictions, extra_view_cols=extra_cols)


def render_spend_regression_model(model_name):
    """Render regression-specific metrics and feature analysis."""
    metadata, predictions, _, error = spend_runs[model_name]
    thresholds = metadata.get("rank_thresholds") if metadata else None
    render_spend_regression_metrics(None if error else predictions, None if error else thresholds)
    if error:
        st.warning(f"Chưa thể hiển thị kết quả {model_name} vì dữ liệu lần chạy không đầy đủ hoặc không hợp lệ.")
        return
    if metadata is None or predictions is None:
        st.info(f"Chưa có kết quả đánh giá {model_name} nên chưa thể tính 5 chỉ số đánh giá chung.")
        return
    thresholds = metadata["rank_thresholds"]
    parameters = metadata.get("model_parameters", {})
    st.caption(
        "Tham số mô hình: " + ", ".join(f"{key} = {value}" for key, value in parameters.items())
        + f" | Ngưỡng phân hạng chi tiêu: P50 = £{thresholds['q50']:,.2f}, P85 = £{thresholds['q85']:,.2f}"
    )
    if model_name == "Ridge Regression":
        records = metadata.get("coefficients")
        coefs = pd.DataFrame(records) if isinstance(records, list) else pd.DataFrame()
        valid = not coefs.empty and {"Feature", "Coefficient"}.issubset(coefs.columns)
        if valid:
            coefs["Coefficient"] = pd.to_numeric(coefs["Coefficient"], errors="coerce")
            valid = (set(coefs["Feature"]) == set(FEATURE_REPORT_COLUMNS) - {"CustomerID"}
                     and len(coefs) == 6 and coefs["Feature"].is_unique
                     and np.isfinite(coefs["Coefficient"].to_numpy()).all())
        if valid:
            st.subheader("Trọng số ảnh hưởng của các đặc trưng (Feature Coefficients)")
            st.write("Hệ số ứng với đặc trưng đã chuẩn hóa. Dấu của hệ số mô tả mối liên hệ trong mô hình, không chứng minh quan hệ nhân quả.")
            ridge_sorted = coefs.sort_values("Coefficient").copy()
            ridge_sorted["Đặc trưng"] = ridge_sorted["Feature"].map(lambda f: FEATURE_NAMES.get(f, f))
            ridge_df = ridge_sorted[["Đặc trưng", "Coefficient"]].rename(columns={"Coefficient": "Hệ số (Beta)"})
            render_bar_chart(
                ridge_df,
                x_col="Đặc trưng",
                y_cols="Hệ số (Beta)",
                colors="#4255FF",
                height=360,
                y_title="Hệ số (Beta)",
                value_format=",.2f",
                label_max_chars=14,
                label_limit=130,
            )
            with st.expander("Xem bảng trọng số hệ số hồi quy"):
                coefs["Tên đặc trưng"] = coefs["Feature"].map(FEATURE_NAMES)
                coefs["Hệ số (Beta)"] = coefs["Coefficient"].map(lambda value: f"{value:,.2f}")
                st.dataframe(style_data_table(coefs[["Tên đặc trưng", "Feature", "Hệ số (Beta)"]]), width="stretch", hide_index=True)
        else:
            st.info("Chưa có bảng hệ số hồi quy hợp lệ.")
    else:
        importances = validated_feature_importances(metadata, model_name)
        if importances is not None:
            st.subheader("Mức độ đóng góp của các đặc trưng")
            importances = importances.copy()
            importances["Đặc trưng lịch sử"] = importances["Feature"].map(FEATURE_NAMES)
            rfr_df = importances[["Đặc trưng lịch sử", "Importance"]].rename(
                columns={"Importance": "Mức độ đóng góp"}
            ).sort_values("Mức độ đóng góp")
            render_bar_chart(
                rfr_df,
                x_col="Đặc trưng lịch sử",
                y_cols="Mức độ đóng góp",
                colors="#4255FF",
                height=360,
                y_title="Mức độ đóng góp",
                value_format=".3f",
                label_max_chars=14,
                label_limit=130,
            )
        else:
            st.info("Chưa có dữ liệu hợp lệ về mức độ đóng góp của đặc trưng.")
    render_rank_distribution_and_predictions(predictions, extra_view_cols={
        "Spend_true": "Chi tiêu thực tế (£)", "Spend_predicted": "Chi tiêu dự đoán (£)",
    })


lr_metadata, lr_predictions = load_latest_linear_regression_run()
comparison_results, contract_excluded = comparable_run_results(comparison_results, {
    "K-Means": (rank_metadata, rank_predictions),
    "Logistic Regression": (logreg_metadata, logreg_predictions),
    "Decision Tree": (dt_metadata, dt_predictions),
    "Random Forest": (rf_metadata, rf_predictions),
    "Gradient Boosting": (gb_metadata, gb_predictions),
    "KNN": (knn_metadata, knn_predictions),
    "SVC": (svc_metadata, svc_predictions),
    "Linear Regression": (lr_metadata, lr_predictions),
    **{name: (run[0], run[1]) for name, run in spend_runs.items()},
})
if contract_excluded:
    rank_result_warnings.append(
        "Không đưa vào so sánh các kết quả thiếu dữ liệu đối chiếu hoặc khác kỳ quan sát, "
        "ngưỡng phân hạng hay nhãn kiểm tra: " + ", ".join(map(model_display_name, contract_excluded)) + "."
    )


def render_training_workspace(workspace="preloaded"):
    """Keep existing training dispatch inside the active ranking workspace."""
    from src.dashboard_training import render_training_source

    with st.container(border=True, key=f"{workspace}_training_panel"):
        st.subheader("Huấn luyện mô hình")
        if workspace == "new":
            st.caption(
                "Dành cho CSV chứa lịch sử giao dịch thô, gồm nhiều hóa đơn; dùng để huấn luyện lại mô hình."
            )
        with st.container(key=f"{workspace}_model_selector"):
            selector_col, description_col = st.columns([1.25, 1.5], gap="large", vertical_alignment="center")
            with selector_col:
                selected_train_name = render_model_selector(
                    MODEL_NAMES, MODEL_SELECTOR_DISPLAY_NAMES, MODEL_TYPE_LABELS,
                    label="Chọn mô hình",
                    key="ui_page_model" if workspace == "preloaded" else "prediction_model",
                )
            with description_col:
                st.caption(MODEL_LESSONS[selected_train_name]["purpose"])
            st.subheader(model_display_name(selected_train_name))
        selected_train_info = next(item for item in MODEL_CATALOG if item["name"] == selected_train_name)
        train_test_size = 0.2
        train_clusters = 4
        train_logreg_c = 1.0
        train_logreg_max_iter = 1000
        train_logreg_solver = "lbfgs"
        train_logreg_class_weight = None
        train_knn_neighbors = 5
        train_svc_c = 1.0
        train_svc_kernel = "rbf"
        spend_parameters = {}
        spend_random_state = 42
        if not selected_train_info["implemented"]:
            st.info(f"Mô hình {model_display_name(selected_train_name)} chưa được triển khai.")
        else:
            split_column, parameters_column = st.columns([1, 1], gap="large")
            with split_column:
                st.markdown("#### Tập đánh giá")
                train_test_size = st.slider("Tỷ lệ tập kiểm tra (Test size)", 0.1, 0.4, 0.2, step=0.05, key=f"{workspace}_train_test_size")
            with parameters_column, st.container(key=f"{workspace}_model_parameters"):
                st.markdown("#### Tham số mô hình")
                if selected_train_name == "K-Means":
                    train_clusters = st.number_input("Số cụm K-Means", min_value=4, max_value=10, value=4, step=1, key=f"{workspace}_train_clusters")
                elif selected_train_name == "Logistic Regression":
                    train_logreg_c = st.number_input("Tham số điều chuẩn (C)", min_value=0.01, max_value=100.0, value=1.0, step=0.5, key=f"{workspace}_train_logreg_c")
                    train_logreg_max_iter = st.number_input("Số vòng lặp tối đa (max_iter)", min_value=100, max_value=10000, value=1000, step=100, key=f"{workspace}_train_logreg_max_iter")
                    train_logreg_solver = st.selectbox("Thuật toán tối ưu (solver)", ["lbfgs", "liblinear", "newton-cg", "sag", "saga"], index=0, key=f"{workspace}_train_logreg_solver")
                    class_weight_choice = st.selectbox("Trọng số lớp (class_weight)", ["Không dùng (None)", "Cân bằng (balanced)"], index=0, key=f"{workspace}_train_logreg_class_weight")
                    train_logreg_class_weight = "balanced" if class_weight_choice == "Cân bằng (balanced)" else None
                elif selected_train_name == "KNN":
                    train_knn_neighbors = st.number_input("Số láng giềng gần nhất (K)", min_value=1, max_value=50, value=5, step=1, key=f"{workspace}_train_knn_neighbors")
                elif selected_train_name == "SVC":
                    train_svc_c = st.number_input("Tham số điều chuẩn (C)", min_value=0.01, max_value=100.0, value=1.0, step=0.5, key=f"{workspace}_train_svc_c")
                    train_svc_kernel = st.selectbox("Hàm nhân (Kernel)", ["rbf", "linear", "poly", "sigmoid"], index=0, key=f"{workspace}_train_svc_kernel")
                elif selected_train_name == "Ridge Regression":
                    spend_parameters["alpha"] = st.number_input("Mức điều chuẩn Ridge (alpha)", min_value=0.0, value=1.0, step=0.1, key=f"{workspace}_train_ridge_alpha")
                elif selected_train_name == "Random Forest Regressor":
                    spend_parameters["n_estimators"] = st.number_input("Số cây hồi quy", min_value=1, max_value=1000, value=100, key=f"{workspace}_train_rfr_estimators")
                    depth = st.number_input("Độ sâu tối đa (0: không giới hạn)", min_value=0, max_value=100, value=10, key=f"{workspace}_train_rfr_depth")
                    spend_parameters["max_depth"] = int(depth) or None
                    spend_parameters["min_samples_split"] = st.number_input("Số mẫu tối thiểu để chia nhánh", min_value=2, value=2, key=f"{workspace}_train_rfr_split")
                    spend_parameters["min_samples_leaf"] = st.number_input("Số mẫu tối thiểu ở lá", min_value=1, value=2, key=f"{workspace}_train_rfr_leaf")
                    spend_random_state = st.number_input("Hạt giống ngẫu nhiên (random_state)", min_value=0, max_value=2147483647, value=42, key=f"{workspace}_train_rfr_seed")
                else:
                    st.caption("Sử dụng tham số mặc định của pipeline hiện hành; random_state = 42.")

        training_source = None
        training_error = None
        if workspace == "new":
            training_source, training_error = render_training_source(
                float(train_test_size), selected_train_name,
                int(train_clusters), int(train_knn_neighbors), int(spend_random_state),
            )
        else:
            st.caption("Nguồn huấn luyện: dữ liệu giao dịch Online Retail được nạp sẵn.")
            if not (DATA_ROOT / "raw" / "Online Retail.xlsx").is_file():
                training_error = "Chưa có tệp Online Retail.xlsx trong data/raw để huấn luyện."
                st.info(training_error)
        last_training = st.session_state.get(f"{workspace}_last_training_result")
        if last_training and last_training["model"] == selected_train_name:
            st.success(f"Đã huấn luyện · {model_display_name(selected_train_name)} · {last_training['folder']}")
        else:
            st.caption("Trạng thái: chưa có lần huấn luyện mới cho mô hình này trong phiên.")
        _, action_column, _ = st.columns([1, 1, 1], gap="small")
        with action_column, st.container(key=f"{workspace}_train_action"):
            start_training = st.button(
                "Bắt đầu huấn luyện", key=f"{workspace}_train_button", type="primary",
                disabled=not selected_train_info["implemented"] or training_error is not None,
            )
        if start_training:
            if not selected_train_info["implemented"]:
                st.warning(f"Mô hình {model_display_name(selected_train_name)} chưa được triển khai.")
            else:
                from src.data_loader import load_data
                from src.train import run_training, save_experiment
                import datetime

                raw_data_file = DATA_ROOT / "raw" / "Online Retail.xlsx"
                if workspace == "preloaded" and not raw_data_file.is_file():
                    st.error("Không tìm thấy file data/raw/Online Retail.xlsx. Vui lòng đặt file vào thư mục data/raw/")
                else:
                    with st.spinner("Đang đọc dữ liệu và huấn luyện mô hình... Vui lòng đợi trong giây lát."):
                        try:
                            transactions = training_source if workspace == "new" else load_data(raw_data_file)
                            model_key = MODEL_KEY_BY_NAME[selected_train_name]
                            timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                            run_root = OUTPUTS_ROOT / "new_customer_runs" if workspace == "new" else RUNS_DIR
                            out_dir = run_root / f"rank-{model_key}-{timestamp}"

                            if model_key in {"ridge_regression", "random_forest_regressor"}:
                                train_result = run_training(
                                    transactions, model_name=model_key, test_size=float(train_test_size),
                                    random_state=int(spend_random_state), model_params=spend_parameters,
                                )
                                save_experiment(train_result, out_dir)
                            elif model_key == "logistic_regression":
                                from src.models.train_logistic_regression import (
                                    run_training as run_logistic_regression_training,
                                    save_experiment as save_logistic_regression_experiment,
                                )

                                train_result = run_logistic_regression_training(
                                    transactions,
                                    test_size=float(train_test_size),
                                    random_state=42,
                                    C=float(train_logreg_c),
                                    max_iter=int(train_logreg_max_iter),
                                    solver=str(train_logreg_solver),
                                    class_weight=train_logreg_class_weight,
                                )
                                save_logistic_regression_experiment(train_result, out_dir)
                            elif model_key == "decision_tree":
                                from src.train_decision_tree import (
                                    run_training as run_decision_tree_training,
                                    save_experiment as save_decision_tree_experiment,
                                )

                                train_result = run_decision_tree_training(
                                    transactions,
                                    test_size=float(train_test_size),
                                    random_state=42,
                                )
                                save_decision_tree_experiment(train_result, out_dir)
                            elif model_key == "random_forest":
                                from src.train_random_forest import (
                                    run_training as run_random_forest_training,
                                    save_experiment as save_random_forest_experiment,
                                )

                                train_result = run_random_forest_training(
                                    transactions,
                                    test_size=float(train_test_size),
                                    random_state=42,
                                )
                                save_random_forest_experiment(train_result, out_dir)
                            elif model_key == "gradient_boosting":
                                from src.train_gradient_boosting import (
                                    run_training as run_gradient_boosting_training,
                                    save_experiment as save_gradient_boosting_experiment,
                                )

                                train_result = run_gradient_boosting_training(
                                    transactions, test_size=float(train_test_size), random_state=42,
                                )
                                save_gradient_boosting_experiment(train_result, out_dir)
                            elif model_key == "knn":
                                from src.models.train_knn import (
                                    run_training as run_knn_training,
                                    save_experiment as save_knn_experiment,
                                )

                                train_result = run_knn_training(
                                    transactions,
                                    test_size=float(train_test_size),
                                    random_state=42,
                                    n_neighbors=int(train_knn_neighbors),
                                )
                                save_knn_experiment(train_result, out_dir)
                            elif model_key == "svc":
                                from src.models.train_svc import (
                                    run_training as run_svc_training,
                                    save_experiment as save_svc_experiment,
                                )

                                train_result = run_svc_training(
                                    transactions,
                                    test_size=float(train_test_size),
                                    random_state=42,
                                    C=float(train_svc_c),
                                    kernel=str(train_svc_kernel),
                                )
                                save_svc_experiment(train_result, out_dir)
                            else:
                                train_result = run_training(
                                    transactions,
                                    model_name=model_key,
                                    n_clusters=int(train_clusters),
                                    test_size=float(train_test_size),
                                    random_state=42,
                                )
                                save_experiment(train_result, out_dir)
                            st.session_state[f"{workspace}_last_training_result"] = {
                                "model": selected_train_name,
                                "folder": out_dir.name,
                            }
                            st.success(f"Huấn luyện thành công! Kết quả lưu tại: {out_dir.name}")
                            load_report.clear()
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Lỗi khi huấn luyện: {exc}")

    return selected_train_name


page = render_top_navigation()
ranking_source = None
if page == "Phân hạng khách hàng":
    ranking_source = st.session_state.get("ranking_source", RANKING_SOURCES[0])
    if ranking_source not in RANKING_SOURCES:
        ranking_source = RANKING_SOURCES[0]
        st.session_state["ranking_source"] = ranking_source
    render_page_header(
        "Phân hạng khách hàng",
        f"{ranking_source} — cấu hình mô hình và xem kết quả phân hạng.",
    )


if page == "Phân hạng khách hàng" and ranking_source == "Phân hạng từ dữ liệu mới":
    from src.prediction_dashboard import render_prediction_page

    render_prediction_page(
        RUNS_DIR, MODEL_DISPLAY_NAMES, FEATURE_NAMES, render_metric_cards,
        render_training=lambda: render_training_workspace("new"),
        new_runs_dir=OUTPUTS_ROOT / "new_customer_runs",
    )

elif page == "Tổng quan":
    render_page_header(
        "Tổng quan",
        "Theo dõi quy trình phân hạng, các nhóm khách hàng và kết quả đánh giá trên tập kiểm tra.",
    )
    if customers is None:
        st.warning("Chưa có dữ liệu đặc trưng khách hàng để hiển thị.")
    else:
        total_customers = len(customers)
        total_historical_spend = float(customers["Monetary"].sum())
        model_status = "Đã đánh giá" if "K-Means" in completed_results else "Chưa có kết quả đánh giá"
        first, second, third, fourth = st.columns([1, 1, 1.2, 1], gap="medium")
        first.metric("Khách hàng có dữ liệu", f"{total_customers:,}")
        second.metric("Mô hình đã triển khai", str(sum(item["implemented"] for item in MODEL_CATALOG)))
        third.metric("Tổng chi tiêu lịch sử", f"£{total_historical_spend:,.0f}")
        fourth.metric("Trạng thái đánh giá", model_status)

    if rank_predictions is None or rank_predictions.empty:
        st.info("Chưa có kết quả để hiển thị phân bố hạng khách hàng.")
    else:
        actual = rank_predictions["CustomerRank_true"].value_counts().reindex(RANK_ORDER, fill_value=0)
        predicted = rank_predictions["CustomerRank_predicted"].value_counts().reindex(RANK_ORDER, fill_value=0)
        distribution = pd.DataFrame(
            {
                "Hạng khách hàng": [RANK_DISPLAY_NAMES[rank] for rank in RANK_ORDER],
                "Thực tế (tập kiểm tra)": actual.values,
                "Dự đoán (tập kiểm tra)": predicted.values,
            }
        )
        most_predicted = predicted.idxmax()
        chart_column, context_column = st.columns([1.65, 1], gap="large")
        with chart_column:
            st.subheader("Phân bố hạng khách hàng")
            st.caption("Đối chiếu số khách thực tế và số dự đoán trong tập kiểm tra.")
            render_bar_chart(
                distribution,
                x_col="Hạng khách hàng",
                y_cols=["Thực tế (tập kiểm tra)", "Dự đoán (tập kiểm tra)"],
                colors=["#98E3FF", "#4255FF"],
                height=340,
                y_title="Số khách hàng",
                value_format=",.0f",
                label_max_chars=18,
            )
        with context_column:
            st.subheader("Đọc nhanh kết quả")
            st.dataframe(style_data_table(distribution), width="stretch", hide_index=True)
            st.markdown(
                f'<div class="cr-callout"><strong>Hạng dự đoán phổ biến nhất</strong><br>'
                f'{RANK_DISPLAY_NAMES[most_predicted]} · {int(predicted[most_predicted]):,} trong '
                f'{len(rank_predictions):,} khách kiểm tra</div>',
                unsafe_allow_html=True,
            )
        if "K-Means" in completed_results:
            result = completed_results["K-Means"]
            st.caption(
                f"Trên tập kiểm tra, độ chính xác là {result['Accuracy']:.1%}; "
                f"độ chính xác cân bằng là {result['Balanced_Accuracy']:.1%}."
            )

    st.caption(
        "Các hạng phản ánh chi tiêu trong kỳ quan sát dùng để đánh giá, không phải giá trị khách hàng lâu dài. "
        "Bronze (Đồng) biểu thị khách hàng không có chi tiêu dương trong kỳ tương lai được dùng để xây dựng nhãn đánh giá. "
        "Điều này không có nghĩa khách hàng không có giá trị lâu dài hoặc chắc chắn sẽ không mua hàng trong tương lai."
    )
    if comparison_results is not None and not comparison_results.empty:
        st.subheader("Kết quả đánh giá nổi bật")
        best = comparison_results.sort_values("F1_Macro", ascending=False).iloc[0]
        st.caption(f"Macro F1 cao nhất trong các kết quả đủ điều kiện so sánh: {model_display_name(best['Model'])}.")
        render_metric_cards(best)


elif page == "Phân hạng khách hàng":
    selected = render_training_workspace()
    metadata, predictions, run_error = model_run_context(selected)
    render_model_common_evaluation(selected, predictions, run_error)
    render_model_data_summary(metadata, predictions)
    if selected == "K-Means":
        render_kmeans_model()
    elif selected == "Logistic Regression":
        render_logistic_regression_model()
    elif selected == "Decision Tree":
        render_decision_tree_model()
    elif selected == "Random Forest":
        render_random_forest_model()
    elif selected == "Gradient Boosting":
        render_gradient_boosting_model()
    elif selected == "KNN":
        render_knn_model()
    elif selected == "SVC":
        render_svc_model()
    elif selected == "Linear Regression":
        render_linear_regression_model()
    elif selected in spend_runs:
        render_spend_regression_model(selected)
    render_model_learning_panel(selected)


elif page == "Bảng so sánh mô hình":
    render_page_header(
        "Bảng so sánh mô hình",
        "Kết quả và chỉ số của các mô hình đủ điều kiện so sánh.",
    )
    if comparison_results is None or comparison_results.empty:
        st.info("Chưa có kết quả đánh giá hợp lệ để so sánh.")
    else:
        if len(comparison_results) == 1:
            st.info("Hiện mới có một mô hình được đánh giá. Chưa đủ dữ liệu để kết luận mô hình nào tốt nhất.")
        st.subheader("So sánh theo chỉ số")
        metric_labels = {key: label for key, label in METRICS}
        selected_metric = st.selectbox(
            "Chỉ số cần xem", list(metric_labels), format_func=lambda key: metric_labels[key],
            key="comparison_metric",
        )
        ranked = comparison_results.set_index("Model")[selected_metric].sort_values(ascending=True)
        chart_model_names = {
            "K-Means": "K-Means",
            "Logistic Regression": "Logistic Reg.",
            "Decision Tree": "Decision Tree",
            "Random Forest": "Random Forest",
            "Gradient Boosting": "Gradient Boost",
            "KNN": "KNN",
            "SVC": "SVC",
            "Linear Regression": "Linear Reg.",
            "Ridge Regression": "Ridge Reg.",
            "Random Forest Regressor": "RF Regressor",
        }
        chart_data = pd.DataFrame({"Mô hình": ranked.index, "Điểm": ranked.to_numpy()})
        chart_data["Mô hình"] = chart_data["Mô hình"].map(
            lambda name: chart_model_names.get(name, model_display_name(name))
        )
        render_bar_chart(
            chart_data,
            x_col="Mô hình",
            y_cols="Điểm",
            colors="#4255FF",
            height=380,
            y_title=metric_labels[selected_metric],
            value_format=".3f",
            sort_order=chart_data["Mô hình"].tolist(),
            label_max_chars=13,
            label_limit=125,
            label_font_size=11,
        )

        display = comparison_results[["Model", *[key for key, _ in METRICS]]].copy()
        display["Model"] = display["Model"].map(model_display_name)
        compact_metric_labels = {
            "Accuracy": "Độ chính xác (Accuracy)",
            "Precision_Macro": "Precision TB hạng",
            "Recall_Macro": "Recall TB hạng",
            "F1_Macro": "F1 TB hạng",
            "Balanced_Accuracy": "Độ chính xác cân bằng",
        }
        display = display.rename(columns={"Model": "Mô hình", **compact_metric_labels})
        st.subheader("Bảng đối chiếu đầy đủ")
        display.index = pd.Index("\u200b" * (position + 1) for position in range(len(display)))
        st.table(style_data_table(display).hide(axis="index"))

    st.subheader("Trạng thái triển khai")
    st.dataframe(style_data_table(model_status_rows()), width="stretch", hide_index=True, height=380)
    st.subheader("Chỉ số riêng theo loại mô hình")
    st.caption("Các chỉ số dưới đây mô tả từng loại mô hình; không xếp hạng chéo giữa phân cụm và hồi quy.")
    if rank_metadata and not rank_run_error:
        diagnostics = rank_metadata.get("train_only_clustering_diagnostics", {})
        st.dataframe(style_data_table(pd.DataFrame([{
            "Mô hình": model_display_name("K-Means"),
            "Silhouette (tập huấn luyện)": diagnostics.get("silhouette_score"),
            "Inertia (tập huấn luyện)": diagnostics.get("inertia"),
        }])), hide_index=True, width="stretch")
    regression_rows = []
    for model_name in ("Linear Regression", "Ridge Regression", "Random Forest Regressor"):
        metadata, predictions, error = model_run_context(model_name)
        if error or metadata is None or predictions is None:
            continue
        if not {"Spend_true", "Spend_predicted"}.issubset(predictions.columns):
            continue
        try:
            metrics = evaluate_spend_regression(predictions["Spend_true"], predictions["Spend_predicted"], metadata.get("rank_thresholds"))
        except (ValueError, TypeError, KeyError):
            continue
        regression_rows.append({"Mô hình": model_display_name(model_name), **{
            metric: metrics.get(metric) for metric in ("MAE", "RMSE", "Median_AE", "R2")
        }})
    if regression_rows:
        st.dataframe(style_data_table(pd.DataFrame(regression_rows)), hide_index=True, width="stretch")
    else:
        st.info("Chưa có chỉ số hồi quy hợp lệ để hiển thị.")
    st.caption("Mô hình phân loại được đối chiếu bằng năm tiêu chí chung; ma trận nhầm lẫn và kết quả từng hạng nằm trong màn hình phân hạng.")


if page == "Tổng quan":
    render_page_header(
        "Tổng quan dữ liệu",
        "Tra cứu đặc trưng lịch sử và kết quả dự đoán đã lưu cho từng khách hàng.",
    )
    if customers_for_view is None:
        st.warning("Chưa có dữ liệu đặc trưng khách hàng để tra cứu.")
    else:
        if rank_metadata:
            start = pd.to_datetime(rank_metadata.get("prediction_window_start"), errors="coerce")
            end = pd.to_datetime(rank_metadata.get("observation_end"), errors="coerce")
            start_text = start.strftime("%d/%m/%Y %H:%M") if pd.notna(start) else "chưa rõ"
            end_text = end.strftime("%d/%m/%Y %H:%M") if pd.notna(end) else "chưa rõ"
            st.caption(
                f"Nguồn: Online Retail (file Excel gốc). Đặc trưng được tính từ giao dịch trước {start_text}; "
                f"kỳ đánh giá kết thúc {end_text}. "
                "Hạng dự đoán và mã cụm chỉ có cho khách thuộc tập kiểm tra."
            )
        else:
            st.caption("Đặc trưng phản ánh lịch sử mua hàng; chưa có hạng dự đoán hợp lệ để hiển thị.")

        frame = customers_for_view.copy()
        rank_options = ["Tất cả hạng", *[RANK_DISPLAY_NAMES[rank] for rank in RANK_ORDER]]
        cluster_ids = sorted(frame["ClusterID"].dropna().astype(int).unique().tolist())
        cluster_options = ["Tất cả cụm", *[f"Cụm {value}" for value in cluster_ids]]
        sort_labels = {
            "Mã khách hàng": "CustomerID",
            "Số ngày từ lần mua gần nhất": "Recency",
            "Số hóa đơn": "Frequency",
            "Tổng tiền mua hàng (£)": "Monetary",
            "Giá trị trung bình mỗi hóa đơn (£)": "AvgOrderValue",
        }
        with st.container(border=True):
            st.markdown("**Lọc danh sách khách hàng**")
            first, second, third = st.columns([1.15, 1, 1.2], gap="medium")
            selected_rank = first.selectbox("Hạng khách hàng dự đoán", rank_options, key="customer_filter_rank")
            selected_cluster = second.selectbox("Mã cụm", cluster_options, key="customer_filter_cluster")
            customer_query = third.text_input("Mã khách hàng", key="customer_filter_query")
            fourth, fifth = st.columns([1.3, 1], gap="medium")
            sort_label = fourth.selectbox("Sắp xếp theo", list(sort_labels), key="customer_filter_sort")
            ascending = fifth.radio("Thứ tự", ["Giảm dần", "Tăng dần"], horizontal=True, key="customer_filter_order") == "Tăng dần"

        if selected_rank != "Tất cả hạng":
            rank_value = next(rank for rank, label in RANK_DISPLAY_NAMES.items() if label == selected_rank)
            frame = frame[frame["CustomerRank_predicted"] == rank_value]
        if selected_cluster != "Tất cả cụm":
            cluster_value = int(selected_cluster.split()[-1])
            frame = frame[frame["ClusterID"] == cluster_value]
        if customer_query.strip():
            frame = frame[frame["CustomerID"].astype(str).str.contains(customer_query.strip(), regex=False, na=False)]
        frame = frame.sort_values(sort_labels[sort_label], ascending=ascending, na_position="last")

        all_columns = [
            "CustomerID", "CustomerRank_predicted", "ClusterID", "Recency", "Frequency", "Monetary",
            "TotalQuantity", "UniqueProducts", "AvgOrderValue",
        ]
        main_columns = ["CustomerID", "CustomerRank_predicted", "ClusterID", "Recency", "Frequency", "Monetary"]

        def localized_customer_table(data, columns):
            localized = data[columns].rename(columns=FEATURE_NAMES).copy()
            localized["Hạng khách hàng dự đoán"] = localized["Hạng khách hàng dự đoán"].map(rank_name)
            localized["Mã cụm"] = localized["Mã cụm"].map(
                lambda value: f"Cụm {int(value)}" if pd.notna(value) else "Chưa có kết quả dự đoán"
            )
            return localized

        ranked_count = int(frame["CustomerRank_predicted"].notna().sum())
        visible_spend = float(frame["Monetary"].sum()) if not frame.empty else 0.0
        stat_one, stat_two, stat_three = st.columns([1, 1, 1.25], gap="medium")
        stat_one.metric("Khách trong danh sách", f"{len(frame):,}", help=f"Trong tổng số {len(customers_for_view):,} khách.")
        stat_two.metric("Có hạng dự đoán", f"{ranked_count:,}")
        stat_three.metric("Tổng chi tiêu lịch sử", f"£{visible_spend:,.0f}")
        st.subheader("Bảng khách hàng")
        st.dataframe(style_data_table(localized_customer_table(frame, main_columns)), width="stretch", hide_index=True, height=430)
        download_column, _ = st.columns([1, 2.2])
        with download_column:
            st.download_button(
                "Tải danh sách đang lọc (CSV)",
                localized_customer_table(frame, all_columns).to_csv(index=False).encode("utf-8-sig"),
                file_name="danh_sach_khach_hang.csv",
                mime="text/csv",
                use_container_width=True,
            )

        if frame.empty:
            st.info("Không tìm thấy khách hàng phù hợp với bộ lọc.")
        else:
            selected_id = st.selectbox("Xem chi tiết mã khách hàng", frame["CustomerID"].tolist())
            matches = frame[frame["CustomerID"] == selected_id]
            if matches.empty:
                st.info("Không tìm thấy khách hàng trong danh sách đang lọc.")
            else:
                customer = matches.iloc[0]
                st.subheader(f"Hồ sơ khách hàng {selected_id}")
                profile_column, detail_column = st.columns([1, 1.5], gap="large")
                cluster = customer["ClusterID"]
                with profile_column:
                    st.metric("Hạng khách hàng dự đoán", rank_name(customer["CustomerRank_predicted"]))
                    st.metric("Mã cụm", f"Cụm {int(cluster)}" if pd.notna(cluster) else "Chưa có kết quả dự đoán")
                    st.metric("Tổng tiền mua hàng (£)", f"£{customer['Monetary']:,.2f}")
                with detail_column:
                    st.markdown("**Đặc trưng lịch sử**")
                    detail_columns = ["Recency", "Frequency", "TotalQuantity", "UniqueProducts", "AvgOrderValue"]
                    detail = customer[detail_columns].to_frame("Giá trị").rename_axis("Đặc trưng").reset_index()
                    detail["Đặc trưng"] = detail["Đặc trưng"].map(FEATURE_NAMES)
                    detail.loc[detail["Đặc trưng"].eq("Giá trị trung bình mỗi hóa đơn (£)"), "Giá trị"] = customer["AvgOrderValue"]
                    st.dataframe(style_data_table(detail), width="stretch", hide_index=True)
