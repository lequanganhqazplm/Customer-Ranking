"""Streamlit dashboard for customer ranks, model results, and customer lookup."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import r2_score

from src.dashboard_helpers import (
    FEATURE_REPORT_COLUMNS,
    MODEL_CATALOG,
    MODEL_RESULT_COLUMNS,
    RANK_DISPLAY_NAMES,
    RANK_ORDER,
    available_model_results,
    comparable_model_results,
    load_agglomerative_run,
    load_dt_run,
    load_knn_run,
    load_rf_run,
    load_svc_run,
    read_csv_report,
    validate_feature_report,
    validate_model_results,
    validate_test_predictions,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("CUSTOMER_RANKING_DATA_ROOT", PROJECT_ROOT / "data"))
OUTPUTS_ROOT = Path(os.environ.get("CUSTOMER_RANKING_OUTPUTS_ROOT", PROJECT_ROOT / "outputs"))
PROCESSED_DIR = DATA_ROOT / "processed"
METRICS_DIR = OUTPUTS_ROOT / "metrics"
RUNS_DIR = OUTPUTS_ROOT / "runs"

METRICS = (
    ("Accuracy", "Độ chính xác (Accuracy)"),
    ("Precision_Macro", "Độ chính xác trung bình các hạng (Precision Macro)"),
    ("Recall_Macro", "Khả năng nhận diện trung bình các hạng (Recall Macro)"),
    ("F1_Macro", "Điểm F1 trung bình các hạng (F1-score Macro)"),
    ("Balanced_Accuracy", "Độ chính xác cân bằng (Balanced Accuracy)"),
)
MODEL_DISPLAY_NAMES = {
    "K-Means": "K-Means (phân cụm)",
    "Logistic Regression": "Hồi quy logistic (Logistic Regression)",
    "Decision Tree": "Cây quyết định (Decision Tree)",
    "Random Forest": "Rừng ngẫu nhiên (Random Forest)",
    "KNN": "Láng giềng gần nhất (KNN)",
    "SVC": "Máy véc-tơ hỗ trợ (SVC)",
    "Linear Regression": "Hồi quy tuyến tính (Linear Regression)",
    "Ridge Regression": "Hồi quy Ridge (Ridge Regression)",
    "Random Forest Regressor": "Rừng ngẫu nhiên hồi quy (Random Forest Regressor)",
    "Agglomerative Clustering": "Phân cụm phân cấp (Agglomerative Clustering)",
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

st.set_page_config(page_title="Phân hạng khách hàng", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
      .block-container {max-width: 1200px; padding-top: 1.8rem; padding-bottom: 2.5rem;}
      h1, h2, h3 {color: #17324d;}
      [data-testid="stMetric"] {background: #f5f8fa; border: 1px solid #e1e8ee;
        padding: 10px 14px; border-radius: 8px;}
    </style>
    """,
    unsafe_allow_html=True,
)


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
dt_metadata, dt_predictions, dt_run_path, dt_run_error = load_dt_run(RUNS_DIR)
rf_metadata, rf_predictions, rf_run_path, rf_run_error = load_rf_run(RUNS_DIR)
knn_metadata, knn_predictions, knn_run_path, knn_run_error = load_knn_run(RUNS_DIR)
svc_metadata, svc_predictions, svc_run_path, svc_run_error = load_svc_run(RUNS_DIR)
agg_metadata, agg_predictions, agg_run_path, agg_run_error = load_agglomerative_run(RUNS_DIR)
if rank_results is not None and not rank_results.empty and (
    rank_metadata is None or rank_predictions is None or rank_run_error
):
    stale_rank = rank_results["Model"].astype(str).eq("K-Means")
    if stale_rank.any():
        rank_results = rank_results.loc[~stale_rank].reset_index(drop=True)
        rank_result_warnings.append("K-Means chưa có kết quả ánh xạ và dự đoán hợp lệ nên đã được loại khỏi so sánh.")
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
if rank_results is not None and not rank_results.empty and (
    agg_metadata is None or agg_predictions is None or agg_run_error
):
    stale_agg = rank_results["Model"].astype(str).eq("Agglomerative Clustering")
    if stale_agg.any():
        rank_results = rank_results.loc[~stale_agg].reset_index(drop=True)
        rank_result_warnings.append("Agglomerative Clustering chưa có dự đoán hợp lệ nên đã được loại khỏi so sánh.")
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
    for model in MODEL_CATALOG:
        result = saved.get(model["name"])
        if result is None:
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
    short_labels = (
        "Độ chính xác",
        "Độ chính xác TB các hạng",
        "Nhận diện TB các hạng",
        "Điểm F1 TB các hạng",
        "Độ chính xác cân bằng",
    )
    for column, (key, label), short_label in zip(columns, METRICS, short_labels):
        column.metric(short_label, f"{float(row[key]):.3f}", help=label)


def render_sample_counts(train_count, test_count):
    """Render standardized train and test customer count metric cards."""
    first, second = st.columns(2)
    first.metric(
        "Khách hàng dùng để huấn luyện",
        f"{train_count:,}" if isinstance(train_count, int) else "Chưa có dữ liệu",
    )
    second.metric(
        "Khách hàng trong tập kiểm tra",
        f"{test_count:,}" if isinstance(test_count, int) else "Chưa có dữ liệu",
    )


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
    distribution = pd.DataFrame(counts).set_index("Hạng khách hàng")
    st.subheader("Phân bố hạng thực tế và dự đoán trên tập kiểm tra")
    st.bar_chart(distribution, color=["#93a7b8", "#137c8b"])
    with st.expander("Xem bảng phân bố và dự đoán từng khách hàng"):
        st.dataframe(distribution.reset_index(), width="stretch", hide_index=True)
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
        st.dataframe(prediction_view, width="stretch", hide_index=True)
    st.caption("Kết quả phản ánh một lần chia tập kiểm tra; chưa phải đánh giá qua nhiều giai đoạn.")


def render_kmeans_model():
    st.subheader("K-Means (thuật toán phân cụm)")
    st.write(
        "K-Means tự chia khách hàng thành các cụm dựa trên đặc trưng mua hàng. "
        "Hạng trong bảng được gán thêm theo tổng tiền, số hóa đơn và số ngày từ lần mua gần nhất; "
        "đây là quy tắc bổ sung, không phải nhãn mà K-Means tự học."
    )

    result = completed_results.get("K-Means")
    if result is not None:
        st.success("Đã có kết quả phân hạng trên tập kiểm tra.")
        render_metric_cards(result)
    elif rank_run_error:
        st.warning("Chưa thể hiển thị kết quả K-Means vì bảng dự đoán chưa đầy đủ hoặc không hợp lệ.")
    else:
        st.info("Chưa có kết quả đánh giá K-Means.")

    if rank_metadata is None:
        st.info("Chưa có thông tin cụm từ lần đánh giá hiện hành.")
        return

    train_count = rank_metadata.get("n_train_customers")
    test_count = rank_metadata.get("n_test_customers") or (len(rank_predictions) if rank_predictions is not None else None)
    render_sample_counts(train_count, test_count)

    diagnostics = rank_metadata.get("train_only_clustering_diagnostics", {})
    silhouette = diagnostics.get("silhouette_score")
    inertia = diagnostics.get("inertia")
    profiles = pd.DataFrame(rank_metadata.get("cluster_profiles_train", []))
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Số cụm được tạo", str(len(profiles)))
    kpi2.metric(
        "Độ tách biệt của cụm (Silhouette Score)",
        f"{float(silhouette):.3f}" if silhouette is not None else "Chưa có dữ liệu",
    )
    kpi3.metric(
        "Tổng bình phương khoảng cách trong cụm (Inertia)",
        f"{float(inertia):,.2f}" if inertia is not None else "Chưa có dữ liệu",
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
        st.dataframe(profile_view, width="stretch", hide_index=True)
        st.caption(
            "Điểm đặc trưng kết hợp thứ hạng tương đối của tổng tiền, số hóa đơn và số ngày từ lần mua gần nhất "
            "trong tập huấn luyện; mua gần đây hơn được xem là tích cực hơn."
        )

        st.subheader("Điểm đặc trưng theo từng cụm (Business Value Score)")
        score_chart = profile_view.set_index("Hạng được gán")["Điểm đặc trưng"].sort_values()
        st.bar_chart(score_chart)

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
            st.dataframe(pd.DataFrame(rank_distribution), width="stretch", hide_index=True)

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
            st.scatter_chart(
                chart_data,
                x="Số hóa đơn",
                y="Tổng tiền mua hàng (£)",
                color="Mã cụm",
                height=330,
            )


def render_tree_classification_model(
    model_title: str,
    model_description: str,
    model_name: str,
    metadata: dict | None,
    predictions: pd.DataFrame | None,
    run_error: str | None,
):
    """Render standardized classification model UI for decision tree and ensemble models."""
    st.subheader(model_title)
    st.write(model_description)

    result = completed_results.get(model_name)
    if result is not None:
        st.success("Đã có kết quả phân hạng trên tập kiểm tra.")
        render_metric_cards(result)
    elif run_error:
        st.warning(f"Chưa thể hiển thị kết quả {model_name} vì dữ liệu lần chạy không đầy đủ hoặc không hợp lệ.")
    else:
        st.info(f"Chưa có kết quả đánh giá {model_name}.")

    if metadata is None or predictions is None:
        return

    train_count = metadata.get("n_train_customers")
    test_count = len(predictions)
    render_sample_counts(train_count, test_count)

    parameters = metadata.get("model_parameters")
    if isinstance(parameters, dict) and parameters:
        st.caption("Tham số mô hình: " + ", ".join(f"{key} = {value}" for key, value in parameters.items()))

    importances = pd.DataFrame(metadata.get("feature_importances", []))
    if not importances.empty and {"Feature", "Importance"}.issubset(importances.columns):
        importance_view = importances.set_index("Feature")["Importance"].sort_values()
        st.subheader("Mức độ đóng góp của các đặc trưng")
        st.bar_chart(importance_view)

    render_rank_distribution_and_predictions(predictions)


def render_decision_tree_model():
    render_tree_classification_model(
        model_title="Cây quyết định (Decision Tree)",
        model_description=(
            "Decision Tree học các quy tắc phân nhánh từ đặc trưng mua hàng để dự đoán hạng khách hàng. "
            "Các chỉ số dưới đây được tính trên tập kiểm tra đã lưu cùng lần chạy."
        ),
        model_name="Decision Tree",
        metadata=dt_metadata,
        predictions=dt_predictions,
        run_error=dt_run_error,
    )


def render_random_forest_model():
    render_tree_classification_model(
        model_title="Rừng ngẫu nhiên (Random Forest)",
        model_description=(
            "Random Forest kết hợp nhiều cây quyết định trên các mẫu con của dữ liệu và đặc trưng để dự đoán hạng khách hàng. "
            "Các chỉ số dưới đây được tính trên tập kiểm tra đã lưu cùng lần chạy."
        ),
        model_name="Random Forest",
        metadata=rf_metadata,
        predictions=rf_predictions,
        run_error=rf_run_error,
    )


def render_knn_model():
    render_tree_classification_model(
        model_title="Láng giềng gần nhất (KNN)",
        model_description=(
            "KNN phân hạng khách hàng dựa trên nhãn phổ biến của K khách hàng có đặc trưng mua hàng gần nhất "
            "sau khi chuẩn hóa đặc trưng. Các chỉ số dưới đây được tính trên tập kiểm tra đã lưu cùng lần chạy."
        ),
        model_name="KNN",
        metadata=knn_metadata,
        predictions=knn_predictions,
        run_error=knn_run_error,
    )


def render_svc_model():
    render_tree_classification_model(
        model_title="Máy véc-tơ hỗ trợ (SVC)",
        model_description=(
            "SVC tìm siêu phẳng phân tách tối ưu giữa các hạng khách hàng trong không gian đặc trưng đã chuẩn hóa. "
            "Các chỉ số dưới đây được tính trên tập kiểm tra đã lưu cùng lần chạy."
        ),
        model_name="SVC",
        metadata=svc_metadata,
        predictions=svc_predictions,
        run_error=svc_run_error,
    )


def render_agglomerative_model():
    render_tree_classification_model(
        model_title="Phân cụm phân cấp (Agglomerative Clustering)",
        model_description=(
            "Agglomerative Clustering gom cụm khách hàng theo cấu trúc phân cấp trên đặc trưng đã chuẩn hóa "
            "và ánh xạ các cụm sang 4 hạng theo thứ tự RFM trên tập huấn luyện."
        ),
        model_name="Agglomerative Clustering",
        metadata=agg_metadata,
        predictions=agg_predictions,
        run_error=agg_run_error,
    )
    if agg_metadata is not None:
        diagnostics = agg_metadata.get("train_only_clustering_diagnostics", {})
        silhouette = diagnostics.get("Silhouette_Score")
        if isinstance(silhouette, (int, float)):
            st.metric("Điểm Silhouette (tập huấn luyện)", f"{silhouette:.4f}")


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
    st.subheader("Hồi quy tuyến tính (Linear Regression)")
    st.write(
        "Mô hình Hồi quy tuyến tính dự đoán trực tiếp mức chi tiêu trong 90 ngày tới (FutureSpend) "
        "dựa trên các đặc trưng hành vi lịch sử. Sau đó, mức chi tiêu dự đoán được chặn dưới tại 0 "
        "và quy đổi sang 4 hạng (Bronze, Silver, Gold, Diamond) theo ngưỡng P50 và P85 học từ tập huấn luyện."
    )

    lr_meta, lr_preds = load_latest_linear_regression_run()
    result = completed_results.get("Linear Regression")

    spend_columns = {"Spend_true", "Spend_predicted"}
    if lr_preds is not None and not lr_preds.empty and spend_columns.issubset(lr_preds.columns):
        spend_true = pd.to_numeric(lr_preds["Spend_true"], errors="coerce").to_numpy(dtype=float)
        spend_pred = pd.to_numeric(lr_preds["Spend_predicted"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(spend_true) & np.isfinite(spend_pred)
        if valid.all():
            st.success("Đã có kết quả dự đoán chi tiêu và quy đổi hạng trên tập kiểm tra.")
            y_t, y_p = spend_true, spend_pred
            mae = float(np.mean(np.abs(y_t - y_p)))
            rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
            medae = float(np.median(np.abs(y_t - y_p)))
            r2 = float(r2_score(y_t, y_p))

            accuracy_val = "Chưa có"
            rank_columns = {"CustomerRank_true", "CustomerRank_predicted"}
            if rank_columns.issubset(lr_preds.columns):
                rank_true = lr_preds["CustomerRank_true"].astype("string").str.strip()
                rank_predicted = lr_preds["CustomerRank_predicted"].astype("string").str.strip()
                valid_ranks = (
                    rank_true.notna()
                    & rank_predicted.notna()
                    & rank_true.isin(RANK_ORDER)
                    & rank_predicted.isin(RANK_ORDER)
                )
                if valid_ranks.all():
                    accuracy_val = f"{float(rank_true.eq(rank_predicted).mean()):.3f}"

            cols = st.columns(5)
            cols[0].metric(
                "Sai số tuyệt đối TB (MAE)",
                f"£{mae:,.2f}",
                help="Mean Absolute Error: Trung bình sai lệch tuyệt đối giữa chi tiêu thực tế và chi tiêu dự đoán.",
            )
            cols[1].metric(
                "Sai số toàn phương (RMSE)",
                f"£{rmse:,.2f}",
                help="Root Mean Squared Error: Đo lường độ lớn sai số bình phương trung bình.",
            )
            cols[2].metric(
                "Sai số trung vị (Median AE)",
                f"£{medae:,.2f}",
                help="Median Absolute Error: Trung vị sai số tuyệt đối, ít chịu ảnh hưởng bởi khách chi tiêu đột biến.",
            )
            cols[3].metric(
                "Hệ số xác định (R²)",
                f"{r2:.3f}",
                help="R-squared: Tỷ lệ phương sai chi tiêu thực tế được giải thích bởi mô hình.",
            )
            cols[4].metric(
                "Độ chính xác quy đổi hạng",
                accuracy_val,
                help="Độ chính xác sau khi chuyển đổi chi tiêu dự đoán sang 4 hạng khách hàng qua ngưỡng P50 và P85.",
            )
        else:
            st.warning("Không thể tính chỉ số hồi quy vì dữ liệu chi tiêu thực tế hoặc dự đoán không hợp lệ.")
    elif lr_preds is not None and not lr_preds.empty:
        st.warning("Run Linear Regression thiếu chi tiêu thực tế hoặc dự đoán; không thể tính chỉ số hồi quy.")
    elif result is not None:
        st.warning("Run Linear Regression chưa lưu đủ dữ liệu chi tiêu để tính các chỉ số hồi quy.")
    else:
        st.info("Chưa có kết quả đánh giá Hồi quy tuyến tính.")

    if lr_meta is None:
        return

    train_count = lr_meta.get("n_train_customers")
    test_count = lr_meta.get("n_test_customers") or (len(lr_preds) if lr_preds is not None else None)
    render_sample_counts(train_count, test_count)

    thresholds = lr_meta.get("rank_thresholds", {})
    if thresholds:
        q50 = float(thresholds.get("q50", 0))
        q85 = float(thresholds.get("q85", 0))
        st.caption(
            f"Tham số mô hình: fit_intercept = True | Ngưỡng phân hạng chi tiêu: "
            f"P50 (Silver -> Gold) = £{q50:,.2f}, P85 (Gold -> Diamond) = £{q85:,.2f}"
        )

    coefs = pd.DataFrame(lr_meta.get("coefficients", []))
    if not coefs.empty and {"Feature", "Coefficient"}.issubset(coefs.columns):
        st.subheader("Trọng số ảnh hưởng của các đặc trưng (Feature Coefficients)")
        st.write(
            "Hệ số dương biểu thị đặc trưng thúc đẩy chi tiêu tương lai; "
            "hệ số âm biểu thị đặc trưng làm giảm chi tiêu tương lai."
        )
        coef_sorted = coefs.sort_values("Coefficient", ascending=True)
        st.bar_chart(coef_sorted.set_index("Feature")["Coefficient"])
        with st.expander("Xem bảng trọng số hệ số hồi quy"):
            coef_display = coefs.copy()
            coef_display["Tên đặc trưng"] = coef_display["Feature"].map(lambda f: FEATURE_NAMES.get(f, f))
            coef_display["Hệ số (Beta)"] = coef_display["Coefficient"].map(lambda v: f"{v:,.2f}")
            st.dataframe(coef_display[["Tên đặc trưng", "Feature", "Hệ số (Beta)"]], width="stretch", hide_index=True)

    if lr_preds is not None and not lr_preds.empty and {"CustomerRank_true", "CustomerRank_predicted"}.issubset(lr_preds.columns):
        extra_cols = {}
        if "Spend_true" in lr_preds.columns:
            extra_cols["Spend_true"] = "Chi tiêu thực tế (£)"
        if "Spend_predicted" in lr_preds.columns:
            extra_cols["Spend_predicted"] = "Chi tiêu dự đoán (£)"
        render_rank_distribution_and_predictions(lr_preds, extra_view_cols=extra_cols)


with st.sidebar:
    st.title("Phân hạng khách hàng")
    page = st.radio("Điều hướng", ["Tổng quan", "Mô hình", "So sánh mô hình", "Dữ liệu khách hàng"])

    st.markdown("---")
    with st.expander("🚀 Huấn luyện mô hình từ UI", expanded=False):
        st.write("Huấn luyện mô hình trực tiếp mà không cần dòng lệnh.")
        trainable_models = [
            "Hồi quy tuyến tính (Linear Regression)",
            "K-Means (phân cụm)",
            "Cây quyết định (Decision Tree)",
            "Rừng ngẫu nhiên (Random Forest)",
            "Láng giềng gần nhất (KNN)",
            "Máy véc-tơ hỗ trợ (SVC)",
            "Phân cụm phân cấp (Agglomerative Clustering)",
        ]
        selected_train_model = st.selectbox("Chọn mô hình huấn luyện", trainable_models, key="ui_train_model")

        train_test_size = st.slider("Tỷ lệ tập kiểm tra (Test size)", 0.1, 0.4, 0.2, step=0.05, key="ui_train_test_size")
        train_clusters = 4
        train_knn_neighbors = 5
        train_svc_c = 1.0
        train_svc_kernel = "rbf"
        train_agg_clusters = 4
        train_agg_linkage = "ward"
        if "K-Means" in selected_train_model:
            train_clusters = st.number_input("Số cụm K-Means", min_value=4, max_value=10, value=4, step=1, key="ui_train_clusters")
        elif "KNN" in selected_train_model:
            train_knn_neighbors = st.number_input("Số láng giềng gần nhất (K)", min_value=1, max_value=50, value=5, step=1, key="ui_train_knn_neighbors")
        elif "SVC" in selected_train_model:
            train_svc_c = st.number_input("Tham số điều chuẩn (C)", min_value=0.01, max_value=100.0, value=1.0, step=0.5, key="ui_train_svc_c")
            train_svc_kernel = st.selectbox("Hàm nhân (Kernel)", ["rbf", "linear", "poly", "sigmoid"], index=0, key="ui_train_svc_kernel")
        elif "Agglomerative" in selected_train_model:
            train_agg_clusters = st.number_input("Số cụm Agglomerative", min_value=4, max_value=10, value=4, step=1, key="ui_train_agg_clusters")
            train_agg_linkage = st.selectbox("Phương pháp liên kết (Linkage)", ["ward", "complete", "average", "single"], index=0, key="ui_train_agg_linkage")

        if st.button("Bắt đầu huấn luyện", key="ui_train_button"):
            from src.data_loader import load_data
            from src.train import run_training, save_experiment
            import datetime

            raw_data_file = DATA_ROOT / "raw" / "Online Retail.xlsx"
            if not raw_data_file.is_file():
                st.error("Không tìm thấy file data/raw/Online Retail.xlsx. Vui lòng đặt file vào thư mục data/raw/")
            else:
                with st.spinner("Đang đọc dữ liệu và huấn luyện mô hình... Vui lòng đợi trong giây lát."):
                    try:
                        transactions = load_data(raw_data_file)
                        if "Linear" in selected_train_model:
                            model_key = "linear_regression"
                        elif "Decision Tree" in selected_train_model:
                            model_key = "decision_tree"
                        elif "Random Forest" in selected_train_model:
                            model_key = "random_forest"
                        elif "KNN" in selected_train_model:
                            model_key = "knn"
                        elif "SVC" in selected_train_model:
                            model_key = "svc"
                        elif "Agglomerative" in selected_train_model:
                            model_key = "agglomerative"
                        else:
                            model_key = "kmeans"
                        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                        out_dir = RUNS_DIR / f"rank-{model_key}-{timestamp}"

                        if model_key == "decision_tree":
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
                        elif model_key == "agglomerative":
                            import importlib.util
                            import sys

                            agg_path = PROJECT_ROOT / "src" / "models" / "train_Agglomerative _Clustering.py"
                            spec = importlib.util.spec_from_file_location("train_agglomerative_clustering", agg_path)
                            agg_module = importlib.util.module_from_spec(spec)
                            sys.modules[spec.name] = agg_module
                            spec.loader.exec_module(agg_module)

                            train_result = agg_module.run_training(
                                transactions,
                                test_size=float(train_test_size),
                                random_state=42,
                                n_clusters=int(train_agg_clusters),
                                linkage=str(train_agg_linkage),
                            )
                            agg_module.save_experiment(train_result, out_dir)
                        else:
                            train_result = run_training(
                                transactions,
                                model_name=model_key,
                                n_clusters=int(train_clusters),
                                test_size=float(train_test_size),
                                random_state=42,
                            )
                            save_experiment(train_result, out_dir)
                        st.success(f"Huấn luyện thành công! Kết quả lưu tại: {out_dir.name}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Lỗi khi huấn luyện: {exc}")


if page == "Tổng quan":
    st.title("Tổng quan")
    if customers is None:
        st.warning("Chưa có dữ liệu đặc trưng khách hàng để hiển thị.")
    else:
        total_customers = len(customers)
        total_historical_spend = float(customers["Monetary"].sum())
        profile_count = len(rank_metadata.get("cluster_profiles_train", [])) if rank_metadata else 0
        model_status = "Đã đánh giá" if "K-Means" in completed_results else "Chưa có kết quả đánh giá"
        first, second, third, fourth = st.columns(4)
        first.metric("Khách hàng có dữ liệu lịch sử", f"{total_customers:,}")
        second.metric("Số cụm K-Means (phân cụm)", str(profile_count) if profile_count else "Chưa có dữ liệu")
        third.metric("Tổng tiền mua hàng lịch sử", f"£{total_historical_spend:,.0f}")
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
        st.subheader("Phân bố hạng khách hàng")
        st.dataframe(distribution, width="stretch", hide_index=True)
        st.bar_chart(distribution.set_index("Hạng khách hàng"), color=["#93a7b8", "#137c8b"])

        most_predicted = predicted.idxmax()
        st.write(
            f"Hạng được dự đoán nhiều nhất là {RANK_DISPLAY_NAMES[most_predicted]} "
            f"({int(predicted[most_predicted]):,}/{len(rank_predictions):,} khách kiểm tra)."
        )
        if "K-Means" in completed_results:
            result = completed_results["K-Means"]
            st.write(
                f"Trên tập kiểm tra, độ chính xác là {result['Accuracy']:.1%}; "
                f"độ chính xác cân bằng là {result['Balanced_Accuracy']:.1%}."
            )

    st.caption(
        "Các hạng phản ánh chi tiêu trong kỳ quan sát dùng để đánh giá, không phải giá trị khách hàng lâu dài. "
        "Bronze (Đồng) biểu thị khách hàng không có chi tiêu dương trong kỳ tương lai được dùng để xây dựng nhãn đánh giá. "
        "Điều này không có nghĩa khách hàng không có giá trị lâu dài hoặc chắc chắn sẽ không mua hàng trong tương lai."
    )


elif page == "Mô hình":
    st.title("Mô hình")
    selected = st.selectbox(
        "Chọn mô hình",
        [item["name"] for item in MODEL_CATALOG],
        format_func=model_display_name,
    )
    model_info = next(item for item in MODEL_CATALOG if item["name"] == selected)
    st.caption(f"Loại mô hình: {MODEL_TYPE_NAMES.get(model_info['type'], model_info['type'])}")
    if selected == "K-Means":
        render_kmeans_model()
    elif selected == "Decision Tree":
        render_decision_tree_model()
    elif selected == "Random Forest":
        render_random_forest_model()
    elif selected == "KNN":
        render_knn_model()
    elif selected == "SVC":
        render_svc_model()
    elif selected == "Agglomerative Clustering":
        render_agglomerative_model()
    elif selected == "Linear Regression":
        render_linear_regression_model()
    elif not model_info["implemented"]:
        st.info("Chưa triển khai")
    else:
        result = completed_results.get(selected)
        if result is None:
            st.info("Chưa có kết quả đánh giá hợp lệ.")
        else:
            st.success("Đã có kết quả phân hạng trên tập kiểm tra.")
            render_metric_cards(result)


elif page == "So sánh mô hình":
    st.title("So sánh mô hình")
    st.write("Bảng chỉ gồm các mô hình đã đánh giá trên cùng tập kiểm tra và cùng quy ước phân hạng.")
    for warning in rank_result_warnings:
        st.warning(warning)

    if comparison_results is None or comparison_results.empty:
        st.info("Chưa có kết quả đánh giá hợp lệ để so sánh.")
    else:
        if comparison_warning:
            st.warning("Một số mô hình dùng tập kiểm tra khác hoặc thiếu thông tin nên không được đưa vào bảng.")
        display = comparison_results[["Model", *[key for key, _ in METRICS]]].copy()
        display["Model"] = display["Model"].map(model_display_name)
        display = display.rename(columns={"Model": "Mô hình", **{key: label for key, label in METRICS}})
        st.dataframe(display, width="stretch", hide_index=True)

        if len(comparison_results) == 1:
            st.info("Hiện mới có một mô hình được đánh giá. Chưa đủ dữ liệu để kết luận mô hình nào tốt nhất.")
        else:
            st.subheader("Kết quả cao nhất theo từng chỉ số")
            for metric, label in METRICS:
                highest = comparison_results[metric].max()
                names = comparison_results.loc[comparison_results[metric].eq(highest), "Model"].map(model_display_name)
                st.write(f"{label}: {highest:.3f} — {', '.join(names)}.")

    st.subheader("Trạng thái triển khai")
    st.dataframe(model_status_rows(), width="stretch", hide_index=True)


elif page == "Dữ liệu khách hàng":
    st.title("Dữ liệu khách hàng")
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
        with st.expander("Lọc và sắp xếp", expanded=True):
            first, second, third = st.columns(3)
            selected_rank = first.selectbox("Hạng khách hàng dự đoán", rank_options)
            selected_cluster = second.selectbox("Mã cụm", cluster_options)
            customer_query = third.text_input("Mã khách hàng")
            fourth, fifth = st.columns(2)
            sort_label = fourth.selectbox("Sắp xếp theo", list(sort_labels))
            ascending = fifth.radio("Thứ tự", ["Giảm dần", "Tăng dần"], horizontal=True) == "Tăng dần"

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

        st.caption(f"Hiển thị {len(frame):,} trên {len(customers_for_view):,} khách hàng.")
        st.dataframe(localized_customer_table(frame, main_columns), width="stretch", hide_index=True, height=420)
        st.download_button(
            "Tải danh sách đang lọc (CSV)",
            localized_customer_table(frame, all_columns).to_csv(index=False).encode("utf-8-sig"),
            file_name="danh_sach_khach_hang.csv",
            mime="text/csv",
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
                st.subheader(f"Chi tiết khách hàng {selected_id}")
                first, second, third = st.columns(3)
                first.metric("Hạng khách hàng dự đoán", rank_name(customer["CustomerRank_predicted"]))
                cluster = customer["ClusterID"]
                second.metric("Mã cụm", f"Cụm {int(cluster)}" if pd.notna(cluster) else "Chưa có kết quả dự đoán")
                third.metric("Tổng tiền mua hàng (£)", f"£{customer['Monetary']:,.2f}")
                detail_columns = ["Recency", "Frequency", "TotalQuantity", "UniqueProducts", "AvgOrderValue"]
                detail = customer[detail_columns].to_frame("Giá trị").rename_axis("Đặc trưng").reset_index()
                detail["Đặc trưng"] = detail["Đặc trưng"].map(FEATURE_NAMES)
                detail.loc[detail["Đặc trưng"].eq("Giá trị trung bình mỗi hóa đơn (£)"), "Giá trị"] = customer["AvgOrderValue"]
                st.dataframe(detail, width="stretch", hide_index=True)
