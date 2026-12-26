"""Validation and presentation helpers for the report-driven dashboard."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import evaluate_classification, evaluate_spend_regression
from src.feature_engineering import FEATURE_COLUMNS, assign_customer_rank


CUSTOMER_COLUMNS = (
    "CustomerID",
    "Cluster",
    "Recency",
    "Frequency",
    "Monetary",
    "TotalQuantity",
    "UniqueProducts",
    "AvgOrderValue",
)
FEATURE_REPORT_COLUMNS = (
    "CustomerID",
    "Recency",
    "Frequency",
    "Monetary",
    "TotalQuantity",
    "UniqueProducts",
    "AvgOrderValue",
)
RFM_COLUMNS = ("Recency", "Frequency", "Monetary")
RANK_ORDER = ("Diamond", "Gold", "Silver", "Bronze")
RANK_DISPLAY_NAMES = {
    "Diamond": "Diamond (Kim cương)",
    "Gold": "Gold (Vàng)",
    "Silver": "Silver (Bạc)",
    "Bronze": "Bronze (Đồng)",
}
SUMMARY_COLUMNS = (
    "Cluster",
    "n_customers",
    "Recency_mean",
    "Recency_median",
    "Frequency_mean",
    "Frequency_median",
    "Monetary_mean",
    "Monetary_median",
)
EVALUATION_COLUMNS = ("k", "inertia", "silhouette_score")
COMMON_METRIC_COLUMNS = (
    "Accuracy",
    "Precision_Macro",
    "Recall_Macro",
    "F1_Macro",
    "Balanced_Accuracy",
)
MODEL_RESULT_COLUMNS = (
    "Model",
    "ModelType",
    *COMMON_METRIC_COLUMNS,
    "Training_Time",
    "Prediction_Time",
    "Status",
    "Evaluation_Set_ID",
)
MODEL_CATALOG = (
    {"name": "K-Means", "type": "Clustering", "implemented": True},
    {"name": "Logistic Regression", "type": "Classification", "implemented": True},
    {"name": "Decision Tree", "type": "Classification", "implemented": True},
    {"name": "Random Forest", "type": "Classification", "implemented": True},
    {"name": "Gradient Boosting", "type": "Classification", "implemented": True},
    {"name": "KNN", "type": "Classification", "implemented": True},
    {"name": "SVC", "type": "Classification", "implemented": True},
    {"name": "Linear Regression", "type": "Regression", "implemented": True},
    {"name": "Ridge Regression", "type": "Regression", "implemented": True},
    {"name": "Random Forest Regressor", "type": "Regression", "implemented": True},
)


def read_csv_report(path, required_columns=()):
    """Read a report CSV, returning ``(data, error)`` instead of raising."""
    path = Path(path)
    if not path.is_file():
        return None, f"Không tìm thấy tệp {path.name}."

    try:
        data = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None, f"Tệp {path.name} không có dữ liệu."
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        return None, f"Không thể đọc {path.name}: {exc}"

    if data.empty:
        return None, f"Tệp {path.name} không có dữ liệu."

    # cluster_summary.csv is written with the cluster ID as the CSV index.
    if "Cluster" in required_columns and "Cluster" not in data.columns:
        unnamed = [column for column in data.columns if str(column).startswith("Unnamed:")]
        if unnamed:
            data = data.rename(columns={unnamed[0]: "Cluster"})

    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        return None, f"Tệp {path.name} thiếu cột bắt buộc: {', '.join(missing)}."
    return data, None


def validate_customer_report(data):
    """Validate dashboard inputs while preserving the model's numeric IDs."""
    if data is None:
        return None, "Không có báo cáo khách hàng để hiển thị."
    if data.empty:
        return None, "Báo cáo khách hàng không có dòng dữ liệu."

    missing = [column for column in CUSTOMER_COLUMNS if column not in data.columns]
    if missing:
        return None, f"Báo cáo khách hàng thiếu cột bắt buộc: {', '.join(missing)}."

    result = data.copy()
    ids = result["CustomerID"]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
        return None, "Báo cáo khách hàng có CustomerID bị thiếu."
    result["CustomerID"] = ids.map(_normalize_customer_id)
    if result["CustomerID"].duplicated().any():
        return None, "Báo cáo khách hàng có CustomerID trùng lặp."

    clusters = pd.to_numeric(result["Cluster"], errors="coerce")
    if clusters.isna().any() or not np.isfinite(clusters).all() or not np.equal(clusters, np.floor(clusters)).all():
        return None, "Cột Cluster phải chứa các mã cụm số nguyên hợp lệ."
    result["Cluster"] = clusters.astype(int)

    for column in CUSTOMER_COLUMNS[2:]:
        values = pd.to_numeric(result[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            return None, f"Cột {column} có giá trị thiếu hoặc không phải số hợp lệ."
        result[column] = values
    return result, None


def validate_feature_report(data):
    """Validate historical feature rows independently from legacy clusters."""
    if data is None:
        return None, "Không có báo cáo đặc trưng khách hàng để hiển thị."
    if data.empty:
        return None, "Báo cáo đặc trưng khách hàng không có dòng dữ liệu."
    missing = [column for column in FEATURE_REPORT_COLUMNS if column not in data.columns]
    if missing:
        return None, f"Báo cáo đặc trưng thiếu cột bắt buộc: {', '.join(missing)}."
    result = data[list(FEATURE_REPORT_COLUMNS)].copy()
    ids = result["CustomerID"]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
        return None, "Báo cáo đặc trưng có CustomerID bị thiếu."
    result["CustomerID"] = ids.map(_normalize_customer_id)
    if result["CustomerID"].duplicated().any():
        return None, "Báo cáo đặc trưng có CustomerID trùng lặp."
    for column in FEATURE_REPORT_COLUMNS[1:]:
        values = pd.to_numeric(result[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            return None, f"Cột {column} có giá trị thiếu hoặc không phải số hợp lệ."
        result[column] = values
    return result, None


def build_cluster_summary(customers):
    """Calculate complete cluster statistics from validated customer rows."""
    grouped = customers.groupby("Cluster", sort=True)[list(RFM_COLUMNS)].agg(["mean", "median"])
    grouped.columns = [f"{name}_{stat}" for name, stat in grouped.columns]
    grouped.insert(0, "n_customers", customers.groupby("Cluster", sort=True).size())
    return grouped.reset_index()[list(SUMMARY_COLUMNS)]


def reconcile_cluster_summary(report, customers):
    """Use summary values when valid and fill absent clusters from customer data."""
    calculated = build_cluster_summary(customers)
    if report is None:
        return calculated, "Không dùng được cluster_summary.csv; thống kê được tính từ customer_clusters.csv."

    report = report.copy()
    if "Cluster" not in report.columns:
        unnamed = [column for column in report.columns if str(column).startswith("Unnamed:")]
        if unnamed:
            report = report.rename(columns={unnamed[0]: "Cluster"})
    missing = [column for column in SUMMARY_COLUMNS if column not in report.columns]
    if missing or report.empty:
        return calculated, "cluster_summary.csv thiếu dữ liệu hoặc cột cần thiết; thống kê được tính từ customer_clusters.csv."

    report = report[list(SUMMARY_COLUMNS)].copy()
    report["Cluster"] = pd.to_numeric(report["Cluster"], errors="coerce")
    if report["Cluster"].isna().any() or not np.isfinite(report["Cluster"]).all():
        return calculated, "cluster_summary.csv có mã cụm không hợp lệ; thống kê được tính từ customer_clusters.csv."
    if not np.equal(report["Cluster"], np.floor(report["Cluster"])).all() or report["Cluster"].duplicated().any():
        return calculated, "cluster_summary.csv có mã cụm trùng lặp hoặc không nguyên; thống kê được tính từ customer_clusters.csv."
    report["Cluster"] = report["Cluster"].astype(int)

    value_columns = [column for column in SUMMARY_COLUMNS if column != "Cluster"]
    for column in value_columns:
        report[column] = pd.to_numeric(report[column], errors="coerce")
    report_values = report[value_columns].to_numpy(dtype=float)
    if not np.isfinite(report_values).all():
        return calculated, "cluster_summary.csv có thống kê không hợp lệ; thống kê được tính từ customer_clusters.csv."

    actual_ids = set(calculated["Cluster"])
    report = report[report["Cluster"].isin(actual_ids)].set_index("Cluster")
    calculated = calculated.set_index("Cluster")
    missing_ids = sorted(actual_ids - set(report.index))
    for cluster_id in missing_ids:
        report.loc[cluster_id, :] = calculated.loc[cluster_id, value_columns]

    # The customer assignments are the source of truth for cluster size.
    report["n_customers"] = calculated["n_customers"]
    result = report.reset_index().sort_values("Cluster").reset_index(drop=True)
    if missing_ids:
        return result, "Một số cụm bị thiếu trong cluster_summary.csv; đã bổ sung thống kê từ customer_clusters.csv."
    return result[list(SUMMARY_COLUMNS)], None


def build_cluster_labels(summary):
    """Name clusters by relative median spend, without inferring VIP status."""
    if summary is None or summary.empty:
        return {}

    ordered = summary.sort_values(
        ["Monetary_median", "Frequency_median", "Recency_median", "Cluster"],
        ascending=[False, False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    count = len(ordered)
    labels = {}
    if count == 1:
        row = ordered.iloc[0]
        labels[int(row["Cluster"])] = f"Cụm {int(row['Cluster'])} ({int(row['n_customers']):,} khách)"
        return labels

    for index, row in ordered.iterrows():
        if index == 0:
            level = "Chi tiêu trung vị cao nhất"
        elif index == count - 1:
            level = "Chi tiêu trung vị thấp nhất"
        else:
            level = f"Mức chi tiêu trung vị thứ {index + 1}"
        cluster_id = int(row["Cluster"])
        labels[cluster_id] = f"{level} (Cụm {cluster_id}, {int(row['n_customers']):,} khách)"
    return labels


def validate_evaluation_report(data):
    """Return a numeric evaluation table or an explanatory validation error."""
    if data is None:
        return None, "Không có báo cáo đánh giá K-Means."
    missing = [column for column in EVALUATION_COLUMNS if column not in data.columns]
    if missing:
        return None, f"Báo cáo đánh giá thiếu cột bắt buộc: {', '.join(missing)}."
    if data.empty:
        return None, "Báo cáo đánh giá K-Means không có dòng dữ liệu."
    result = data[list(EVALUATION_COLUMNS)].copy()
    for column in EVALUATION_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        return None, "Báo cáo đánh giá K-Means có giá trị không hợp lệ."
    return result, None


def validate_model_results(data):
    """Validate the common rank-metric comparison CSV.

    Legacy ``model_metrics.csv`` uses different metrics and is intentionally
    not accepted as a four-rank model-comparison table.
    """
    if data is None:
        return None, "Chưa có bảng đánh giá chung cho CustomerRank."
    if data.empty:
        return None, "Bảng đánh giá chung không có dòng kết quả."
    missing = [column for column in MODEL_RESULT_COLUMNS if column not in data.columns]
    if missing:
        return None, f"Bảng đánh giá chung thiếu cột bắt buộc: {', '.join(missing)}."
    result = data[list(MODEL_RESULT_COLUMNS)].copy()
    if result["Model"].isna().any() or result["Model"].duplicated().any():
        return None, "Bảng đánh giá chung có tên mô hình thiếu hoặc trùng lặp."
    result["Model"] = result["Model"].astype(str)
    result["Status"] = result["Status"].fillna("").astype(str)
    for column in (*COMMON_METRIC_COLUMNS, "Training_Time", "Prediction_Time"):
        original = result[column]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid_text = original.notna() & original.astype(str).str.strip().ne("") & numeric.isna()
        if invalid_text.any():
            return None, f"Bảng đánh giá chung có giá trị không phải số trong cột {column}."
        result[column] = numeric
    completed = result["Status"].str.lower().eq("completed")
    for column in COMMON_METRIC_COLUMNS:
        values = result.loc[completed, column]
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            return None, f"Mô hình completed thiếu chỉ số hợp lệ trong cột {column}."
        if ((values < 0) | (values > 1)).any():
            return None, f"Chỉ số {column} phải nằm trong khoảng từ 0 đến 1."
    evaluation_ids = result.loc[completed, "Evaluation_Set_ID"].dropna().astype(str).unique()
    warning = None
    if len(evaluation_ids) > 1:
        warning = "Các kết quả dùng nhiều tập test khác nhau; không nên so sánh trực tiếp."
    elif completed.any() and result.loc[completed, "Evaluation_Set_ID"].fillna("").astype(str).str.strip().eq("").any():
        warning = "Thiếu Evaluation_Set_ID ở một số kết quả; không thể xác nhận chúng dùng chung tập test."
    return result, warning


def available_model_results(data):
    """Return completed ranking results keyed by the catalog display name."""
    if data is None or data.empty:
        return {}
    completed = data[data["Status"].str.lower() == "completed"]
    return {row["Model"]: row for _, row in completed.iterrows()}


def validate_test_predictions(data):
    """Validate saved holdout predictions without inferring rank from ClusterID."""
    required = {"CustomerID", "CustomerRank_true", "CustomerRank_predicted", "Cluster"}
    if data is None:
        return None, "Run hiện tại chưa lưu dự đoán test."
    if data.empty:
        return None, "Tệp dự đoán test không có dòng dữ liệu."
    missing = sorted(required - set(data.columns))
    if missing:
        return None, f"Tệp dự đoán test thiếu cột: {', '.join(missing)}."
    result = data.copy()
    if result["CustomerID"].isna().any():
        return None, "Tệp dự đoán có CustomerID bị thiếu."
    result["CustomerID"] = result["CustomerID"].map(_normalize_customer_id)
    if result["CustomerID"].duplicated().any():
        return None, "Tệp dự đoán có CustomerID trùng lặp."
    for column in ("CustomerRank_true", "CustomerRank_predicted"):
        result[column] = result[column].astype("string").str.strip()
        invalid = result[column].isna() | ~result[column].isin(RANK_ORDER)
        if invalid.any():
            return None, f"Tệp dự đoán có nhãn không hợp lệ trong {column}."
    clusters = pd.to_numeric(result["Cluster"], errors="coerce")
    if clusters.isna().any() or not np.isfinite(clusters).all() or not np.equal(clusters, np.floor(clusters)).all():
        return None, "Cột Cluster phải chứa mã cụm số nguyên hợp lệ."
    result["Cluster"] = clusters.astype(int)
    result = result.rename(columns={"Cluster": "ClusterID"})
    return result, None


def comparable_model_results(data):
    """Return completed rows on one verifiable evaluation set plus exclusions."""
    if data is None or data.empty:
        return data, [], "Chưa có kết quả đánh giá CustomerRank."
    completed = data[data["Status"].astype(str).str.lower().eq("completed")].copy()
    if completed.empty:
        return completed, [], "Chưa có mô hình completed để so sánh."
    ids = completed["Evaluation_Set_ID"].fillna("").astype(str).str.strip()
    if ids.eq("").any():
        excluded = completed.loc[ids.eq(""), "Model"].astype(str).tolist()
        completed = completed.loc[~ids.eq("")].copy()
    else:
        excluded = []
    if completed.empty:
        return completed, excluded, "Không có Evaluation_Set_ID hợp lệ để xác nhận cùng tập test."
    # Results are already ordered newest-first by load_ranking_results.
    reference_id = str(completed.iloc[0]["Evaluation_Set_ID"])
    same_set = completed[completed["Evaluation_Set_ID"].astype(str).eq(reference_id)].copy()
    other_models = completed.loc[~completed["Evaluation_Set_ID"].astype(str).eq(reference_id), "Model"].astype(str).tolist()
    excluded.extend(other_models)
    warning = None
    if excluded:
        warning = "Không đưa vào so sánh các mô hình thiếu mã tập test hoặc dùng tập test khác: " + ", ".join(dict.fromkeys(excluded)) + "."
    return same_set, list(dict.fromkeys(excluded)), warning


def validate_classification_predictions(data, model_name="Decision Tree"):
    """Validate holdout predictions for classification rank models."""
    required = {"CustomerID", "CustomerRank_true", "CustomerRank_predicted"}
    if data is None:
        return None, f"Run {model_name} chưa lưu dự đoán test."
    if data.empty:
        return None, f"Tệp dự đoán {model_name} không có dòng dữ liệu."
    missing = sorted(required - set(data.columns))
    if missing:
        return None, f"Tệp dự đoán {model_name} thiếu cột: {', '.join(missing)}."
    result = data.copy()
    if result["CustomerID"].isna().any():
        return None, f"Tệp dự đoán {model_name} có CustomerID bị thiếu."
    result["CustomerID"] = result["CustomerID"].map(_normalize_customer_id)
    if result["CustomerID"].duplicated().any():
        return None, f"Tệp dự đoán {model_name} có CustomerID trùng lặp."
    for column in ("CustomerRank_true", "CustomerRank_predicted"):
        result[column] = result[column].astype("string").str.strip()
        invalid = result[column].isna() | ~result[column].isin(RANK_ORDER)
        if invalid.any():
            return None, f"Tệp dự đoán {model_name} có nhãn không hợp lệ trong {column}."
    return result, None


def validate_dt_predictions(data):
    """Validate Decision Tree holdout predictions."""
    return validate_classification_predictions(data, model_name="Decision Tree")


def validate_rf_predictions(data):
    """Use the destination branch's common prediction contract."""
    return validate_classification_predictions(data, model_name="Random Forest")


def validate_gb_predictions(data):
    """Gradient Boosting predicts ranks directly, without synthetic cluster IDs."""
    return validate_classification_predictions(data, model_name="Gradient Boosting")


def load_gb_run(runs_dir):
    """Read one coherent Gradient Boosting run; never combine files across runs.

    Check saved metrics against the actual holdout predictions. The model file
    is not unpickled by the dashboard; only the trusted training/prediction
    workflow needs to deserialize estimators.
    """
    from src.train import _evaluation_set_id

    candidates = sorted(
        Path(runs_dir).glob("*/ranking_metrics.csv"),
        key=lambda path: path.stat().st_mtime, reverse=True,
    )
    for path in candidates:
        raw_metrics, _ = read_csv_report(path)
        identifies_gb = (
            raw_metrics is not None and "Model" in raw_metrics
            and raw_metrics["Model"].eq("Gradient Boosting").any()
        )
        try:
            metadata = json.loads((path.parent / "run_metadata.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            if identifies_gb:
                return None, None, path.parent, "Không đọc được thông tin kết quả Gradient Boosting."
            continue
        if not isinstance(metadata, dict) or metadata.get("model") != "Gradient Boosting":
            if identifies_gb:
                return None, None, path.parent, "Tên mô hình trong kết quả Gradient Boosting không khớp."
            continue

        def invalid(message):
            return metadata, None, path.parent, message

        raw_predictions, _ = read_csv_report(path.parent / "test_predictions.csv")
        predictions, error = validate_gb_predictions(raw_predictions)
        if error:
            return invalid(error)
        if metadata.get("model_type") != "Classification":
            return invalid("Loại mô hình Gradient Boosting phải là phân loại.")
        train_count = metadata.get("n_train_customers")
        if type(train_count) is not int or train_count < 1:
            return invalid("Số khách hàng huấn luyện Gradient Boosting không hợp lệ.")
        if metadata.get("n_test_customers") != len(predictions):
            return invalid("Số lượng dự đoán không khớp thông tin Gradient Boosting.")
        if metadata.get("feature_columns") != list(FEATURE_COLUMNS):
            return invalid("Danh sách đặc trưng Gradient Boosting không hợp lệ.")
        if metadata.get("evaluation_set_id") != _evaluation_set_id(raw_predictions["CustomerID"]):
            return invalid("Danh sách khách hàng kiểm tra Gradient Boosting không khớp.")
        thresholds = metadata.get("rank_thresholds")
        if not isinstance(thresholds, dict):
            return invalid("Thiếu ngưỡng phân hạng Gradient Boosting.")
        try:
            q50, q85 = float(thresholds["q50"]), float(thresholds["q85"])
            valid_thresholds = np.isfinite([q50, q85]).all() and 0 <= q50 <= q85
        except (KeyError, TypeError, ValueError):
            valid_thresholds = False
        if not valid_thresholds:
            return invalid("Ngưỡng phân hạng Gradient Boosting không hợp lệ.")
        metrics, _ = validate_model_results(raw_metrics)
        if metrics is None or len(metrics) != 1:
            return invalid("Chỉ số Gradient Boosting thiếu hoặc không hợp lệ.")
        row = metrics.iloc[0]
        if (
            row["Model"] != "Gradient Boosting" or row["ModelType"] != "Classification"
            or row["Status"].lower() != "completed"
            or row["Evaluation_Set_ID"] != metadata["evaluation_set_id"]
        ):
            return invalid("Chỉ số và thông tin lần chạy Gradient Boosting không khớp.")
        actual = evaluate_classification(predictions["CustomerRank_true"], predictions["CustomerRank_predicted"])
        if any(not np.isclose(row[key], actual[key], rtol=1e-9, atol=1e-12) for key in COMMON_METRIC_COLUMNS):
            return invalid("Chỉ số Gradient Boosting không khớp bảng dự đoán đã lưu.")
        try:
            distribution = metadata["test_rank_distribution"]
            if any(distribution[rank]["count"] != actual["true_class_counts"][rank] for rank in RANK_ORDER):
                return invalid("Phân bố hạng kiểm tra Gradient Boosting không khớp bảng dự đoán.")
        except (KeyError, TypeError):
            return invalid("Thiếu phân bố hạng kiểm tra Gradient Boosting.")
        if not (path.parent / "model.joblib").is_file():
            return invalid("Thiếu tệp mô hình Gradient Boosting đã huấn luyện.")
        return metadata, predictions, path.parent, None
    return None, None, None, None


def validated_feature_importances(metadata, model_name):
    """Only known tree estimators supply nonnegative, finite importances."""
    if model_name not in {"Decision Tree", "Random Forest", "Gradient Boosting", "Random Forest Regressor"}:
        return None
    if not isinstance(metadata, dict) or metadata.get("model") != model_name:
        return None
    records = metadata.get("feature_importances")
    if not isinstance(records, list):
        return None
    try:
        frame = pd.DataFrame(records)
        if not {"Feature", "Importance"}.issubset(frame.columns):
            return None
        if frame["Feature"].duplicated().any() or set(frame["Feature"]) != set(FEATURE_COLUMNS):
            return None
        frame["Importance"] = pd.to_numeric(frame["Importance"], errors="coerce")
        values = frame["Importance"].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            return None
    except (TypeError, ValueError):
        return None
    return frame[["Feature", "Importance"]]


def load_spend_regression_run(runs_dir, model_name):
    """Load the new regressors without confusing a forest regressor with a classifier.

    Validate labels against saved spend and train thresholds, and recompute
    both metric families. Never load pickles or fit anything in the dashboard.
    """
    from src.train import _evaluation_set_id

    if model_name not in {"Ridge Regression", "Random Forest Regressor"}:
        raise ValueError(f"Unsupported spend regression run: {model_name}")
    folders = {path.parent for pattern in ("*/run_metadata.json", "*/ranking_metrics.csv")
               for path in Path(runs_dir).glob(pattern)}
    folders = sorted(folders, key=lambda path: max(
        file.stat().st_mtime for file in path.iterdir() if file.name in {"run_metadata.json", "ranking_metrics.csv"}
    ), reverse=True)
    for folder in folders:
        raw_metrics, _ = read_csv_report(folder / "ranking_metrics.csv")
        identifies_model = raw_metrics is not None and "Model" in raw_metrics and raw_metrics["Model"].eq(model_name).any()
        try:
            metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            if identifies_model:
                return None, None, folder, f"Không đọc được thông tin kết quả {model_name}."
            continue
        if not isinstance(metadata, dict) or metadata.get("model") != model_name:
            if identifies_model:
                return None, None, folder, f"Tên mô hình trong kết quả {model_name} không khớp."
            continue

        def invalid(message):
            return metadata, None, folder, message

        if metadata.get("model_type") != "Regression" or metadata.get("target") != "FutureSpend":
            return invalid(f"Loại mô hình hoặc mục tiêu của {model_name} không hợp lệ.")
        if metadata.get("feature_columns") != list(FEATURE_COLUMNS):
            return invalid(f"Đặc trưng của {model_name} không hợp lệ.")
        raw, _ = read_csv_report(folder / "test_predictions.csv")
        predictions, error = validate_classification_predictions(raw, model_name)
        if error:
            return invalid(error)
        if not {"Spend_true", "Spend_predicted"}.issubset(predictions.columns):
            return invalid(f"Thiếu chi tiêu thực tế hoặc dự đoán của {model_name}.")
        for column in ("Spend_true", "Spend_predicted"):
            predictions[column] = pd.to_numeric(predictions[column], errors="coerce")
            values = predictions[column].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                return invalid(f"Chi tiêu thực tế hoặc dự đoán của {model_name} không hợp lệ.")
        if (
            type(metadata.get("n_train_customers")) is not int or metadata["n_train_customers"] < 1
            or type(metadata.get("n_test_customers")) is not int or metadata["n_test_customers"] != len(predictions)
            or metadata.get("evaluation_set_id") != _evaluation_set_id(raw["CustomerID"])
        ):
            return invalid(f"Khách hàng kiểm tra của {model_name} không khớp thông tin lần chạy.")
        if _run_comparison_signature(metadata, predictions) is None:
            return invalid(f"Thiếu ngưỡng phân hạng hoặc kỳ quan sát hợp lệ của {model_name}.")
        thresholds = metadata["rank_thresholds"]
        for spend_column, rank_column in (("Spend_true", "CustomerRank_true"), ("Spend_predicted", "CustomerRank_predicted")):
            ranks = assign_customer_rank(predictions[spend_column], thresholds["q50"], thresholds["q85"])
            if not np.array_equal(ranks.to_numpy(), predictions[rank_column].to_numpy()):
                return invalid(f"Hạng của {model_name} không khớp chi tiêu và ngưỡng huấn luyện.")
        metrics, _ = validate_model_results(raw_metrics)
        if metrics is None or len(metrics) != 1 or str(metrics.iloc[0]["Status"]).lower() != "completed":
            return invalid(f"Thiếu chỉ số phân hạng hợp lệ của {model_name}.")
        compared, _ = comparable_run_results(metrics, {model_name: (metadata, predictions)})
        if compared.empty:
            return invalid(f"Chỉ số phân hạng của {model_name} không khớp bảng dự đoán.")
        actual = evaluate_spend_regression(predictions["Spend_true"], predictions["Spend_predicted"], thresholds)
        saved = metadata.get("regression_metrics")
        if not isinstance(saved, dict):
            return invalid(f"Thiếu chỉ số hồi quy của {model_name}.")
        try:
            for key in ("MAE", "RMSE", "Median_AE", "R2", "Rank_Accuracy"):
                if actual[key] is None:
                    valid = key in saved and saved[key] is None
                else:
                    valid = np.isclose(float(saved[key]), actual[key], rtol=1e-9, atol=1e-9)
                if not valid:
                    return invalid(f"Chỉ số hồi quy của {model_name} không khớp bảng dự đoán.")
        except (KeyError, TypeError, ValueError):
            return invalid(f"Chỉ số hồi quy của {model_name} không hợp lệ.")
        if not (folder / "model.joblib").is_file():
            return invalid(f"Thiếu tệp mô hình {model_name} đã huấn luyện.")
        return metadata, predictions, folder, None
    return None, None, None, None


def comparable_run_results(results, runs):
    """Verify actual holdout labels and label/window rules, beyond the ID hash.

    ``runs`` maps each model to its metadata and saved predictions. Input
    results have already been filtered by ``comparable_model_results``.
    No thresholds are fitted and no model is changed here.
    """
    if results is None or results.empty:
        return results, []
    kept, excluded, reference = [], [], None
    for index, row in results.iterrows():
        metadata, predictions = runs.get(row["Model"], (None, None))
        signature = _run_comparison_signature(metadata, predictions)
        if signature is None or (reference is not None and signature != reference):
            excluded.append(row["Model"])
            continue
        if (
            metadata.get("model") != row["Model"]
            or metadata.get("model_type") != row["ModelType"]
            or metadata.get("evaluation_set_id") != row["Evaluation_Set_ID"]
            or metadata.get("n_test_customers") != len(predictions)
        ):
            excluded.append(row["Model"])
            continue
        actual = evaluate_classification(predictions["CustomerRank_true"], predictions["CustomerRank_predicted"])
        if any(not np.isclose(row[key], actual[key], rtol=1e-9, atol=1e-12) for key in COMMON_METRIC_COLUMNS):
            excluded.append(row["Model"])
            continue
        reference = signature
        kept.append(index)
    return results.loc[kept].copy(), excluded


def _run_comparison_signature(metadata, predictions):
    if not isinstance(metadata, dict):
        return None
    predictions, error = validate_classification_predictions(predictions)
    if error:
        return None
    try:
        thresholds = metadata["rank_thresholds"]
        q50, q85 = float(thresholds["q50"]), float(thresholds["q85"])
        start, end = pd.Timestamp(metadata["prediction_window_start"]), pd.Timestamp(metadata["observation_end"])
        if not np.isfinite([q50, q85]).all() or not 0 <= q50 <= q85 or pd.isna(start) or pd.isna(end) or end <= start:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    labels = tuple(sorted(zip(predictions["CustomerID"], predictions["CustomerRank_true"])))
    return start, end, q50, q85, labels


def _load_classification_run(runs_dir, model_name):
    """Load and validate the latest run artifacts for a classification model."""
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return None, None, None, None
    candidates = sorted(
        runs_dir.glob("*/ranking_metrics.csv"),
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
            return None, None, None, f"Không đọc được thông tin kết quả {model_name}."
        if not isinstance(metadata, dict) or metadata.get("model") != model_name:
            continue
        predictions_path = metrics_path.parent / "test_predictions.csv"
        if not predictions_path.is_file():
            return metadata, None, metrics_path.parent, f"Chưa có bảng dự đoán {model_name} để hiển thị."
        try:
            raw = pd.read_csv(predictions_path)
        except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError):
            return metadata, None, metrics_path.parent, f"Không đọc được bảng dự đoán {model_name}."
        predictions, error = validate_classification_predictions(raw, model_name=model_name)
        return metadata, predictions, metrics_path.parent, error
    return None, None, None, None


def load_logistic_regression_run(runs_dir):
    """Load and validate the latest Logistic Regression run artifacts."""
    return _load_classification_run(runs_dir, "Logistic Regression")


def load_dt_run(runs_dir):
    """Load and validate the latest Decision Tree run artifacts."""
    return _load_classification_run(runs_dir, "Decision Tree")


def load_rf_run(runs_dir):
    """Load and validate the latest Random Forest run artifacts."""
    return _load_classification_run(runs_dir, "Random Forest")


def load_knn_run(runs_dir):
    """Load and validate the latest KNN run artifacts."""
    return _load_classification_run(runs_dir, "KNN")


def load_svc_run(runs_dir):
    """Load and validate the latest SVC run artifacts."""
    return _load_classification_run(runs_dir, "SVC")


def _normalize_customer_id(value):
    text = str(value).strip()
    try:
        numeric = float(text)
    except ValueError:
        return text
    if np.isfinite(numeric) and numeric.is_integer():
        return str(int(numeric))
    return text
