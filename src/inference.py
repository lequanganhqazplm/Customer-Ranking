"""Read-only inference on manually entered historical customer features."""

from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from src.evaluate import evaluate_classification
from src.feature_engineering import FEATURE_COLUMNS, RANK_ORDER, assign_customer_rank
from src.predict import predict_customer_rank


ACTUAL_RANK_COLUMN = "Hạng thực tế"
# Explicit identities prevent classifier/regressor artifacts being interchanged.
MODEL_SPECS = {
    "K-Means": ("Clustering", "src.models.kmeans_model", "KMeansRankClassifier", "sklearn.cluster", "KMeans"),
    "Logistic Regression": ("Classification", "src.models.train_logistic_regression", "LogisticRegressionRankClassifier", "sklearn.linear_model", "LogisticRegression"),
    "Decision Tree": ("Classification", "src.models.decision_tree_model", "DecisionTreeRankClassifier", "sklearn.tree", "DecisionTreeClassifier"),
    "Random Forest": ("Classification", "src.models.random_forest_model", "RandomForestRankClassifier", "sklearn.ensemble", "RandomForestClassifier"),
    "Gradient Boosting": ("Classification", "src.models.gradient_boosting_model", "GradientBoostingRankClassifier", "sklearn.ensemble", "GradientBoostingClassifier"),
    "KNN": ("Classification", "src.models.train_knn", "KNNRankClassifier", "sklearn.neighbors", "KNeighborsClassifier"),
    "SVC": ("Classification", "src.models.train_svc", "SVCRankClassifier", "sklearn.svm", "SVC"),
    "Linear Regression": ("Regression", "src.models.linear_regression_model", "LinearRegressionRankModel", "sklearn.linear_model", "LinearRegression"),
    "Ridge Regression": ("Regression", "src.models.ridge_regression_model", "RidgeRegressionRankModel", "sklearn.linear_model", "Ridge"),
    "Random Forest Regressor": ("Regression", "src.models.random_forest_regressor_model", "RandomForestRegressorRankModel", "sklearn.ensemble", "RandomForestRegressor"),
}


@dataclass
class TrainedArtifact:
    name: str
    model_type: str
    model: object
    metadata: dict
    directory: Path

    @property
    def version(self):
        return tuple((self.directory / name).stat().st_mtime_ns for name in ("model.joblib", "run_metadata.json"))


def _thresholds(metadata):
    try:
        q50, q85 = (float(metadata["rank_thresholds"][name]) for name in ("q50", "q85"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Artifact thiếu ngưỡng phân hạng từ tập huấn luyện.") from exc
    if not np.isfinite([q50, q85]).all() or not 0 <= q50 <= q85:
        raise ValueError("Ngưỡng phân hạng trong artifact không hợp lệ.")
    return q50, q85


def load_trained_artifact(runs_dir, model_name):
    """Load the newest matching local run, never a fallback from another model.

    Only project-produced model.joblib files are accepted; user uploads are
    CSV data, never pickle/model files. No training or file writes occur here.
    A broken latest matching run is reported instead of silently using an old run.
    """
    if model_name not in MODEL_SPECS:
        raise ValueError("Mô hình không thuộc danh sách 10 mô hình được hỗ trợ.")
    root = Path(runs_dir).resolve()
    folders = {p.parent for pattern in ("*/run_metadata.json", "*/ranking_metrics.csv") for p in root.glob(pattern)}
    folders = sorted(folders, key=lambda folder: max(
        p.stat().st_mtime_ns for p in folder.iterdir() if p.name in {"run_metadata.json", "ranking_metrics.csv"}
    ), reverse=True)
    for folder in folders:
        if not folder.resolve().is_relative_to(root):
            continue
        try:
            metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            try:
                metrics = pd.read_csv(folder / "ranking_metrics.csv")
            except (OSError, ValueError, pd.errors.ParserError):
                continue
            if "Model" in metrics and metrics["Model"].eq(model_name).any():
                raise ValueError(f"Không đọc được thông tin artifact {model_name}.")
            continue
        if not isinstance(metadata, dict) or metadata.get("model") != model_name:
            continue
        kind, module, class_name, estimator_module, estimator_name = MODEL_SPECS[model_name]
        if metadata.get("model_type") != kind:
            raise ValueError("Loại mô hình trong artifact không khớp lựa chọn.")
        q50, q85 = _thresholds(metadata)
        if "feature_columns" in metadata and metadata["feature_columns"] != list(FEATURE_COLUMNS):
            raise ValueError("Schema đặc trưng trong artifact không khớp pipeline hiện tại.")
        model_path = folder / "model.joblib"
        if not model_path.is_file() or not model_path.resolve().is_relative_to(root):
            raise ValueError(f"Chưa có tệp mô hình hợp lệ cho {model_name}. Hãy sang khu vực huấn luyện.")
        try:
            model = joblib.load(model_path)
            expected = getattr(import_module(module), class_name)
            if not isinstance(model, expected):
                raise ValueError("Tệp model không đúng lớp mô hình đã chọn.")
            names = getattr(model, "feature_names_in_", None)
            if names is None or tuple(names) != FEATURE_COLUMNS:
                raise ValueError("Đặc trưng đã fit không đúng thứ tự schema hiện tại.")
            estimator = getattr(model, "estimator_", None)
            if estimator is None:
                estimator = getattr(model, "model_", None)
            if not isinstance(estimator, getattr(import_module(estimator_module), estimator_name)):
                raise ValueError("Estimator bên trong artifact không đúng thuật toán.")
            check_is_fitted(estimator)
            scaled_models = {"K-Means", "Logistic Regression", "KNN", "SVC", "Linear Regression", "Ridge Regression"}
            if model_name in scaled_models:
                from sklearn.preprocessing import StandardScaler

                scaler = getattr(model, "scaler_", None)
                if not isinstance(scaler, StandardScaler):
                    raise ValueError("Artifact thiếu bộ chuẩn hóa đã huấn luyện.")
                check_is_fitted(scaler)
                if scaler.n_features_in_ != len(FEATURE_COLUMNS):
                    raise ValueError("Bộ chuẩn hóa không khớp số đặc trưng.")
            if kind == "Regression":
                saved = model.thresholds_
                if (saved.q50, saved.q85) != (q50, q85):
                    raise ValueError("Ngưỡng trong mô hình và metadata không khớp.")
                if metadata.get("target", "FutureSpend") != "FutureSpend":
                    raise ValueError("Target của mô hình hồi quy không phải FutureSpend.")
            if kind == "Clustering":
                mapping = {int(key): value for key, value in metadata["cluster_to_rank"].items()}
                if (metadata.get("cluster_mapping_strategy") != "train_rfm_percentile_composite"
                    or mapping != model.rank_mapper_.cluster_to_rank_
                    or set(mapping) != set(range(model.n_clusters))
                    or not set(mapping.values()).issubset(RANK_ORDER)):
                    raise ValueError("Artifact K-Means thiếu quy tắc ánh xạ hạng hợp lệ.")
        except Exception as exc:
            raise ValueError(f"Không thể dùng artifact {model_name}: {exc}") from exc
        return TrainedArtifact(model_name, kind, model, metadata, folder)
    raise FileNotFoundError(f"Chưa có artifact đã huấn luyện cho {model_name}. Hãy sang khu vực Huấn luyện mô hình từ UI.")


def validate_customer_input(data):
    """Separate features, optional IDs and optional evaluation-only labels."""
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Hãy nhập ít nhất một khách hàng.")
    if data.columns.duplicated().any():
        raise ValueError("Tên cột không được trùng nhau.")
    allowed = {*FEATURE_COLUMNS, "CustomerID", ACTUAL_RANK_COLUMN}
    extra = set(data.columns) - allowed
    missing = set(FEATURE_COLUMNS) - set(data.columns)
    if extra or missing:
        raise ValueError(f"Schema không hợp lệ. Cột thiếu: {', '.join(sorted(missing)) or 'không'}. "
                         f"Cột không được phép: {', '.join(sorted(extra)) or 'không'}.")
    rows = data.replace(r"^\s*$", pd.NA, regex=True).dropna(how="all").reset_index(drop=True)
    if rows.empty:
        raise ValueError("Hãy nhập ít nhất một khách hàng.")
    X = rows.loc[:, list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    for column in FEATURE_COLUMNS:
        values = X[column].to_numpy(dtype=float, na_value=np.nan)
        invalid = ~np.isfinite(values) | (values < 0 if column == "Recency" else values <= 0)
        if column in {"Recency", "Frequency", "UniqueProducts"}:
            invalid |= np.isfinite(values) & (values != np.floor(values))
        invalid |= rows[column].map(lambda value: isinstance(value, (bool, np.bool_))).to_numpy()
        if invalid.any():
            indexes = ", ".join(str(index + 1) for index in np.flatnonzero(invalid)[:5])
            raise ValueError(f"{column}: dữ liệu thiếu hoặc không hợp lệ tại dòng {indexes}. "
                             "Recency phải ≥ 0; các đặc trưng còn lại phải > 0; số ngày, hóa đơn và loại sản phẩm phải là số nguyên.")
    if not np.isclose(X["AvgOrderValue"], X["Monetary"] / X["Frequency"], rtol=1e-6, atol=0.01).all():
        raise ValueError("AvgOrderValue phải bằng Monetary / Frequency (cho phép làm tròn đến 0,01).")
    ids = rows.get("CustomerID", pd.Series(pd.NA, index=rows.index, dtype="string")).astype("string").str.strip()
    if ids.dropna().duplicated().any():
        raise ValueError("CustomerID đã nhập không được trùng nhau; có thể để trống nếu chưa có mã.")
    labels = rows.get(ACTUAL_RANK_COLUMN, pd.Series(pd.NA, index=rows.index, dtype="string")).astype("string").str.strip()
    bilingual = {"Diamond (Kim cương)": "Diamond", "Gold (Vàng)": "Gold", "Silver (Bạc)": "Silver", "Bronze (Đồng)": "Bronze"}
    labels = labels.replace(bilingual)
    if (labels.notna() & ~labels.isin(RANK_ORDER)).any():
        raise ValueError("Hạng thực tế chỉ nhận Diamond, Gold, Silver hoặc Bronze; để trống nếu chưa biết.")
    return X, ids, labels


def predict_customers(artifact, data):
    """Infer every row with saved preprocessing and thresholds; never fit."""
    X, ids, labels = validate_customer_input(data)
    result = X.copy()
    result.insert(0, "CustomerID", ids)
    model = artifact.model
    if artifact.model_type == "Regression":
        spend = np.asarray(model.predict(X), dtype=float)
        if spend.shape != (len(X),) or not np.isfinite(spend).all():
            raise ValueError("Mô hình trả về chi tiêu không hợp lệ.")
        spend = np.maximum(spend, 0.0)
        ranks = assign_customer_rank(spend, *_thresholds(artifact.metadata))
        result["Spend_predicted"] = spend
    elif artifact.model_type == "Clustering":
        output = model.predict_with_status(X)
        if output["unmapped_clusters"]:
            raise ValueError("Có cụm chưa được ánh xạ trong artifact đã lưu.")
        ranks = output["ranks"]
        result["ClusterID"] = output["clusters"]
    else:
        ranks = predict_customer_rank(model, X, "Classification")
    ranks = np.asarray(ranks, dtype=object)
    if ranks.shape != (len(X),) or pd.isna(ranks).any() or not set(ranks).issubset(RANK_ORDER):
        raise ValueError("Mô hình trả về hạng không hợp lệ.")
    result["CustomerRank_predicted"] = ranks
    if artifact.model_type == "Classification":
        probability_model = model
        if artifact.name == "Decision Tree":
            probability_model = model.estimator_  # This wrapper has no preprocessing.
        probability_enabled = artifact.name != "SVC" or model.probability
        if probability_enabled and callable(getattr(probability_model, "predict_proba", None)):
            probabilities = np.asarray(probability_model.predict_proba(X), dtype=float)
            classes = list(probability_model.classes_)
            if (probabilities.shape != (len(X), len(classes)) or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1.0) or not set(classes).issubset(RANK_ORDER)):
                raise ValueError("Mô hình trả về xác suất không hợp lệ.")
            for rank in RANK_ORDER:
                if rank in classes:
                    result[f"Probability_{rank}"] = probabilities[:, classes.index(rank)]
    metrics = None
    if labels.notna().any():
        result[ACTUAL_RANK_COLUMN] = labels
    if labels.notna().all():
        metrics = evaluate_classification(labels, ranks)
    return {"predictions": result, "metrics": metrics, "has_partial_labels": bool(labels.notna().any() and labels.isna().any())}
