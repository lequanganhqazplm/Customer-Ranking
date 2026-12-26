"""Validate new transaction data without fitting or changing saved artifacts."""

import io

import pandas as pd
import streamlit as st

from src.feature_engineering import FEATURE_COLUMNS, build_customer_dataset, split_customer_dataset
from src.preprocessing import clean_transactions


@st.cache_data(show_spinner=False)
def validate_training_csv(content, test_size, model_name, n_clusters=4, n_neighbors=5, random_state=42):
    """Require the existing pipeline's historical and future observation contract."""
    transactions = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    required = {"InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"}
    missing = required - set(transactions.columns)
    if missing:
        raise ValueError("CSV huấn luyện cần dữ liệu giao dịch, thiếu cột: " + ", ".join(sorted(missing)))
    cleaned = clean_transactions(transactions)
    dataset = build_customer_dataset(cleaned)
    train, test, _ = split_customer_dataset(dataset, test_size=test_size, random_state=random_state)
    if train.empty or test.empty:
        raise ValueError("Cần đủ khách hàng để tách tập huấn luyện và tập kiểm tra.")
    if train[list(FEATURE_COLUMNS)].isna().any().any():
        raise ValueError("Dữ liệu chưa có đủ sáu đặc trưng hợp lệ.")
    if model_name == "K-Means" and len(train) < n_clusters:
        raise ValueError("Số khách huấn luyện phải ít nhất bằng số cụm.")
    if model_name == "KNN" and len(train) < n_neighbors:
        raise ValueError("Số khách huấn luyện phải ít nhất bằng số láng giềng K.")
    if model_name in {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "KNN", "SVC"} and train["CustomerRank"].nunique() < 2:
        raise ValueError("Cần ít nhất hai hạng trong tập huấn luyện phân loại.")
    return transactions, len(train), len(test)


def remember_upload(widget_key, saved_key):
    upload = st.session_state.get(widget_key)
    st.session_state[saved_key] = (upload.name, upload.getvalue()) if upload is not None else None


def render_training_source(test_size, model_name, n_clusters, n_neighbors, random_state):
    st.info(
        "Bảng đặc trưng trong mục Nhập danh sách khách hàng dùng để dự đoán; hạng thực tế chỉ dùng đối chiếu. "
        "Để huấn luyện bằng pipeline hiện tại, tải CSV giao dịch có lịch sử và kỳ quan sát "
        "90 ngày tiếp theo để tạo đặc trưng và nhãn. Không huấn luyện từ dữ liệu chỉ có đặc trưng."
    )
    st.caption("Các cột cần có: InvoiceNo, StockCode, Quantity, InvoiceDate, UnitPrice, CustomerID.")
    upload = st.file_uploader(
        "CSV giao dịch để huấn luyện", type=["csv"], key="new_training_csv",
        on_change=remember_upload, args=("new_training_csv", "saved_training_csv"),
    )
    saved = st.session_state.get("saved_training_csv")
    content = upload.getvalue() if upload is not None else saved[1] if saved else None
    if content is None:
        return None, "Chưa có dữ liệu giao dịch đủ điều kiện huấn luyện."
    if upload is None and saved:
        st.caption(f"CSV đang dùng trong phiên: {saved[0]}")
        if st.button("Bỏ CSV huấn luyện đã lưu trong phiên", key="clear_training_csv"):
            st.session_state.pop("saved_training_csv", None)
            st.rerun()
    try:
        transactions, n_train, n_test = validate_training_csv(
            content, test_size, model_name, n_clusters, n_neighbors, random_state,
        )
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
        st.warning(f"Chưa đủ điều kiện huấn luyện: {exc}")
        return None, str(exc)
    st.success(f"Dữ liệu hợp lệ · {n_train:,} khách huấn luyện · {n_test:,} khách kiểm tra.")
    st.caption("Kết quả dữ liệu mới được lưu riêng, không trộn với dữ liệu nạp sẵn và bảng so sánh của dự án.")
    return transactions, None
