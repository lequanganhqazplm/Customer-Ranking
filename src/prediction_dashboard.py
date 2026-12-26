"""Manual customer testing page; all input and results stay in session memory."""

import hashlib
import io

import pandas as pd
import streamlit as st

from src.feature_engineering import FEATURE_COLUMNS, RANK_ORDER
from src.dashboard_helpers import MODEL_CATALOG, RANK_DISPLAY_NAMES
from src.dashboard_ui import render_bar_chart, render_method_note, style_data_table
from src.dashboard_training import remember_upload
from src.inference import ACTUAL_RANK_COLUMN, load_trained_artifact, predict_customers
from src.model_selector import render_model_selector


MODEL_TYPE_LABELS = {
    "Clustering": "Phân cụm không giám sát",
    "Classification": "Phân loại có giám sát",
    "Regression": "Hồi quy",
}


INTEGER_COLUMNS = ("Recency", "Frequency", "TotalQuantity", "UniqueProducts")
FLOAT_COLUMNS = ("Monetary", "AvgOrderValue")


def normalize_customer_input_dtypes(frame):
    """Normalize customer editor columns to types compatible with NumberColumn."""
    normalized = frame.copy()
    for column in ("CustomerID", *FEATURE_COLUMNS):
        if column not in normalized:
            continue
        series = normalized[column]
        if column == "CustomerID":
            normalized[column] = series.astype("string")
            continue
        numeric = pd.to_numeric(series, errors="coerce")
        if column in INTEGER_COLUMNS:
            non_null = numeric.dropna()
            if non_null.empty:
                normalized[column] = pd.Series(pd.NA, index=normalized.index, dtype="Int64")
            elif (pd.notna(non_null) & (non_null % 1 == 0) & non_null.map(lambda v: abs(v) != float("inf"))).all():
                normalized[column] = numeric.round().astype("Int64")
            else:
                normalized[column] = numeric.astype("float64")
        else:
            normalized[column] = numeric.astype("float64")
    if ACTUAL_RANK_COLUMN in normalized:
        normalized[ACTUAL_RANK_COLUMN] = normalized[ACTUAL_RANK_COLUMN].astype("string")
    return normalized


def empty_customer_input():
    return pd.DataFrame({
        "CustomerID": pd.Series([pd.NA], dtype="string"),
        **{
            name: pd.Series([pd.NA], dtype="Int64")
            if name in INTEGER_COLUMNS
            else pd.Series([float("nan")], dtype="float64")
            for name in FEATURE_COLUMNS
        },
        ACTUAL_RANK_COLUMN: pd.Series([pd.NA], dtype="string"),
    })


def read_customer_csv(content):
    """Read an uploaded CSV in memory with normalized editable column types."""
    frame = pd.read_csv(
        io.BytesIO(content),
        dtype={"CustomerID": "string", ACTUAL_RANK_COLUMN: "string"},
        encoding="utf-8-sig",
    )
    # Optional columns remain editable even when the uploaded CSV omits them.
    for column in ("CustomerID", ACTUAL_RANK_COLUMN):
        if column not in frame:
            frame[column] = pd.Series(pd.NA, index=frame.index, dtype="string")
    return normalize_customer_input_dtypes(frame)


def render_prediction_page(runs_dir, model_display_names, feature_names, render_metric_cards,
                           *, render_training=None, new_runs_dir=None):
    if render_training is not None:
        st.markdown(
            '<div class="cr-mode-guide" role="note" aria-label="Phân biệt hai khu vực dữ liệu mới">'
            '<div class="cr-mode-card cr-mode-card--train">'
            '<span class="cr-mode-badge cr-mode-badge--train">1 · Huấn luyện</span><br>'
            '<strong>Huấn luyện mô hình</strong>'
            '<p>Dành cho CSV chứa lịch sử giao dịch thô, gồm nhiều hóa đơn; dùng để huấn luyện lại mô hình.</p>'
            '</div>'
            '<div class="cr-mode-card cr-mode-card--test">'
            '<span class="cr-mode-badge cr-mode-badge--test">2 · Kiểm thử</span><br>'
            '<strong>Chạy kiểm thử</strong>'
            '<p>Dành cho dữ liệu đã tổng hợp thành đặc trưng, mỗi dòng là một khách hàng; dùng mô hình đã huấn luyện để dự đoán hạng.</p>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        selected = render_training()
        st.markdown(
            '<div class="cr-area-divider" aria-hidden="true"><span>Chạy kiểm thử bằng mô hình đã huấn luyện</span></div>',
            unsafe_allow_html=True,
        )
    else:
        selector_display_names = dict(model_display_names)
        selector_display_names["K-Means"] = "K-Means"
        selected = render_model_selector(
            [model["name"] for model in MODEL_CATALOG], selector_display_names,
            {model["name"]: MODEL_TYPE_LABELS[model["type"]] for model in MODEL_CATALOG},
            label="Chọn mô hình kiểm thử", key="prediction_model",
        )
    with st.container(border=True, key="new_prediction_panel"):
        st.subheader("Chạy kiểm thử")
        st.caption(
            "Dành cho dữ liệu đã tổng hợp thành đặc trưng, mỗi dòng là một khách hàng; dùng mô hình đã huấn luyện để dự đoán hạng."
        )
        st.subheader("Cấu hình kiểm thử")
        artifact = None
        try:
            if new_runs_dir is not None:
                try:
                    artifact = load_trained_artifact(new_runs_dir, selected)
                except FileNotFoundError:
                    artifact = load_trained_artifact(runs_dir, selected)
            else:
                artifact = load_trained_artifact(runs_dir, selected)
            st.success(f"Sẵn sàng · artifact đã lưu cho {model_display_names[selected]}.")
        except (ValueError, FileNotFoundError) as exc:
            st.warning(str(exc))
            st.caption("Dùng khu vực Huấn luyện mô hình để tạo một lần chạy hợp lệ trước khi kiểm thử.")
        if artifact is not None:
            st.caption("Nguồn mô hình: " + ("dữ liệu mới" if new_runs_dir is not None and artifact.directory.parent == new_runs_dir else "dữ liệu được nạp sẵn"))
            thresholds = artifact.metadata["rank_thresholds"]
            st.caption(f"Ngưỡng phân hạng đi kèm artifact: P50 = £{float(thresholds['q50']):,.2f}; P85 = £{float(thresholds['q85']):,.2f}.")

        st.subheader("Nhập danh sách khách hàng")
        guide_column, upload_column = st.columns([1.3, 1], gap="large")
        with guide_column:
            st.markdown(
                '<div class="cr-callout"><strong>Mỗi hàng là một khách hàng.</strong>'
                '<ul><li>Nhập sáu đặc trưng lịch sử bằng đúng đơn vị của pipeline.</li>'
                '<li>CustomerID và hạng thực tế là tùy chọn; hạng thực tế chỉ dùng để đối chiếu.</li>'
                '<li>AvgOrderValue = Monetary / Frequency. Không nhập chi tiêu tương lai.</li></ul></div>',
                unsafe_allow_html=True,
            )
        with upload_column:
            upload = st.file_uploader(
                "Tải CSV để điền bảng", type=["csv"], key="prediction_csv",
                on_change=remember_upload, args=("prediction_csv", "saved_prediction_csv"),
            )
            st.caption("CSV được mở trong phiên hiện tại; bảng vẫn có thể chỉnh sửa thủ công.")
        source = empty_customer_input()
        editor_key = "prediction_editor_manual"
        upload_error = False
        saved_csv = st.session_state.get("saved_prediction_csv")
        if upload is not None or saved_csv:
            content = upload.getvalue() if upload is not None else saved_csv[1]
            if upload is None:
                st.caption(f"CSV đang dùng trong phiên: {saved_csv[0]}")
                if st.button("Dùng bảng nhập thủ công", key="clear_prediction_csv"):
                    st.session_state.pop("saved_prediction_csv", None)
                    st.rerun()
            editor_key = "prediction_editor_" + hashlib.sha256(content).hexdigest()[:16]
            try:
                source = read_customer_csv(content)
            except (OSError, UnicodeDecodeError, ValueError, pd.errors.ParserError) as exc:
                st.error(f"Không đọc được CSV: {exc}")
                upload_error = True
        render_method_note("Có thể gõ trực tiếp, dán từ Excel, hoặc thêm và xóa dòng. Bảng bắt đầu trống, không tự điền dữ liệu mẫu.")
        # The editor's widget state is read-only and is cleaned up when hidden.
        # Rehydrate its input from the last edited frame on returning to this screen.
        drafts = st.session_state.setdefault("customer_input_drafts", {})
        if (st.session_state.get("customer_editor_source_key") != editor_key
                or editor_key not in st.session_state):
            source = drafts.get(editor_key, source).copy()
            st.session_state["customer_editor_source"] = source
            st.session_state["customer_editor_source_key"] = editor_key
        else:
            source = st.session_state["customer_editor_source"]
        source = normalize_customer_input_dtypes(source)
        configuration = {
            "CustomerID": st.column_config.TextColumn(
                "CustomerID",
                help="Mã khách hàng, không đưa vào mô hình.",
            ),
            **{
                name: st.column_config.NumberColumn(
                    name,
                    help=feature_names[name],
                    format="%d" if name in INTEGER_COLUMNS else "%.2f",
                    **({"step": 1} if name in INTEGER_COLUMNS else {}),
                )
                for name in FEATURE_COLUMNS
            },
            ACTUAL_RANK_COLUMN: st.column_config.SelectboxColumn(
                ACTUAL_RANK_COLUMN,
                options=list(RANK_ORDER),
                required=False,
            ),
        }
        entered = st.data_editor(
            source,
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            height=340,
            column_config=configuration,
            key=editor_key,
        )
        drafts[editor_key] = entered.copy()
        signature = (selected, str(artifact.directory) if artifact else None,
                     artifact.version if artifact else None, entered.to_json(orient="split"), upload_error)
        previous = st.session_state.get("customer_prediction_result")
        if previous is not None and previous["signature"] != signature:
            st.session_state.pop("customer_prediction_result", None)
        _, run_column, _ = st.columns([1, 1, 1], gap="small")
        with run_column, st.container(key="new_prediction_action"):
            if st.button(
                "Chạy kiểm thử",
                disabled=artifact is None or upload_error,
                key="run_customer_prediction",
                type="primary",
            ):
                st.session_state.pop("customer_prediction_result", None)
                try:
                    output = predict_customers(artifact, entered)
                    st.session_state["customer_prediction_result"] = {"signature": signature, "output": output}
                except (ValueError, TypeError, KeyError) as exc:
                    st.error(f"Chưa thể dự đoán: {exc}")
    render_prediction_result(feature_names, render_metric_cards)


def render_prediction_result(feature_names, render_metric_cards):
    saved = st.session_state.get("customer_prediction_result")
    if saved is None:
        return
    output = saved["output"]
    predictions = output["predictions"]
    st.divider()
    st.subheader("Kết quả kiểm thử")
    st.success("Đã dự đoán bằng mô hình và các thành phần xử lý đã lưu.")
    st.metric("Tổng số khách hàng đã kiểm thử", f"{len(predictions):,}")
    counts = predictions["CustomerRank_predicted"].value_counts().reindex(RANK_ORDER, fill_value=0)
    distribution = pd.DataFrame({"Hạng khách hàng": [RANK_DISPLAY_NAMES[rank] for rank in RANK_ORDER], "Số khách hàng": counts.values})
    chart_column, distribution_column = st.columns([1.45, 1], gap="large")
    with chart_column:
        st.markdown("**Phân bố theo bốn hạng**")
        render_bar_chart(
            distribution,
            x_col="Hạng khách hàng",
            y_cols="Số khách hàng",
            colors="#4255FF",
            height=310,
            y_title="Số khách hàng",
            value_format=",.0f",
            label_max_chars=18,
        )
    with distribution_column:
        st.markdown("**Số lượng khách hàng**")
        st.dataframe(style_data_table(distribution), hide_index=True, width="stretch", height=310)
    view = predictions.copy()
    view["CustomerRank_predicted"] = view["CustomerRank_predicted"].map(RANK_DISPLAY_NAMES)
    if ACTUAL_RANK_COLUMN in view:
        view[ACTUAL_RANK_COLUMN] = view[ACTUAL_RANK_COLUMN].map(RANK_DISPLAY_NAMES)
    names = {**feature_names, "Spend_predicted": "Chi tiêu tương lai dự đoán (£)"}
    names.update({f"Probability_{rank}": f"Xác suất {RANK_DISPLAY_NAMES[rank]}" for rank in RANK_ORDER})
    st.subheader("Kết quả theo từng khách hàng")
    st.dataframe(style_data_table(view.rename(columns=names)), hide_index=True, width="stretch", height=440)
    download_column, _ = st.columns([1, 2.2])
    with download_column:
        st.download_button(
            "Tải kết quả CSV",
            predictions.to_csv(index=False).encode("utf-8-sig"),
            file_name="ket_qua_du_doan_khach_hang.csv",
            mime="text/csv",
            key="download_customer_predictions",
            use_container_width=True,
        )
    if output["metrics"] is not None:
        st.subheader("Đánh giá trên danh sách đã nhập")
        render_metric_cards(output["metrics"])
        st.caption("Chỉ số được tính từ hạng thực tế và dự đoán trên toàn bộ danh sách này; không thay thế kết quả tập kiểm tra đã lưu.")
    elif output["has_partial_labels"]:
        st.info("Chưa có đủ hạng thực tế cho toàn bộ danh sách; chỉ hiển thị dự đoán, chưa tính chỉ số đánh giá.")
    else:
        st.info("Không có hạng thực tế để đối chiếu; chỉ hiển thị dự đoán.")
    st.caption("Hạng dự đoán không phải kết luận chắc chắn về tương lai. Bronze (Đồng) tương ứng với không có chi tiêu dương trong kỳ dùng xây dựng nhãn; không có nghĩa khách hàng mất giá trị lâu dài.")
