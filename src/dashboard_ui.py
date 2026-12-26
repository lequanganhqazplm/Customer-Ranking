"""Shared visual system and academic explanations for the Streamlit dashboard."""

from html import escape

import altair as alt
import pandas as pd
import streamlit as st


THEME_CSS = """
<style>
  :root {
    --cr-ink: #282E3E; --cr-muted: #657087; --cr-line: #E3E6EF;
    --cr-navy: #282E3E; --cr-teal: #4255FF; --cr-paper: #FFFFFF;
  }
  html, body, [data-testid="stAppViewContainer"] {
    font-family: Inter, "Segoe UI", Arial, sans-serif;
    color: #30394B; font-size: 15px; line-height: 1.5;
  }
  [data-testid="stMarkdownContainer"] { color: #30394B; }
  [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {
    font-size: .95rem; line-height: 1.55;
  }
  [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
  [data-testid="stWidgetLabel"] { color: #30394B !important; font-size: .94rem !important; font-weight: 650 !important; }
  [data-testid="stCaptionContainer"] { color: #59657B; font-size: .86rem; line-height: 1.45; }
  html { scroll-behavior: smooth; }
  [data-testid="stAppViewContainer"] { background: #F6F7FB; }
  [data-testid="stHeader"] { display: none !important; }
  [data-testid="stToolbar"] { display: none; }
  [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
  .block-container { width: 100%; max-width: 1280px; margin-inline: auto; padding: 1rem 2rem 3rem; }
  #cr-page-top { scroll-margin-top: 7rem; }
  [data-testid="stElementContainer"]:has(#cr-page-top) { height: 0; margin: 0; }
  [data-testid="stLayoutWrapper"]:has(> .st-key-main_navigation) {
    position: sticky; top: 0; z-index: 50;
  }
  .st-key-main_navigation {
    background: #FFFFFF;
    border: 1px solid var(--cr-line); border-radius: 0 0 16px 16px;
    padding: .85rem 1.1rem; margin-bottom: .7rem;
    box-shadow: 0 3px 10px #282e3e06;
    overflow: visible !important;
  }
  .st-key-main_navigation [data-testid="stHorizontalBlock"],
  .st-key-main_navigation [data-testid="stColumn"],
  .st-key-main_navigation [data-testid="stVerticalBlock"],
  .st-key-main_navigation [data-testid="stLayoutWrapper"] {
    overflow: visible !important;
  }
  .cr-brand-link, .cr-brand-link:visited {
    display: flex; align-items: center; gap: .65rem; min-height: 44px;
    color: #282E3E !important; font-size: 1.13rem; font-weight: 750;
    text-decoration: none !important; line-height: 1.3;
  }
  .cr-brand-mark { background: #4255FF; color: white; border-radius: 10px;
    padding: .6rem; font-size: .8rem; letter-spacing: .02em; }
  .cr-brand-link:hover { color: #4255FF !important; }
  .cr-brand-link:focus-visible { outline: 2px solid #4255FF; outline-offset: 4px; }
  .st-key-main_navigation button { border: 0; border-radius: 9px; min-height: 44px; box-shadow: none; }
  .st-key-main_navigation button[kind="secondary"] { background: white; color: #657087; }
  .st-key-main_navigation button[kind="secondary"]:hover { background: #F0F2FF; color: #4255FF; }
  .st-key-main_navigation button[kind="primary"] { background: #EEF0FF; color: #3446E6; box-shadow: inset 0 -3px #4255FF; }
  .st-key-main_navigation button p { font-weight: 650; }
  .st-key-main_navigation button [data-testid="stMarkdownContainer"],
  .st-key-main_navigation button p { white-space: normal !important; overflow: visible; }
  .st-key-nav_ranking_dropdown_wrap {
    position: relative;
    overflow: visible !important;
  }
  .st-key-nav_ranking_dropdown_wrap > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
  }
  .st-key-nav_ranking_dropdown_wrap > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(> .st-key-nav_ranking_dropdown_menu) {
    height: 0 !important;
    min-height: 0 !important;
    overflow: visible !important;
    margin: 0 !important;
  }
.st-key-nav_ranking_dropdown_menu {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    min-width: 100%;
    box-sizing: border-box;
    padding: .45rem;
    padding-top: .55rem;
    background: #FFFFFF;
    border: 1px solid #D9DEEA;
    border-radius: 12px;
    box-shadow: 0 12px 28px #282E3E1E, 0 2px 6px #282E3E0D;
    z-index: 120;
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
    transform: translateY(-4px);
    transition: opacity .16s ease, transform .16s ease, visibility .16s ease;
  }
  .st-key-nav_ranking_dropdown_menu::before {
    content: "";
    position: absolute;
    top: -10px;
    left: 0;
    right: 0;
    height: 10px;
  }
  .st-key-nav_ranking_dropdown_menu > [data-testid="stVerticalBlock"] {
    gap: .25rem !important;
  }
  .st-key-nav_ranking_dropdown_wrap:hover .st-key-nav_ranking_dropdown_menu,
  .st-key-nav_ranking_dropdown_wrap:focus-within .st-key-nav_ranking_dropdown_menu {
    opacity: 1;
    visibility: visible;
    pointer-events: auto;
    transform: translateY(4px);
  }
  .st-key-nav_ranking_dropdown_menu button {
    min-height: 40px !important;
    padding: .5rem .8rem !important;
    border-radius: 8px !important;
    justify-content: flex-start !important;
    text-align: left !important;
    box-shadow: none !important;
  }
  .st-key-nav_ranking_dropdown_menu button > div {
    justify-content: flex-start !important;
    text-align: left !important;
  }
  .st-key-nav_ranking_dropdown_menu button p {
    font-size: .9rem !important;
    font-weight: 560 !important;
    text-align: left !important;
    white-space: normal !important;
  }
  .st-key-nav_ranking_dropdown_menu button[kind="secondary"] {
    background: #FFFFFF !important;
    color: #30394B !important;
  }
  .st-key-nav_ranking_dropdown_menu button[kind="secondary"]:hover {
    background: #F0F2FF !important;
    color: #3446E6 !important;
  }
  .st-key-nav_ranking_dropdown_menu button[kind="primary"] {
    background: #EEF0FF !important;
    color: #3446E6 !important;
    box-shadow: inset 3px 0 0 #4255FF, inset -3px 0 0 #4255FF !important;
  }
  .st-key-nav_ranking_dropdown_menu button[kind="primary"] p {
    font-weight: 700 !important;
  }
  .cr-page-head { display: flex; align-items: center; gap: 1rem; margin: .5rem 0 1rem; padding: .7rem 0; }
  .cr-page-icon { display: grid; place-items: center; width: 3rem; height: 3rem;
    flex: 0 0 3rem; color: #4255FF; background: #E9EDFF; border-radius: 12px; font-size: 1.45rem; }
  .cr-page-title { margin: 0; color: var(--cr-ink); font-size: 2rem; font-weight: 780; line-height: 1.2; letter-spacing: -.035em; }
  .cr-page-description { margin: .4rem 0 0; color: #59657B; font-size: .96rem; font-weight: 450; line-height: 1.5; }
  .cr-method-note { margin: .1rem 0 1rem; padding: .8rem 1rem; color: var(--cr-ink);
    background: #EEF5FF; border-left: 3px solid #98E3FF; border-right: 3px solid #98E3FF; border-radius: 8px; line-height: 1.5; }
  .cr-inline-label { color: #4D596F; font-size: .88rem; font-weight: 600; }
  .cr-callout { padding: 1rem 1.1rem; background: white; border: 1px solid var(--cr-line); border-radius: 12px; line-height: 1.55; }
  .cr-callout ul { margin: .5rem 0 0; padding-left: 1.2rem; }
  .cr-callout li + li { margin-top: .2rem; }
  [data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #D9DEEA; border-radius: 12px; padding: 1rem;
    box-shadow: 0 3px 10px #282E3E0D, 0 1px 2px #282E3E08; transition: box-shadow .18s ease, transform .18s ease; }
  [data-testid="stMetric"]:hover { box-shadow: 0 6px 16px #282E3E14, 0 2px 4px #282E3E0A; transform: translateY(-1px); }
  [data-testid="stMetricLabel"] { color: #46536A; font-size: .88rem; font-weight: 600; line-height: 1.35; min-height: 2.3em; }
  [data-testid="stMetricValue"] { color: #20283A; font-size: 1.8rem; font-weight: 760; line-height: 1.2; }
  h2 { color: #283247 !important; font-size: 1.38rem !important; font-weight: 720 !important; line-height: 1.3 !important; letter-spacing: -.018em; }
  h3 { color: #30394B !important; font-size: 1.13rem !important; font-weight: 700 !important; line-height: 1.35 !important; }
  h4 { color: #30394B !important; font-size: 1rem !important; font-weight: 680 !important; }
  [data-testid="stVerticalBlockBorderWrapper"] > div { border-color: var(--cr-line); border-radius: 14px; }
  .cr-mode-guide {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1rem; margin: .15rem 0 1.25rem;
  }
  .cr-mode-card {
    background: #FFFFFF; border: 1px solid var(--cr-line); border-radius: 12px;
    padding: .95rem 1.15rem; box-shadow: 0 2px 8px #282E3E08; line-height: 1.5;
  }
  .cr-mode-card--train { border-left: 4px solid #4255FF; border-right: 4px solid #4255FF; }
  .cr-mode-card--test { border-left: 4px solid #35A7C7; border-right: 4px solid #35A7C7; }
  .cr-mode-badge {
    display: inline-block; font-size: .72rem; font-weight: 700;
    letter-spacing: .04em; text-transform: uppercase;
    padding: .15rem .5rem; border-radius: 999px; margin-bottom: .35rem;
  }
  .cr-mode-badge--train { background: #EEF0FF; color: #3446E6; }
  .cr-mode-badge--test { background: #E9F7FC; color: #166B85; }
  .cr-mode-card strong { color: var(--cr-ink); font-size: .96rem; font-weight: 720; }
  .cr-mode-card p { margin: .25rem 0 0; color: #526076; font-size: .89rem; line-height: 1.48; }
  .cr-area-divider {
    display: flex; align-items: center; gap: .9rem;
    margin: 1.65rem 0 1.25rem; color: #657087;
    font-size: .78rem; font-weight: 680; letter-spacing: .05em; text-transform: uppercase;
  }
  .cr-area-divider::before, .cr-area-divider::after {
    content: ""; flex: 1; height: 1px; background: #D9DEEA;
  }
  .st-key-preloaded_training_panel, .st-key-new_training_panel, .st-key-new_prediction_panel {
    width: 100%; background: white;
  }
  .st-key-preloaded_training_panel [data-testid="stVerticalBlockBorderWrapper"] > div,
  .st-key-new_training_panel [data-testid="stVerticalBlockBorderWrapper"] > div,
  .st-key-new_prediction_panel [data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 1.5rem 1.75rem;
  }
  .st-key-preloaded_training_panel > [data-testid="stVerticalBlock"],
  .st-key-new_training_panel > [data-testid="stVerticalBlock"],
  .st-key-new_prediction_panel > [data-testid="stVerticalBlock"] { gap: 1.1rem; }
  .st-key-preloaded_training_panel h2, .st-key-new_training_panel h2,
  .st-key-new_prediction_panel h2 { margin-bottom: .15rem; }
  .st-key-new_training_panel,
  .st-key-new_prediction_panel {
    border-color: #D9DEEA !important;
    border-radius: 14px !important;
    padding: 1.5rem 1.75rem !important;
    gap: 1.1rem !important;
  }
  .st-key-new_training_panel [data-testid="stVerticalBlockBorderWrapper"] > div,
  .st-key-new_prediction_panel [data-testid="stVerticalBlockBorderWrapper"] > div {
    border-color: #D9DEEA;
  }
  .st-key-new_training_panel { border-top: 3px solid #4255FF !important; }
  .st-key-new_prediction_panel { border-top: 3px solid #35A7C7 !important; }
  .st-key-new_training_panel > [data-testid="stElementContainer"]:first-of-type [data-testid="stHeading"] h3,
  .st-key-new_prediction_panel > [data-testid="stElementContainer"]:first-of-type [data-testid="stHeading"] h3 {
    font-size: 1.55rem !important;
    font-weight: 780 !important;
    line-height: 1.25 !important;
    letter-spacing: -.02em !important;
  }
  .st-key-new_training_panel > [data-testid="stElementContainer"]:first-of-type [data-testid="stHeading"] h3 {
    color: #3446E6 !important;
  }
  .st-key-new_prediction_panel > [data-testid="stElementContainer"]:first-of-type [data-testid="stHeading"] h3 {
    color: #166B85 !important;
  }
  .st-key-preloaded_model_selector, .st-key-new_model_selector {
    width: 100%; padding: .25rem 0 .5rem;
  }
.st-key-preloaded_model_selector [data-testid="stCaptionContainer"],
  .st-key-new_model_selector [data-testid="stCaptionContainer"] {
    margin: 0;
    padding-top: 1.25rem;
    color: #172B4D !important;
    font-size: 1rem !important;
    line-height: 1.5;
  }
  .st-key-preloaded_model_selector [data-testid="stCaptionContainer"] p,
  .st-key-new_model_selector [data-testid="stCaptionContainer"] p {
    margin: 0;
    color: #172B4D !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
  }
  .st-key-preloaded_train_action, .st-key-new_train_action, .st-key-new_prediction_action {
    width: fit-content; max-width: 100%; margin-inline: auto;
  }
  .st-key-preloaded_training_panel [data-testid="stButton"] button,
  .st-key-new_training_panel [data-testid="stButton"] button {
    display: block; min-width: 220px; margin-inline: auto;
  }
  .st-key-new_prediction_action [data-testid="stButton"] button {
    display: block; min-width: 170px; width: auto; padding-inline: 1.5rem; margin-inline: auto;
  }
  .st-key-new_prediction_action [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:not(:disabled) [data-testid="stMarkdownContainer"],
  .st-key-new_prediction_action [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:not(:disabled) p,
  .st-key-new_prediction_action [data-testid="stButton"] button[kind="primary"]:not(:disabled) [data-testid="stMarkdownContainer"],
  .st-key-new_prediction_action [data-testid="stButton"] button[kind="primary"]:not(:disabled) p {
    color: #FFFFFF !important;
  }
  .st-key-preloaded_model_selector [data-testid="stWidgetLabel"],
  .st-key-new_model_selector [data-testid="stWidgetLabel"] {
    width: 100%;
    justify-content: center !important;
    text-align: center !important;
    margin-bottom: .35rem;
  }
  .st-key-preloaded_model_selector [data-testid="stWidgetLabel"] p,
  .st-key-new_model_selector [data-testid="stWidgetLabel"] p {
    color: #172B4D;
    font-size: 1.08rem;
    font-weight: 750;
    text-align: center !important;
    width: 100%;
  }
  .st-key-preloaded_model_selector [role="combobox"],
  .st-key-new_model_selector [role="combobox"],
  .st-key-preloaded_model_selector [data-baseweb="select"] input,
  .st-key-new_model_selector [data-baseweb="select"] input {
    color: var(--cr-ink);
    font-size: 1rem;
    caret-color: transparent !important;
    user-select: none !important;
    -webkit-user-select: none !important;
    cursor: pointer !important;
    text-align: center !important;
  }
  .st-key-preloaded_model_selector [data-baseweb="select"] > div > div:first-child,
  .st-key-new_model_selector [data-baseweb="select"] > div > div:first-child {
    justify-content: center !important;
    text-align: center !important;
  }
  .st-key-preloaded_model_selector [role="group"]:has([role="combobox"]),
  .st-key-new_model_selector [role="group"]:has([role="combobox"]) {
    min-height: 48px;
    border: 1px solid var(--cr-line);
    border-radius: 8px;
    cursor: pointer !important;
    user-select: none !important;
  }
  [data-baseweb="popover"] [role="listbox"] [role="option"] {
    justify-content: center !important;
    text-align: center !important;
  }
  .st-key-preloaded_model_selector h3, .st-key-new_model_selector h3 {
    overflow-wrap: anywhere; line-height: 1.5;
  }
  .st-key-preloaded_training_panel h4, .st-key-new_training_panel h4 { font-size: 1rem; }
  .st-key-preloaded_model_parameters, .st-key-new_model_parameters {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem;
  }
  .st-key-preloaded_model_parameters > :first-child,
  .st-key-new_model_parameters > :first-child { grid-column: 1 / -1; }
  @media (max-width: 700px) {
    .cr-mode-guide { grid-template-columns: minmax(0, 1fr); }
    .st-key-new_training_panel,
    .st-key-new_prediction_panel { padding: 1rem !important; }
    .st-key-preloaded_training_panel [data-testid="stVerticalBlockBorderWrapper"] > div,
    .st-key-new_training_panel [data-testid="stVerticalBlockBorderWrapper"] > div,
    .st-key-new_prediction_panel [data-testid="stVerticalBlockBorderWrapper"] > div { padding: 1rem; }
    .st-key-preloaded_training_panel [data-testid="stHorizontalBlock"],
    .st-key-new_training_panel [data-testid="stHorizontalBlock"],
    .st-key-new_prediction_panel [data-testid="stHorizontalBlock"] { flex-direction: column; }
    .st-key-preloaded_training_panel [data-testid="stColumn"],
    .st-key-new_training_panel [data-testid="stColumn"],
    .st-key-new_prediction_panel [data-testid="stColumn"] { width: 100%; flex: 1 1 100%; }
    .st-key-preloaded_model_selector [data-testid="stCaptionContainer"],
    .st-key-new_model_selector [data-testid="stCaptionContainer"] { padding-top: .25rem; }
    .st-key-preloaded_model_parameters, .st-key-new_model_parameters { grid-template-columns: minmax(0, 1fr); }
  }
  [data-testid="stDataFrame"] { border: 1px solid #D9DEEA; border-radius: 12px; overflow: hidden; background: #FFFFFF; box-shadow: 0 2px 8px #282E3E0A; }
  [data-testid="stVegaLiteChart"] { border-radius: 12px; overflow: hidden; }
  [data-testid="stDataFrame"] [data-testid="glideDataEditor"] { font-size: .9rem; }
  @media (max-width: 900px) {
    .block-container { padding: .5rem 1rem 2rem; }
    .st-key-main_navigation [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .35rem; }
    .st-key-main_navigation [data-testid="stColumn"] { min-width: 0; flex: 1 1 28%; }
    .st-key-main_navigation [data-testid="stColumn"]:first-child { flex: 1 0 100%; }
    .st-key-main_navigation button p { font-size: .8rem; }
    .st-key-main_navigation { padding: .6rem; }
    .cr-page-title { font-size: 1.55rem !important; }
    .cr-page-description { font-size: .9rem; }
  }
  @media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
</style>
"""


PAGE_ICONS = {
    "Tổng quan": "▦",
    "Phân hạng khách hàng": "◉",
    "Bảng so sánh mô hình": "⇄",
    "Dữ liệu khách hàng": "▤",
    "Kiểm thử và dự đoán khách hàng": "⌁",
}


MODEL_LESSONS = {
    "K-Means": {
        "principle": "K-Means (K-trung bình) gom các hồ sơ khách hàng đã chuẩn hóa quanh các tâm cụm. Sau khi tạo cụm, hệ thống xếp hạng cụm bằng điểm tổng hợp chỉ dùng dữ liệu huấn luyện: phân vị Monetary (chi tiêu), Frequency (tần suất mua) và Recency đảo chiều (độ mới của lần mua).",
        "purpose": "Khám phá các nhóm khách hàng có hành vi tương tự, sau đó gắn thứ tự giá trị kinh doanh dễ giải thích cho từng cụm.",
        "strengths": "Tạo các nhóm gọn và cung cấp hồ sơ đặc trưng của từng cụm để trao đổi với người dùng nghiệp vụ.",
        "limitations": "Kết quả phụ thuộc số cụm, cách chuẩn hóa và khởi tạo tâm. Quy tắc đổi cụm thành hạng được suy ra riêng từ dữ liệu huấn luyện; K-Means không học trực tiếp nhãn hạng.",
    },
    "Logistic Regression": {
        "principle": "Bộ phân loại tuyến tính ước lượng xác suất của từng hạng từ sáu đặc trưng lịch sử đã chuẩn hóa, rồi dự đoán trực tiếp một trong bốn hạng.",
        "purpose": "Làm mô hình phân loại có giám sát tương đối đơn giản để dự đoán trực tiếp bốn hạng khách hàng.",
        "strengths": "Huấn luyện nhanh; có thể xem hệ số theo lớp và xác suất dự đoán để hiểu mô hình.",
        "limitations": "Ranh giới phân lớp tuyến tính có thể bỏ lỡ các tương tác phức tạp trong hành vi khách hàng.",
    },
    "Decision Tree": {
        "principle": "Cây lần lượt chia miền giá trị của các đặc trưng để giảm độ lẫn giữa các hạng; mỗi nút lá đưa ra một hạng dự đoán.",
        "purpose": "Rút ra các quy tắc ngưỡng dễ đọc từ đặc trưng lịch sử của khách hàng.",
        "strengths": "Biểu diễn được quy tắc phi tuyến và có thể giải thích như chuỗi câu hỏi rẽ nhánh.",
        "limitations": "Một cây đơn lẻ có thể nhạy với mẫu huấn luyện và quá khớp nếu không giới hạn độ phức tạp phù hợp.",
    },
    "Random Forest": {
        "principle": "Nhiều cây quyết định được huấn luyện trên các mẫu bootstrap và tập con đặc trưng ngẫu nhiên; dự đoán cuối cùng được tổng hợp từ phiếu bầu của các cây.",
        "purpose": "Dự đoán hạng, đồng thời nắm bắt hành vi phi tuyến và tương tác giữa các đặc trưng.",
        "strengths": "Việc tổng hợp nhiều cây thường giảm độ biến động so với một cây và xử lý được nhiều kiểu tương tác.",
        "limitations": "Khó diễn giải hơn một cây đơn; mức độ quan trọng của đặc trưng không chứng minh quan hệ nhân quả.",
    },
    "Gradient Boosting": {
        "principle": "Các cây quyết định nông được thêm lần lượt; mỗi cây mới giúp giảm hàm mất mát nhiều lớp hiện tại trên tập huấn luyện.",
        "purpose": "Xây dựng bộ phân loại có giám sát, cải thiện ranh giới dự đoán qua từng giai đoạn.",
        "strengths": "Có thể mô hình hóa quan hệ phi tuyến và tương tác bằng các cây gọn.",
        "limitations": "Kết quả nhạy với tốc độ học, độ sâu cây và số giai đoạn tăng cường; quá trình huấn luyện diễn ra tuần tự.",
    },
    "KNN": {
        "principle": "Với mỗi khách hàng, thuật toán tìm các hồ sơ huấn luyện gần nhất trong không gian đặc trưng đã chuẩn hóa và lấy hạng của họ bỏ phiếu.",
        "purpose": "Dự đoán hạng dựa trên những khách hàng lân cận có hành vi mua lịch sử tương tự.",
        "strengths": "Đơn giản, dựa trên vùng lân cận và biểu diễn được ranh giới phi tuyến mà không cần khớp hàm quyết định tham số.",
        "limitations": "Khoảng cách phụ thuộc vào chuẩn hóa và số láng giềng; dự đoán tốn thêm thời gian khi tập huấn luyện lớn.",
    },
    "SVC": {
        "principle": "SVC (phân loại véc-tơ hỗ trợ) tìm ranh giới có lề phân tách các hạng; lần chạy hiện tại dùng đặc trưng đã chuẩn hóa và hàm nhân được cấu hình.",
        "purpose": "Phân loại khách hàng khi ranh giới dựa trên lề phù hợp với không gian sáu đặc trưng.",
        "strengths": "Hàm nhân có thể tạo ranh giới phi tuyến hiệu quả và thường phù hợp với tập đặc trưng gọn.",
        "limitations": "Kết quả phụ thuộc hàm nhân và mức điều chuẩn. Cấu hình hiện tại không cung cấp xác suất dự đoán.",
    },
    "Linear Regression": {
        "principle": "Bình phương tối thiểu thông thường (OLS) dự đoán FutureSpend (chi tiêu tương lai) từ đặc trưng lịch sử đã chuẩn hóa. Dự đoán âm được đưa về 0, sau đó đổi thành hạng bằng các ngưỡng lưu từ tập huấn luyện.",
        "purpose": "Ước lượng số tiền chi tiêu trước, rồi chuyển số tiền đó thành một trong bốn hạng khách hàng.",
        "strengths": "Hệ số đã khớp cho phép xem chiều và mức độ liên hệ tuyến tính giữa đặc trưng với kết quả.",
        "limitations": "Quan hệ tuyến tính có thể không mô tả được kiểu chi tiêu phi tuyến; hệ số phản ánh liên hệ, không khẳng định nguyên nhân.",
    },
    "Ridge Regression": {
        "principle": "Ridge dự đoán FutureSpend bằng phạt L2 để thu nhỏ hệ số. Bộ chuẩn hóa và mô hình đã lưu được áp dụng; sau đó ngưỡng chỉ lấy từ dữ liệu huấn luyện đổi mức chi tiêu thành hạng.",
        "purpose": "Dùng mô hình chi tiêu tuyến tính có điều chuẩn trước khi gán hạng.",
        "strengths": "Điều chuẩn có thể làm hệ số ổn định hơn khi các đặc trưng tương quan, đồng thời giữ mô hình tuyến tính gọn.",
        "limitations": "Mô hình vẫn giả định quan hệ chi tiêu tuyến tính; độ lớn hệ số phụ thuộc cách chuẩn hóa và alpha đã lưu.",
    },
    "Random Forest Regressor": {
        "principle": "Một tập hợp cây hồi quy ước lượng FutureSpend bằng cách tổng hợp dự đoán từ các cây. Giá trị được đưa về tối thiểu 0 rồi đổi thành hạng bằng ngưỡng lưu từ tập huấn luyện.",
        "purpose": "Ước lượng chi tiêu bằng quy tắc cây phi tuyến, sau đó chuyển số tiền thành hạng.",
        "strengths": "Nắm bắt được ảnh hưởng phi tuyến và tương tác mà không yêu cầu chuẩn hóa đặc trưng.",
        "limitations": "Khó diễn giải hơn mô hình tuyến tính và thường không ngoại suy vượt xa các mẫu trong dữ liệu huấn luyện.",
    },
}


def apply_dashboard_theme():
    """Apply custom styling to stable, app-owned visual components."""
    st.html(THEME_CSS)


MAIN_PAGES = ("Tổng quan", "Phân hạng khách hàng", "Bảng so sánh mô hình")
RANKING_SOURCES = ("Phân hạng từ dữ liệu được nạp sẵn", "Phân hạng từ dữ liệu mới")


def preserve_workspace_state():
    """Detach persistent widget values from Streamlit's hidden-widget cleanup."""
    active_workspace = None
    if st.session_state.get("selected_page") == "Phân hạng khách hàng":
        source = st.session_state.get("ranking_source", RANKING_SOURCES[0])
        active_workspace = "new" if source == RANKING_SOURCES[1] else "preloaded"

    for key in list(st.session_state):
        if (key in {"ui_page_model", "prediction_model", "ranking_source", "comparison_metric"}
                or key.startswith(("preloaded_train_", "new_train_", "customer_filter_"))):
            if not key.endswith("_button"):
                if active_workspace and key.startswith(f"{active_workspace}_train_"):
                    continue
                st.session_state[key] = st.session_state[key]


def render_top_navigation():
    selected = st.session_state.get("selected_page", MAIN_PAGES[0])
    if selected not in MAIN_PAGES:
        selected = MAIN_PAGES[0]
    ranking_source = st.session_state.get("ranking_source", RANKING_SOURCES[0])
    if ranking_source not in RANKING_SOURCES:
        ranking_source = RANKING_SOURCES[0]
    st.markdown('<div id="cr-page-top"></div>', unsafe_allow_html=True)
    with st.container(key="main_navigation"):
        brand, *tabs = st.columns([1.35, .7, 1.15, 1.15], gap="small", vertical_alignment="center")
        with brand:
            st.markdown(
                '<a class="cr-brand-link" href="#cr-page-top" target="_self" '
                'aria-label="Phân hạng khách hàng — về đầu trang hiện tại">'
                '<span class="cr-brand-mark" aria-hidden="true">CR</span>Phân hạng khách hàng</a>',
                unsafe_allow_html=True,
            )
        for column, page in zip(tabs, MAIN_PAGES):
            if page == "Phân hạng khách hàng":
                with column, st.container(key="nav_ranking_dropdown_wrap"):
                    st.button(
                        "Phân hạng khách hàng", key=f"nav_{page}", width="stretch",
                        type="primary" if selected == page else "secondary",
                        on_click=_select_page, args=(page,),
                    )
                    with st.container(key="nav_ranking_dropdown_menu"):
                        for idx, source in enumerate(RANKING_SOURCES):
                            is_active = selected == "Phân hạng khách hàng" and ranking_source == source
                            st.button(
                                source,
                                key=f"nav_rank_source_{idx}",
                                width="stretch",
                                type="primary" if is_active else "secondary",
                                on_click=_select_ranking_source,
                                args=(source,),
                            )
            else:
                column.button(
                    page, key=f"nav_{page}", width="stretch",
                    type="primary" if selected == page else "secondary",
                    on_click=_select_page, args=(page,),
                )
    return selected


def _select_page(page):
    st.session_state["selected_page"] = page


def _select_ranking_source(source):
    st.session_state["selected_page"] = "Phân hạng khách hàng"
    st.session_state["ranking_source"] = source


def render_page_header(title, description):
    """Render one clear, consistent heading for a dashboard area."""
    icon = PAGE_ICONS.get(title, "◈")
    st.markdown(
        '<header class="cr-page-head">'
        f'<div class="cr-page-icon" aria-hidden="true">{escape(icon)}</div>'
        '<div>'
        f'<h1 class="cr-page-title">{escape(str(title))}</h1>'
        f'<p class="cr-page-description">{escape(str(description or ""))}</p>'
        '</div></header>',
        unsafe_allow_html=True,
    )


def render_method_note(text):
    st.markdown(f'<div class="cr-method-note">{escape(str(text))}</div>', unsafe_allow_html=True)


def style_data_table(frame):
    """Give Streamlit dataframes a light, legible header and subtle row stripes."""
    if frame is None or frame.empty:
        return frame
    def stripe(row):
        position = frame.index.get_loc(row.name)
        color = "#F7F8FC" if position % 2 else "#FFFFFF"
        return [f"background-color: {color}"] * len(row)

    styled = (
        frame.style
        .set_table_styles([
            {"selector": "th", "props": [
                ("background-color", "#E9EDF6"), ("color", "#263248"),
                ("font-weight", "700"), ("border-bottom", "1px solid #C9D1E0"),
                ("white-space", "normal"), ("line-height", "1.3"),
                ("font-size", ".86rem"), ("text-align", "center"),
                ("padding", ".65rem .5rem"), ("overflow-wrap", "anywhere"),
            ]},
            {"selector": "td", "props": [
                ("color", "#30394B"), ("border-bottom", "1px solid #E7EAF1"),
                ("font-size", ".9rem"), ("padding", ".55rem .5rem"),
                ("white-space", "normal"), ("overflow-wrap", "anywhere"),
            ]},
            {"selector": "table", "props": [
                ("background-color", "#FFFFFF"), ("width", "100%"),
                ("table-layout", "fixed"), ("border-collapse", "collapse"),
            ]},
            {"selector": "th.row_heading, th.blank", "props": [("display", "none"), ("width", "0")]},
        ], overwrite=False)
        .apply(stripe, axis=1)
    )
    numeric_columns = [column for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column])]
    if numeric_columns:
        styled = styled.set_properties(subset=numeric_columns, **{
            "text-align": "right", "font-variant-numeric": "tabular-nums", "width": "13%",
        })
    if "Mô hình" in frame.columns:
        styled = styled.set_properties(subset=["Mô hình"], **{
            "text-align": "left", "white-space": "normal", "overflow-wrap": "anywhere", "width": "35%",
        })
    return styled.format(precision=3, thousands=",")


def wrap_axis_label(text, max_chars=16):
    """Split long labels into balanced horizontal lines for Vega-Lite axes."""
    words = str(text).split()
    if len(str(text)) <= max_chars or len(words) <= 1:
        return str(text)
    lines = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _horizontal_y_axis(title=None, label_font_size=11):
    """Return a Y-axis config whose tick labels and optional title stay horizontal."""
    if title:
        return alt.Axis(
            title=title,
            titleAngle=0,
            titleAlign="left",
            titleAnchor="start",
            titleBaseline="bottom",
            titleX=0,
            titleY=-10,
            titleFontSize=11,
            titleFontWeight="normal",
            labelAngle=0,
            labelFontSize=label_font_size,
        )
    return alt.Axis(title=None, labelAngle=0, labelFontSize=label_font_size)


def render_bar_chart(
    data: pd.DataFrame,
    x_col: str,
    y_cols: str | list[str],
    *,
    colors: str | list[str] = "#4255FF",
    height: int = 320,
    y_title: str | None = None,
    value_format: str = ",.2f",
    sort_order: list[str] | None = None,
    label_max_chars: int = 16,
    label_limit: int = 135,
    label_font_size: int = 11,
    show_legend: bool = True,
):
    """Render a bar chart with strictly horizontal, centered X/Y labels."""
    frame = data.copy().reset_index(drop=True)
    x_order = [str(v) for v in (sort_order if sort_order is not None else frame[x_col].tolist())]
    wrapped_map = {str(v): wrap_axis_label(v, label_max_chars) for v in x_order}
    max_lines = max((len(v) if isinstance(v, list) else 1) for v in wrapped_map.values()) if wrapped_map else 1
    bottom_pad = 16 + (max_lines - 1) * 14
    top_pad = 26 if y_title else 12

    if isinstance(y_cols, str):
        plot_df = frame[[x_col, y_cols]].copy()
        plot_df["_label"] = plot_df[x_col].astype(str)
        plot_df["_value"] = pd.to_numeric(plot_df[y_cols], errors="coerce")
        bar_color = colors if isinstance(colors, str) else colors[0]
        label_expr = _vega_wrap_expr(wrapped_map)
        chart = (
            alt.Chart(plot_df)
            .mark_bar(color=bar_color, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "_label:N",
                    sort=x_order,
                    axis=alt.Axis(
                        title=None,
                        labelAngle=0,
                        labelAlign="center",
                        labelBaseline="top",
                        labelFontSize=label_font_size,
                        labelLimit=label_limit,
                        labelPadding=6,
                        labelExpr=label_expr,
                    ),
                ),
                y=alt.Y("_value:Q", axis=_horizontal_y_axis(y_title, label_font_size)),
                tooltip=[
                    alt.Tooltip("_label:N", title=x_col),
                    alt.Tooltip("_value:Q", title=y_cols, format=value_format),
                ],
            )
        )
    else:
        palette = [colors] * len(y_cols) if isinstance(colors, str) else list(colors)
        long_df = frame.melt(id_vars=[x_col], value_vars=y_cols, var_name="_series", value_name="_value")
        long_df["_label"] = long_df[x_col].astype(str)
        long_df["_value"] = pd.to_numeric(long_df["_value"], errors="coerce")
        label_expr = _vega_wrap_expr(wrapped_map)
        chart = (
            alt.Chart(long_df)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "_label:N",
                    sort=x_order,
                    axis=alt.Axis(
                        title=None,
                        labelAngle=0,
                        labelAlign="center",
                        labelBaseline="top",
                        labelFontSize=label_font_size,
                        labelLimit=label_limit,
                        labelPadding=6,
                        labelExpr=label_expr,
                    ),
                ),
                xOffset=alt.XOffset("_series:N", sort=y_cols),
                y=alt.Y("_value:Q", axis=_horizontal_y_axis(y_title, label_font_size)),
                color=alt.Color(
                    "_series:N",
                    sort=y_cols,
                    scale=alt.Scale(domain=y_cols, range=palette),
                    legend=alt.Legend(title=None, orient="top", direction="horizontal", labelFontSize=11)
                    if show_legend else None,
                ),
                tooltip=[
                    alt.Tooltip("_label:N", title=x_col),
                    alt.Tooltip("_series:N", title="Chuỗi"),
                    alt.Tooltip("_value:Q", title="Giá trị", format=value_format),
                ],
            )
        )

    chart = (
        chart.properties(height=height, padding={"top": top_pad, "bottom": bottom_pad, "left": 8, "right": 8})
        .configure_axis(labelColor="#46536A", titleColor="#30394B", gridColor="#E3E7EF", domainColor="#D9DEEA")
        .configure_view(stroke="transparent")
    )
    st.altair_chart(chart, width="stretch")


def render_scatter_chart(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str,
    *,
    height: int = 340,
):
    """Render a scatter chart with horizontal axis tick labels and titles."""
    chart = (
        alt.Chart(data)
        .mark_circle(size=55, opacity=0.78)
        .encode(
            x=alt.X(
                f"{x_col}:Q",
                axis=alt.Axis(title=x_col, labelAngle=0, titleAngle=0, labelFontSize=11, titlePadding=8),
            ),
            y=alt.Y(f"{y_col}:Q", axis=_horizontal_y_axis(y_col, 11)),
            color=alt.Color(
                f"{color_col}:N",
                legend=alt.Legend(title=None, orient="top", direction="horizontal", labelFontSize=11),
            ),
            tooltip=[
                alt.Tooltip(f"{color_col}:N", title=color_col),
                alt.Tooltip(f"{x_col}:Q", title=x_col, format=",.0f"),
                alt.Tooltip(f"{y_col}:Q", title=y_col, format=",.2f"),
            ],
        )
        .properties(height=height, padding={"top": 26, "bottom": 10, "left": 8, "right": 8})
        .configure_axis(labelColor="#46536A", titleColor="#30394B", gridColor="#E3E7EF", domainColor="#D9DEEA")
        .configure_view(stroke="transparent")
    )
    st.altair_chart(chart, width="stretch")


def _vega_wrap_expr(wrapped_map: dict[str, str | list[str]]) -> str:
    """Build a Vega expression mapping raw label strings to wrapped line arrays."""
    import json

    expr = "datum.label"
    for raw, wrapped in wrapped_map.items():
        if isinstance(wrapped, list):
            expr = f"datum.label === {json.dumps(raw, ensure_ascii=False)} ? {json.dumps(wrapped, ensure_ascii=False)} : ({expr})"
    return expr


def render_model_learning_panel(model_name):
    """Show implementation-specific academic context on model pages."""
    lesson = MODEL_LESSONS[model_name]
    with st.expander("Giải thích thuật toán và cách đọc kết quả"):
        st.markdown("**Nguyên lý**")
        st.write(lesson["principle"])
        st.markdown("**Mục đích trong Phân hạng khách hàng**")
        st.write(lesson["purpose"])
        strengths, limitations = st.columns(2)
        with strengths:
            st.markdown("**Ưu điểm**")
            st.write(lesson["strengths"])
        with limitations:
            st.markdown("**Giới hạn**")
            st.write(lesson["limitations"])
        st.markdown("**Ý nghĩa năm chỉ số chung**")
        st.write(
            "Accuracy (độ chính xác) là tỷ lệ dự đoán trùng với nhãn thật. Precision (độ chính xác dự đoán) "
            "cho biết trong số mẫu được dự đoán thuộc một hạng, có bao nhiêu mẫu đúng hạng đó. Recall "
            "(khả năng nhận diện) cho biết trong số mẫu thật thuộc một hạng, mô hình tìm đúng được bao nhiêu. "
            "F1 là trung bình điều hòa của Precision và Recall, giúp cân bằng hai khía cạnh này. Macro Precision, "
            "Macro Recall và Macro F1 tính từng chỉ số cho mỗi hạng rồi lấy trung bình với trọng số bằng nhau, "
            "do đó mỗi hạng đóng góp ngang nhau dù số lượng mẫu khác nhau. Balanced Accuracy (độ chính xác "
            "cân bằng) là trung bình Recall của các hạng có trong nhãn thực tế. Các chỉ số phân hạng tính trên "
            "tập kiểm tra đã lưu; giá trị càng cao thường càng tốt. Với hồi quy, MAE là sai số tuyệt đối trung "
            "bình, RMSE là căn bậc hai của sai số bình phương trung bình, Median AE là sai số tuyệt đối trung vị "
            "(ba chỉ số sai số càng thấp càng tốt), còn R² là hệ số xác định: giá trị gần 1 cho thấy mô hình giải "
            "thích được nhiều biến thiên hơn trong chi tiêu."
        )
        st.markdown("**Cách đọc kết quả**")
        st.write(
            "Đọc các chỉ số cùng nhau và xem cả kết quả theo từng hạng: một điểm trung bình tốt vẫn có thể che "
            "giấu hạng khó nhận diện. Với mô hình hồi quy, hãy xem sai số theo đơn vị tiền và đối chiếu R²; "
            "các chỉ số này mô tả những khía cạnh khác nhau. Đặc trưng quan trọng hoặc hệ số cho thấy mô hình "
            "đã sử dụng thông tin như thế nào, không chứng minh đặc trưng đó gây ra kết quả."
        )
