# Customer Ranking — phân hạng khách hàng

Ứng dụng học tập về phân loại và hồi quy trên dữ liệu Online Retail. Hệ thống dùng hành vi mua hàng lịch sử để dự đoán hạng chi tiêu của khách hàng trong 90 ngày kế tiếp, đồng thời cho phép sinh viên huấn luyện, so sánh và kiểm thử mô hình qua dashboard Streamlit.

## Bài toán và dữ liệu

Mốc dự đoán nằm trước 90 ngày cuối của dữ liệu. Giao dịch trước mốc tạo đặc trưng lịch sử; giao dịch trong cửa sổ 90 ngày dùng làm kết quả tương lai (`FutureSpend`) để xây dựng hạng.

| Hạng | Quy tắc |
|---|---|
| Diamond | Chi tiêu tương lai dương, từ P85 trở lên |
| Gold | Từ P50 đến dưới P85 |
| Silver | Chi tiêu dương dưới P50 |
| Bronze | Không có chi tiêu dương trong kỳ tương lai |

P50/P85 được fit từ khách hàng train và được lưu cùng run. Không đưa CustomerID, FutureSpend, nhãn hạng hoặc thông tin tương lai vào ma trận đặc trưng.

| Đặc trưng | Ý nghĩa |
|---|---|
| `Recency` | Số ngày từ lần mua lịch sử gần nhất tới mốc dự đoán |
| `Frequency` | Số hóa đơn lịch sử riêng biệt |
| `Monetary` | Tổng tiền mua lịch sử (£) |
| `TotalQuantity` | Tổng số lượng mua lịch sử |
| `UniqueProducts` | Số mã sản phẩm lịch sử khác nhau |
| `AvgOrderValue` | `Monetary / Frequency` |

## Danh mục mô hình

Dashboard giữ nguyên thứ tự và tên hiển thị sau:

| Tên trong giao diện | Cách dự đoán |
|---:|---|---|
| K-Means (phân cụm) | Phân cụm, rồi ánh xạ cụm sang hạng theo quy tắc RFM train-only |
| Hồi quy logistic (Logistic Regression) | Phân loại trực tiếp bốn hạng |
| Cây quyết định (Decision Tree) | Phân loại trực tiếp bằng các nhánh quyết định |
| Rừng ngẫu nhiên (Random Forest) | Phân loại bằng tổng hợp nhiều cây |
| Tăng cường gradient (Gradient Boosting) | Phân loại bằng cây tăng cường tuần tự |
| Láng giềng gần nhất (KNN) | Phân loại theo các khách hàng gần nhất sau chuẩn hóa |
| Máy véc-tơ hỗ trợ (SVC) | Phân loại theo biên phân tách đã học |
| Hồi quy tuyến tính (Linear Regression) | Dự đoán FutureSpend, sau đó gán hạng theo ngưỡng train |
| Hồi quy Ridge (Ridge Regression) | Hồi quy spend có điều chuẩn L2, sau đó gán hạng |
| Rừng ngẫu nhiên hồi quy (Random Forest Regressor) | Hồi quy spend bằng cây, sau đó gán hạng |

Các classifier dự đoán hạng trực tiếp. Ba mô hình hồi quy dự đoán chi tiêu rồi chuyển kết quả sang hạng bằng ngưỡng đã lưu. K-Means dùng scaler và mapping cụm đã fit trên train. Random Forest classifier và Random Forest Regressor có artifact riêng.

## Đánh giá

Năm metric chung xuất hiện trước theo cùng thứ tự trên mọi trang mô hình:

1. Accuracy: tỷ lệ dự đoán đúng.
2. Macro Precision: precision trung bình bằng nhau giữa bốn hạng.
3. Macro Recall: recall trung bình bằng nhau giữa bốn hạng.
4. Macro F1: F1 trung bình bằng nhau giữa bốn hạng.
5. Balanced Accuracy: recall trung bình của các hạng có mặt trong nhãn thực tế.

Hồi quy bổ sung MAE, RMSE, Median AE và R² cho FutureSpend. K-Means bổ sung Silhouette Score và Inertia trên train; đây là chẩn đoán cụm, không phải metric phân hạng. Giá trị không có hoặc không hợp lệ được trình bày là N/A kèm lý do.

## Dashboard

Cài dependencies và khởi động:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Đặt workbook gốc tại `data/raw/Online Retail.xlsx` nếu muốn huấn luyện từ dữ liệu gốc. Các trang chính:

- **Tổng quan:** quy mô khách hàng, phân bố bốn hạng, số mô hình, kết quả nổi bật và bảng dữ liệu có lọc/tra cứu/tải CSV.
- **Phân hạng khách hàng:** hai mục con **Phân hạng từ dữ liệu được nạp sẵn** và **Phân hạng từ dữ liệu mới**. Mỗi mục có bộ chọn đủ 10 mô hình, cấu hình và khu vực huấn luyện ngay trong màn hình.
- **Bảng so sánh mô hình:** năm tiêu chí chung, biểu đồ, trạng thái chưa có kết quả và chỉ số riêng của phân cụm/hồi quy; chỉ đối chiếu các run nạp sẵn có cùng hợp đồng đánh giá.

Thanh menu ngang có trạng thái active, hover và sticky. Tiêu đề ứng dụng cuộn về đầu màn hình hiện tại. Chuyển tab giữ lựa chọn mô hình, tham số, bản nháp nhập liệu và kết quả kiểm thử trong phiên. Tải lại trình duyệt hoặc mở phiên mới sẽ đặt lại trạng thái phiên.

Dữ liệu mới có thể nhập/dán hoặc tải CSV đặc trưng để dự đoán bằng artifact đã lưu. Để huấn luyện, tải **CSV giao dịch để huấn luyện** gồm InvoiceNo, StockCode, Quantity, InvoiceDate, UnitPrice, CustomerID, đủ lịch sử và kỳ quan sát 90 ngày tiếp theo. Bảng chỉ có đặc trưng (kể cả hạng thực tế dùng đối chiếu) không tự động trở thành dữ liệu huấn luyện. Pipeline kiểm tra và xây dựng nhãn theo quy tắc hiện có, chỉ fit khi bấm **Bắt đầu huấn luyện**.

Run từ dữ liệu mới lưu riêng dưới `outputs/new_customer_runs/`. Mục dữ liệu mới ưu tiên artifact ở đây, rồi dùng artifact tương ứng trong `outputs/runs/` nếu chưa có. Không trộn kết quả dữ liệu mới vào tổng quan, tra cứu hoặc bảng so sánh của dữ liệu nạp sẵn.

Trang kiểm thử dùng đúng sáu đặc trưng trong schema. `CustomerID` và `Hạng thực tế` là tùy chọn; hạng thực tế chỉ dùng đánh giá. Kết quả gồm hạng dự đoán, chi tiêu dự đoán cho regression, mã cụm cho K-Means, xác suất nếu classifier hỗ trợ, phân bố hạng và CSV tải xuống. Inference không fit lại model/scaler, không học ngưỡng từ dữ liệu nhập và không ghi kết quả vào artifact.

## Artifact và kiểm thử

Mỗi lần huấn luyện lưu trong thư mục run mới dưới `outputs/runs/`, với model, metrics, dự đoán test và metadata. Chọn một thư mục đã tồn tại sẽ bị từ chối để bảo vệ artifact cũ.

```bash
python -m pytest -q
python -m compileall -q src tests app.py
git diff --check
```

## Cấu trúc mã nguồn

```text
app.py                         Streamlit dashboard và điều phối trang
src/dashboard_ui.py            Theme, bố cục và hướng dẫn thuật toán dùng chung
src/dashboard_helpers.py       Đọc và xác thực report, metadata, predictions
src/prediction_dashboard.py    Nhập thủ công, inference và kết quả
src/inference.py               Nạp artifact và dự đoán read-only
src/feature_engineering.py     Schema, nhãn và split theo khách hàng
src/evaluate.py                Metric phân hạng và hồi quy chi tiêu
src/predict.py                 Adapter dự đoán chung
src/models/                    Wrappers và estimator của các mô hình
tests/                         Unit test, pipeline test và Streamlit AppTest
```

Xem [HUONG_DAN_TEAM.md](HUONG_DAN_TEAM.md) để biết chi tiết pipeline và quy ước artifact.
