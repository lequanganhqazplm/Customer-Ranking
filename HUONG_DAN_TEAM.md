# Hướng dẫn nhóm — Customer Ranking

## Kiểm thử và dự đoán khách hàng nhập mới

Mục **Phân hạng từ dữ liệu mới** dùng artifact đã huấn luyện, không huấn luyện lại.
Chọn mô hình, nhập/dán nhiều dòng trong `st.data_editor` hoặc tải CSV UTF-8, rồi bấm
**Chạy kiểm thử**. Có thể thêm, sửa, xóa từng dòng. Các cột đặc trưng phải đúng tên:
`Recency`, `Frequency`, `Monetary`, `TotalQuantity`, `UniqueProducts`, `AvgOrderValue`.
`CustomerID` và `Hạng thực tế` là hai cột tùy chọn, luôn tách khỏi X.

Các giá trị phải hữu hạn; Recency là số nguyên không âm, Frequency và UniqueProducts
là số nguyên dương; chi tiêu và số lượng lịch sử phải dương, phù hợp cohort đã huấn luyện.
`AvgOrderValue = Monetary / Frequency`, chấp nhận sai số làm tròn 0,01.
Dòng trống hoàn toàn được bỏ qua; dòng thiếu đặc trưng hoặc cột ngoài schema bị báo lỗi.
Các mã khách hàng có nhập phải khác nhau. Không tự điền dữ liệu hoặc tạo CustomerID.

`src/inference.py` chỉ đọc run mới nhất khớp chính xác tên mô hình và kiểm tra lớp estimator,
thứ tự đặc trưng, trạng thái fitted, scaler, ngưỡng train hoặc mapping K-Means.
Chỉ nạp model.joblib do dự án tạo trong outputs/runs; giao diện không nhận file model upload.
Run mới nhất bị hỏng được báo lỗi, không âm thầm dùng model khác hoặc quay về run cũ.
Nếu chưa có artifact, nút kiểm thử bị khóa và hướng dẫn mở khu vực huấn luyện.

Classifier trả hạng trực tiếp; regressor trả chi tiêu và đổi hạng bằng ngưỡng đã lưu;
K-Means dùng scaler và mapping đã lưu, giữ nguyên ClusterID. Không gọi fit/fit_transform.
Xác suất chỉ hiển thị khi estimator thực sự hỗ trợ; SVC với probability=False không có xác suất.
Nếu tập train thiếu một lớp, không tự tạo xác suất cho lớp đó.

Kết quả, số lượng bốn hạng và CSV tải xuống chỉ nằm trong bộ nhớ phiên. Dữ liệu và artifact
không bị ghi đè. Đổi dữ liệu, mô hình hoặc phiên bản artifact sẽ xóa kết quả hiển thị cũ.
Đủ nhãn `Hạng thực tế` hợp lệ cho toàn bộ danh sách mới tính năm metric chung; thiếu nhãn
thì chỉ dự đoán. Đây là đánh giá danh sách do người dùng nhập, tách biệt bảng test đã lưu.
Nhãn đối chiếu phải dùng cùng kỳ 90 ngày và ngưỡng train được hiển thị trong hướng dẫn.

## Ridge Regression và Random Forest Regressor

Cả hai dùng target FutureSpend, sáu đặc trưng và split theo khách hàng giống Linear Regression.
`src/models/spend_regression.py` dùng chung quy tắc kiểm tra đầu vào, chặn dự đoán âm về 0
và chuyển hạng. Ridge đóng gói StandardScaler và sklearn Ridge trong Pipeline; scaler chỉ fit
train. RandomForestRegressor dùng cây hồi quy riêng, không dùng RandomForestClassifier.
Các model, scaler và ngưỡng được lưu cùng model.joblib; metadata ghi cấu hình, coefficients
(Ridge trên đặc trưng chuẩn hóa) hoặc feature importance thật từ forest đã fit.

Mặc định Ridge alpha=1; forest có 100 cây, max_depth=10, min_samples_split=2,
min_samples_leaf=2 và random_state=42. Sidebar hỗ trợ các tham số tương ứng từng mô hình.
CLI chung, luôn chọn thư mục chưa tồn tại:

```bash
python -m src.train --model ridge --alpha 2 --output-dir outputs/runs/ridge-new
python -m src.train --model rfr --n-estimators 100 --max-depth 10 --output-dir outputs/runs/rfr-new
```

`evaluate_spend_regression` tính MAE, RMSE, Median_AE, R2 và Rank_Accuracy trên chi tiêu
đã chặn dưới 0 như Linear Regression. R² dưới hai mẫu trả None kèm lý do; target hằng dùng
quy ước hữu hạn mặc định của sklearn. Năm metric hạng vẫn lưu riêng cho bảng so sánh chung.
`load_spend_regression_run` đối chiếu chi tiêu, nhãn và cả hai nhóm metric, không mượn
artifact của Random Forest phân loại. Các kiểm thử dùng dữ liệu tổng hợp/thư mục tạm.

## Giao diện học tập và danh mục mô hình

Dashboard dùng chung một hệ thống trình bày cho tổng quan, trang mô hình, so sánh,
tra cứu khách hàng, huấn luyện trong màn hình phân hạng và kiểm thử khách hàng nhập mới. Mỗi trang mô
hình hiển thị cùng cấu trúc: thông tin thuật toán, số mẫu train/test, schema đặc trưng,
năm metric phân hạng, chỉ số chuyên biệt nếu có, phân tích dự đoán và phần giải thích học thuật.

Danh mục giữ nguyên thứ tự trong `MODEL_CATALOG`: K-Means, Logistic Regression,
Decision Tree, Random Forest, Gradient Boosting, KNN, SVC, Linear Regression,
Ridge Regression và Random Forest Regressor. Sáu classifier dự đoán hạng trực tiếp;
hai regression tuyến tính và Random Forest Regressor dự đoán FutureSpend rồi dùng ngưỡng
train đã lưu để gán hạng; K-Means phân cụm rồi dùng mapping RFM học trên train.

CLI chung nhận `kmeans`, `logistic_regression`, `decision_tree`, `random_forest`,
`gradient_boosting`, `knn`, `svc`, `linear_regression`, `ridge_regression` và
`random_forest_regressor`. Luôn chọn thư mục output mới. Mỗi run hợp lệ lưu model,
ranking metrics, dự đoán tập kiểm tra và metadata; dashboard đọc run đã lưu, không huấn luyện
lại khi người dùng đổi trang hoặc chọn mô hình.

## 1. Mục tiêu hiện tại

Hệ thống dự đoán hạng chi tiêu của khách hàng trong 90 ngày quan sát tiếp theo, dựa trên lịch sử trước mốc dự đoán:

- **Diamond:** chi tiêu tương lai từ phân vị 85 trở lên.
- **Gold:** chi tiêu từ phân vị 50 đến dưới phân vị 85.
- **Silver:** có chi tiêu dương nhưng dưới phân vị 50.
- **Bronze:** không có chi tiêu hợp lệ trong kỳ quan sát.

Bronze mô tả riêng kỳ 90 ngày đang dự đoán, không kết luận khách hàng mất giá trị lâu dài.

## 2. Cửa sổ thời gian và nhãn

src/feature_engineering.py đặt mốc dự đoán tại ngày giao dịch cuối cùng trừ 90 ngày. Giao dịch có InvoiceDate < prediction_start chỉ dùng để tạo đặc trưng lịch sử. Giao dịch từ mốc đó đến ngày cuối dữ liệu dùng để tính FutureSpend và ReturnedNext90Days. Chỉ khách hàng có lịch sử được đưa vào cohort; khách chỉ xuất hiện trong tương lai bị loại khỏi tập dự đoán.

assign_customer_rank(future_spend, q50, q85) áp dụng ranh giới theo thứ tự:

1. Giá trị thiếu, không hữu hạn, âm hoặc bằng 0 được xếp Bronze. Pipeline dữ liệu làm sạch các giao dịch không hợp lệ trước đó.
2. Chi tiêu dương >= q85 là Diamond.
3. Còn lại, chi tiêu >= q50 là Gold.
4. Chi tiêu dương thấp hơn q50 là Silver.

P50/P85 được tính trên **chi tiêu dương của khách hàng train**; mức 0 được dành riêng cho Bronze nên không kéo hai ngưỡng về 0 khi nhiều khách không quay lại. Khi q50 == q85, điều kiện Diamond được xét trước; Gold có thể không xuất hiện. Hạng không xuất hiện trong một tập vẫn được giữ trong metric macro và được ghi nhận là thiếu, không tự tạo mẫu cho hạng đó. Nếu train không có chi tiêu dương, ngưỡng là 0/0: nhãn 0 vẫn là Bronze, còn chi tiêu dương mới ở test theo quy tắc biên sẽ thành Diamond; cần xem đây là trường hợp không có tham chiếu positive spend, không phải khẳng định mô hình đã học được hạng chi tiêu đó.

Các hàm tạo dữ liệu chỉ trả DataFrame theo mặc định. Nếu truyền output_path, ghi file sẽ từ chối ghi đè file có sẵn, trừ khi caller chủ động đặt overwrite=True.

## 3. Đặc trưng và chống leakage

Đầu vào chuẩn trong FEATURE_COLUMNS:

| Cột | Nguồn |
|---|---|
| Recency | Số ngày từ giao dịch lịch sử gần nhất tới mốc dự đoán |
| Frequency | Số hóa đơn lịch sử riêng biệt |
| Monetary | Tổng TotalPrice lịch sử |
| TotalQuantity | Tổng số lượng mua lịch sử |
| UniqueProducts | Số mã sản phẩm lịch sử khác nhau |
| AvgOrderValue | Monetary lịch sử chia Frequency |

CustomerID chỉ định danh. FutureSpend, FutureFrequency, ReturnedNext90Days, CustomerRank và Cluster không được đưa vào X.

Quy trình trong src.train:

1. Tạo một dòng cho mỗi khách hàng lịch sử.
2. Chia khách hàng train/test với random_state=42; cùng khách hàng không xuất hiện ở cả hai tập.
3. Tính ngưỡng hạng từ FutureSpend của train rồi áp dụng y nguyên cho test.
4. Fit StandardScaler, K-Means và bảng cluster_id -> CustomerRank chỉ trên train.
5. Chỉ sau đó mới dùng nhãn test để tính metric cuối.

Đây là một mốc cắt thời gian duy nhất trên Online Retail, không phải đánh giá cuốn chiếu hoặc kiểm chứng qua nhiều giai đoạn. Kết quả vì vậy mô tả một kỳ quan sát lịch sử.

Lần kiểm tra dữ liệu hiện tại: cutoff `2011-09-10 12:50:00`, observation end `2011-12-09 12:50:00`; P50/P85 chi tiêu dương của 1,531 khách train lần lượt là `591.35` và `1707.955`. Có 4,338 CustomerID trong các giao dịch hợp lệ toàn kỳ; cohort có giao dịch lịch sử trước cutoff gồm 3,370 khách (2,696 train và 674 test). 968 khách không có giao dịch hợp lệ trước cutoff nên không nằm trong cohort dự đoán. Train có Diamond 230, Gold 536, Silver 765, Bronze 1,165; test có Diamond 55, Gold 143, Silver 192, Bronze 284. Tỷ lệ được in ra bởi lệnh huấn luyện và lưu trong run metadata.

Audit Excel gốc: 541,909 dòng raw, 397,884 dòng sau quy tắc làm sạch và 18,532 invoice duy nhất trong dữ liệu hợp lệ. CustomerID được chuẩn hóa về số trước khi group; ID thiếu, không hữu hạn, không phải số hoặc không nguyên bị loại vì không thể định danh khách nhất quán. Hiện tại không có bước loại exact duplicate; còn 5,192 dòng trùng chính xác sau lọc. Do chưa có quyết định nghiệp vụ khẳng định đó là bản ghi nhập trùng, không tự loại chúng. `TotalPrice` được tính đúng một lần trong preprocessing là `Quantity * UnitPrice`; feature engineering cộng cột này theo kỳ lịch sử.

## 4. Huấn luyện K-Means và lưu kết quả

K-Means là mô hình phân cụm không giám sát. Mã cụm là số nguyên gốc từ mô hình, không có nghĩa Diamond/Gold/Silver/Bronze. Không dùng đa số CustomerRank để ánh xạ vì nhiều cụm có thể cùng đa số một lớp, làm mất Gold/Silver hoặc các hạng khác. `ClusterRankMapper` chỉ nhận `cluster_ids` và `X_train`, không nhận nhãn; nó tính điểm RFM trên train bằng trung bình percentile của Monetary, Frequency và `1 - percentile(Recency)`. Các cụm được sắp từ điểm thấp tới cao và ánh xạ theo thứ tự Bronze, Silver, Gold, Diamond. Với nhiều hơn bốn cụm, các cụm liền kề trong thứ tự điểm có thể cùng hạng. Cách này tạo ra quy tắc xếp hạng nhất quán dựa trên đặc trưng kinh doanh, nhưng không biến cluster thành nhãn thật và không bảo đảm mọi hạng sẽ xuất hiện trong mọi test split. Nếu test có cluster không nằm trong mapping, dự đoán báo lỗi; không dùng nhãn test hoặc fallback theo đa số để bịa hạng.

Mặc định pipeline rank dùng 4 cụm để khởi đầu việc ánh xạ bốn hạng; đây chỉ là cấu hình thử nghiệm, không chứng minh dữ liệu có đúng bốn cụm. Silhouette và Inertia được báo cáo riêng trên cụm train. Chúng không nằm trong năm metric chung và không đánh giá độ chính xác CustomerRank.

Lệnh huấn luyện yêu cầu một thư mục run **chưa tồn tại**:

    python -m src.train --output-dir outputs/runs/rank-kmeans-run-01

Có thể truyền --data, --clusters, --test-size và --random-state. Run lưu model.joblib, ranking_metrics.csv, test_predictions.csv và run_metadata.json trong thư mục mới. Lệnh không ghi đè artifact cũ. Không chạy lệnh trên dữ liệu thật khi chưa chọn một output path mới.

Pipeline mô tả cụm cũ python -m src.train_kmeans nay dừng trước khi đọc dữ liệu nếu phát hiện bất kỳ đầu ra cố định nào đã tồn tại. Nó không ghi đè models/, outputs/ hoặc file processed cũ.

## 5. API đánh giá chung

Trong src/evaluate.py:

    evaluate_classification(y_true_rank, y_pred_rank)
    evaluate_regression(y_true_future_spend, y_pred_future_spend, train_thresholds)
    evaluate_clustering(X_train_scaled, cluster_ids, inertia=None)
    make_model_result(model, model_type, metrics, ...)
    write_model_results(records, path, overwrite=False)

Hai hàm classification và regression đều trả cùng năm metric trên **hạng cuối cùng**:

- Accuracy
- Precision_Macro
- Recall_Macro
- F1_Macro
- Balanced_Accuracy

Precision/Recall/F1 macro cố định đủ bốn lớp và dùng zero_division=0. Kết quả cũng chứa số lượng hạng thật/dự đoán và các lớp vắng mặt. Regression phải nhận ngưỡng đã fit trên train; dự đoán chi tiêu âm được chặn về 0 trước khi đổi hạng. API clustering chỉ trả Silhouette/Inertia và số cụm. Metric CSV dùng MODEL_RESULT_COLUMNS, có thêm loại mô hình, thời gian, trạng thái và Evaluation_Set_ID; ghi CSV mặc định không ghi đè.

Ví dụ tích hợp mô hình mới:

1. Fit mô hình trên train[FEATURE_COLUMNS] và nhãn train phù hợp.
2. Classifier trả một trong bốn nhãn trực tiếp; regressor trả spend rồi dùng ngưỡng train; clusterer phải có bảng ánh xạ học trên train.
3. Dùng cùng test customer IDs và cùng ngưỡng train.
4. Gọi evaluate_classification hoặc evaluate_regression rồi make_model_result.
5. Chỉ thêm dòng vào bảng so sánh nếu test split dùng chung; nếu không, giữ Evaluation_Set_ID khác nhau để dashboard cảnh báo.
6. Thêm estimator thật vào MODEL_CATALOG sau khi có huấn luyện, dự đoán và test phù hợp. Không đánh dấu mô hình chỉ vì nó xuất hiện trong danh sách UI.

## 6. Danh mục mô hình hiện hành

| Mô hình | Loại | Pipeline |
|---|---|---|
| K-Means | Clustering → rank | Scaler và mapping RFM được fit trên train; test dùng cùng mapping |
| Logistic Regression | Classification | Scaler và classifier dự đoán trực tiếp bốn hạng |
| Decision Tree | Classification | Cây phân loại dự đoán trực tiếp bốn hạng |
| Random Forest | Classification | Ensemble cây phân loại; artifact riêng với regressor |
| Gradient Boosting | Classification | Cây tăng cường tuần tự, dự đoán trực tiếp hạng |
| KNN | Classification | Scaler và bộ phân loại láng giềng gần nhất |
| SVC | Classification | Scaler và support vector classifier |
| Linear Regression | Regression → rank | Dự đoán FutureSpend, clip dưới 0, dùng ngưỡng train đã lưu |
| Ridge Regression | Regression → rank | Pipeline scaler/Ridge, dùng ngưỡng train đã lưu |
| Random Forest Regressor | Regression → rank | Forest hồi quy riêng, dùng ngưỡng train đã lưu |

`src.predict.predict_customer_rank` chuẩn bị đầu ra chung cho classification, regression và clustering. Mỗi estimator trong danh mục có pipeline huấn luyện, artifact và cách dự đoán riêng.

## 7. Dashboard Streamlit

Chạy:

    streamlit run app.py

Dashboard dùng giao diện sáng và menu ngang gồm **Tổng quan**, **Phân hạng khách hàng**, **Bảng so sánh mô hình**. Tiêu đề ứng dụng chỉ cuộn lên đầu trang đang mở. Tab phân hạng có hai mục dữ liệu nạp sẵn/dữ liệu mới, mỗi mục có bộ chọn 10 mô hình và khu vực cấu hình/huấn luyện riêng, giữ lựa chọn và bản nháp khi chuyển tab. Không có điều hướng hay huấn luyện trong sidebar.

Dữ liệu mới dùng bảng sáu đặc trưng để suy luận, không tự fit khi thiếu nhãn. Huấn luyện ở màn hình này nhận CSV giao dịch đủ lịch sử và kỳ quan sát để pipeline hiện có tạo đặc trưng/nhãn. Các cột bắt buộc là InvoiceNo, StockCode, Quantity, InvoiceDate, UnitPrice, CustomerID. Run mới lưu ở `outputs/new_customer_runs/`, tách khỏi `outputs/runs/` để không lẫn cohort và kết quả. Màn hình dữ liệu mới ưu tiên artifact riêng, fallback sang artifact nạp sẵn nếu chưa có mô hình tương ứng.

Mục **Phân hạng từ dữ liệu mới** nhận nhập/dán nhiều dòng bằng data editor hoặc CSV. Nó dùng đúng sáu cột trong `FEATURE_COLUMNS`, đọc artifact khớp chính xác mô hình, giữ preprocessing/ngưỡng đã lưu và không ghi kết quả vào run. CustomerID và Hạng thực tế là cột tùy chọn; nhãn thực tế chỉ tham gia đánh giá. Kết quả gồm hạng dự đoán, chi tiêu với regression, ClusterID với K-Means, xác suất khi classifier hỗ trợ, phân bố hạng và CSV tải xuống.

K-Means đọc mapping và dự đoán test từ run có metadata hiện hành; báo cáo feature lịch sử được dùng riêng để tra cứu và không được hiểu là dự đoán cả cohort. CustomerRank dự đoán và ClusterID chỉ có cho các khách ở test trong run. Bảng so sánh chỉ lấy các dòng completed có cùng Evaluation_Set_ID; dòng thiếu ID hoặc dùng split khác bị loại khỏi so sánh và được ghi rõ. `model_metrics.csv` cũ có Silhouette/Inertia không được coi là bảng năm metric.

`customer_clusters.csv` và `cluster_summary.csv` là báo cáo phân cụm lịch sử; ClusterID cũ không phải nhãn CustomerRank tương lai. Dashboard dùng `data/processed/customer_features.csv` cho tra cứu, không đọc/hiển thị cluster cũ như cluster của run phân hạng. CustomerRank_predicted và ClusterID được ghép từ test_predictions.csv của run hiện hành; khách không nằm trong holdout sẽ để trống hai cột đó. Nguồn và cutoff từ metadata được hiển thị. Khi file thiếu hoặc sai schema, dashboard hiển thị trạng thái thay vì crash hoặc tạo số mặc định.

Run dữ liệu thật được lưu độc lập tại `outputs/runs/rank-kmeans-rfm-map-20261028/`; không ghi đè `rank-kmeans-run-01` hoặc artifact lịch sử. Run có Accuracy 0.4228, Precision Macro 0.5113, Recall Macro 0.3451, F1 Macro 0.3398 và Balanced Accuracy 0.3451. Đây là số liệu của run K-Means lịch sử, không phải kết luận mô hình tốt nhất trong danh mục hiện tại. Silhouette 0.3781 và Inertia 7263.55 là chẩn đoán train-only, tách biệt với năm chỉ số phân hạng.

## 8. Kiểm thử và an toàn artifact

Chạy bộ test mà không dùng dataset thật:

    python -m pytest -q -p no:cacheprovider --basetemp <thu_muc_tam_duoc_phep>

Test tạo giao dịch tổng hợp và ghi file chỉ trong thư mục tạm. Không chạy huấn luyện trên dữ liệu thật trong kiểm thử mặc định. Trước khi dùng CLI trên dữ liệu thật, chọn --output-dir mới. Không xóa hoặc thay thế data/raw/Online Retail.xlsx, model, CSV, hình hoặc báo cáo hiện có.

## 9. Artifact lịch sử và giới hạn hiện tại

Các file models/kmeans.pkl, models/scaler.pkl, báo cáo khách hàng/cụm, biểu đồ và model_metrics.csv đang có là artifact phân cụm lịch sử. Chúng được giữ nguyên. Pipeline cũ đã fit trên toàn bộ đặc trưng trước đây, không có nhãn tương lai và không có mapping cụm sang CustomerRank; do vậy chỉ dùng chúng cho trang xem phân cụm, không dùng để tuyên bố năm metric phân hạng hoặc chọn mô hình tốt nhất.

K-Means nén hành vi thành cụm và ánh xạ từng cụm sang một hạng duy nhất; trong một cụm có thể có nhiều hạng thật. Mapping vì thế làm mất thông tin và có thể kém hơn classifier giám sát. Cần đánh giá trên test và thêm đánh giá theo nhiều cutoff thời gian trước khi khái quát hiệu năng theo thời gian.

Nguồn dữ liệu: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), Chen (2015), DOI: 10.24432/C5BW33, giấy phép CC BY 4.0. Tiền tệ trong dữ liệu là Bảng Anh (£); quy tắc làm sạch bỏ qua hủy/trả hàng, chỉ giữ giao dịch mua dương.
