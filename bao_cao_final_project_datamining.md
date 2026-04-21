# BÁO CÁO FINAL PROJECT MÔN DATA MINING

## 1. Thông tin đề tài

- **Tên đề tài**: Dự đoán sớm sinh viên có nguy cơ bỏ học hoặc trượt môn từ dữ liệu học tập trực tuyến
- **Bộ dữ liệu sử dụng**: Open University Learning Analytics Dataset (OULAD)
- **Loại bài toán**: Data Mining hướng dự đoán (predictive data mining) kết hợp khai phá hành vi (behavior mining)
- **Mục tiêu**: Xây dựng hệ thống dự đoán sớm sinh viên có nguy cơ rơi vào nhóm rủi ro chỉ bằng dữ liệu xuất hiện trong **25% đầu của khóa học**

---

## 2. Giới thiệu bài toán

Trong môi trường học trực tuyến, việc phát hiện sớm sinh viên có nguy cơ bỏ học hoặc không đạt kết quả tốt là một vấn đề rất quan trọng. Nếu phát hiện sớm, nhà trường hoặc giảng viên có thể can thiệp kịp thời bằng cách gửi cảnh báo, hỗ trợ học tập, hoặc điều chỉnh chiến lược giảng dạy.

Đề tài này tập trung vào việc khai phá dữ liệu học tập từ hệ thống học trực tuyến để trả lời câu hỏi:

**Liệu có thể dự đoán sớm sinh viên có nguy cơ bỏ học hoặc trượt môn chỉ bằng dữ liệu ở giai đoạn đầu khóa học hay không?**

Đây là một bài toán phù hợp với môn **Data Mining** vì nó bao gồm đầy đủ các bước:

- tích hợp dữ liệu từ nhiều nguồn
- làm sạch và tiền xử lý dữ liệu
- xây dựng đặc trưng từ dữ liệu thô
- khai phá hành vi người học
- xây dựng mô hình phân lớp
- đánh giá và diễn giải kết quả

---

## 3. Mục tiêu nghiên cứu

Đề tài có các mục tiêu cụ thể như sau:

1. Tích hợp dữ liệu từ nhiều bảng trong OULAD thành một tập dữ liệu phân tích thống nhất.
2. Trích xuất các đặc trưng liên quan đến nhân khẩu học, lịch sử học tập, bài kiểm tra và mức độ tương tác trên hệ thống VLE.
3. Chỉ sử dụng dữ liệu trong **25% đầu của khóa học** để mô phỏng tình huống dự đoán sớm.
4. Xây dựng mô hình dự đoán sinh viên có thuộc nhóm rủi ro hay không.
5. Phân tích xem nhóm đặc trưng nào có giá trị nhất trong dự đoán.
6. Khai phá các nhóm hành vi học tập bằng kỹ thuật phân cụm.
7. Đánh giá mô hình theo cả cách chia dữ liệu ngẫu nhiên và cách kiểm định theo nhóm khóa học để tăng độ tin cậy.

---

## 4. Bộ dữ liệu sử dụng

### 4.1. Giới thiệu bộ dữ liệu OULAD

OULAD là bộ dữ liệu phân tích học tập của Open University, được xây dựng từ dữ liệu thật đã được ẩn danh. Dữ liệu mô tả thông tin về:

- môn học
- đợt mở môn
- sinh viên
- thông tin đăng ký học
- kết quả bài đánh giá
- hoạt động tương tác trên hệ thống học trực tuyến

Đây là bộ dữ liệu phù hợp cho các bài toán dự đoán kết quả học tập, phát hiện nguy cơ bỏ học, phân tích hành vi học tập và learning analytics.

### 4.2. Các bảng dữ liệu sử dụng

Trong project này, các bảng sau được sử dụng:

- `studentInfo.csv`
- `studentRegistration.csv`
- `studentAssessment.csv`
- `assessments.csv`
- `studentVle.csv`
- `vle.csv`
- `courses.csv`

### 4.3. Ý nghĩa các bảng chính

- `studentInfo`: chứa thông tin nhân khẩu học và kết quả cuối cùng của sinh viên
- `studentRegistration`: chứa ngày đăng ký môn học
- `studentAssessment`: chứa điểm số và thời điểm nộp bài
- `assessments`: mô tả từng bài đánh giá và hạn nộp
- `studentVle`: lưu số lần tương tác của sinh viên với tài nguyên học tập theo ngày
- `vle`: mô tả loại tài nguyên học tập
- `courses`: mô tả môn học và thời lượng từng đợt học

### 4.4. Quy mô dữ liệu

Theo kết quả phân tích:

- Tổng số bản ghi sinh viên: **32,593**
- Tỷ lệ nhãn:
  - `At Risk`: **17,208** sinh viên, chiếm khoảng **52.8%**
  - `Not At Risk`: **15,385** sinh viên, chiếm khoảng **47.2%**

Do phân bố nhãn không bị lệch quá mạnh, đây là một bộ dữ liệu khá phù hợp cho bài toán phân lớp nhị phân.

---

## 5. Định nghĩa bài toán và nhãn mục tiêu

### 5.1. Bài toán dự đoán

Bài toán được xây dựng dưới dạng **binary classification**:

- **Nhóm 1 - At Risk**: sinh viên có kết quả cuối cùng là `Withdrawn` hoặc `Fail`
- **Nhóm 0 - Not At Risk**: sinh viên có kết quả cuối cùng là `Pass` hoặc `Distinction`

### 5.2. Lý do gộp nhãn

Việc gộp `Withdrawn` và `Fail` vào một nhóm là hợp lý trong bối cảnh dự đoán sớm vì:

- cả hai nhóm đều cần được can thiệp sớm
- mục tiêu thực tế là phát hiện sinh viên có nguy cơ
- giúp đơn giản hóa bài toán và tăng tính ứng dụng

### 5.3. Tính chất bài toán

Đây là bài toán **early warning prediction**, tức là dự đoán rủi ro càng sớm càng tốt. Vì vậy project không sử dụng toàn bộ dữ liệu của khóa học mà chỉ dùng thông tin trong giai đoạn đầu để phản ánh đúng bối cảnh thực tế.

---

## 6. Quy trình thực hiện tổng thể

Project được xây dựng theo pipeline script-based, không sử dụng notebook làm quy trình chính. Toàn bộ xử lý được tổ chức trong file:

- [enhanced_data_mining_pipeline.py](D:\Data Mining\enhanced_data_mining_pipeline.py)

Pipeline tổng thể gồm các giai đoạn:

1. Nạp dữ liệu
2. Tích hợp dữ liệu từ nhiều bảng
3. Xác định mốc 25% đầu khóa học
4. Trích xuất đặc trưng
5. Phân cụm hành vi sinh viên
6. Huấn luyện và chọn mô hình phân lớp
7. Kiểm định chéo theo nhóm khóa học
8. Phân tích mức quan trọng của đặc trưng
9. Xuất kết quả và báo cáo

---

## 7. Tiền xử lý dữ liệu

### 7.1. Làm sạch dữ liệu

Một số bước tiền xử lý chính:

- chuyển các cột ngày và điểm về kiểu số
- thay thế giá trị thiếu trong `imd_band` bằng `Unknown`
- thay thế giá trị thiếu trong `date_registration` bằng median
- điền giá trị 0 cho các đặc trưng về hoạt động hoặc assessment nếu sinh viên không có dữ liệu ở giai đoạn đầu

### 7.2. Xác định early window

Để đảm bảo đúng tinh thần dự đoán sớm, project tính một mốc:

`cutoff_25pct = 25% * thời lượng khóa học`

cho từng cặp:

- `code_module`
- `code_presentation`

Sau đó chỉ giữ:

- các bài đánh giá có hạn nộp nằm trong khoảng đầu này
- các hoạt động VLE diễn ra trước hoặc bằng mốc này

Điều này giúp tránh việc mô hình vô tình nhìn thấy dữ liệu ở giai đoạn sau, vốn không phù hợp với bài toán dự đoán sớm.

### 7.3. Tích hợp dữ liệu

Dữ liệu được ghép theo các khóa:

- `code_module`
- `code_presentation`
- `id_student`

Việc tích hợp dữ liệu nhiều bảng là một kỹ thuật quan trọng trong Data Mining vì dữ liệu thô thường nằm rải rác ở nhiều nguồn khác nhau. Đây cũng là phần tạo giá trị lớn cho đề tài.

---

## 8. Xây dựng đặc trưng

Một đóng góp quan trọng của đề tài là quá trình **feature engineering**. Thay vì dùng trực tiếp dữ liệu thô, project trích xuất ra các đặc trưng có ý nghĩa học thuật và hành vi.

### 8.1. Nhóm đặc trưng nhân khẩu học

Lấy từ `studentInfo`:

- `gender`
- `region`
- `highest_education`
- `imd_band`
- `age_band`
- `num_of_prev_attempts`
- `studied_credits`
- `disability`

Ý nghĩa:

- mô tả bối cảnh đầu vào của sinh viên
- phản ánh trình độ nền, điều kiện học tập và mức độ khó khăn tiềm ẩn

### 8.2. Nhóm đặc trưng đăng ký học

Lấy từ `studentRegistration`:

- `date_registration`

Ý nghĩa:

- sinh viên đăng ký quá muộn có thể là dấu hiệu ít chủ động hoặc thiếu chuẩn bị

### 8.3. Nhóm đặc trưng assessment trong 25% đầu khóa học

Sau khi lọc các bài đánh giá có hạn nộp nằm trong early window, project tạo ra:

- `num_assessments_submitted`
- `mean_score`
- `std_score`
- `mean_days_early_late`
- `num_late_submissions`
- `is_banked_any`
- `num_assessments_expected`
- `assessment_submission_rate`

Ý nghĩa:

- đo mức độ hoàn thành nhiệm vụ học tập
- phản ánh chất lượng học tập ban đầu
- đánh giá tính kỷ luật trong việc nộp bài

Trong đó:

- `assessment_submission_rate` là tỷ lệ bài đã nộp so với số bài đáng lẽ phải nộp
- `mean_days_early_late` phản ánh sinh viên có xu hướng nộp sớm hay trễ

### 8.4. Nhóm đặc trưng tương tác VLE

Từ `studentVle`, project trích xuất:

- `total_clicks`
- `total_days_active`
- `num_distinct_materials`
- `first_activity_date`
- `last_activity_date`
- `mean_clicks_per_day`

Ý nghĩa:

- đo mức độ hiện diện học tập
- mức độ tiếp cận tài nguyên học tập
- độ ổn định của hành vi học tập

### 8.5. Nhóm đặc trưng theo loại hoạt động

Kết hợp `studentVle` với `vle`, project lấy số click theo từng loại tài nguyên phổ biến nhất:

- `clicks_forumng`
- `clicks_homepage`
- `clicks_oucontent`
- `clicks_quiz`
- `clicks_resource`
- `clicks_subpage`

Ý nghĩa:

- không chỉ đo tổng số tương tác mà còn đo sinh viên tương tác với loại tài nguyên nào
- ví dụ click vào `quiz` có thể phản ánh mức độ làm bài luyện tập
- click vào `forumng` có thể phản ánh mức độ tham gia thảo luận

### 8.6. Đặc trưng xu hướng hoạt động

Project tạo thêm:

- `activity_trend = clicks nửa sau của early window - clicks nửa đầu`

Ý nghĩa:

- nếu giá trị này giảm mạnh, sinh viên có thể đang mất dần động lực
- nếu tăng dần, sinh viên có thể đang tham gia tích cực hơn

### 8.7. Đặc trưng ngữ cảnh học phần

Project sử dụng thêm:

- `code_module`
- `code_presentation`

Lý do:

- các môn học và đợt học khác nhau có thể có mức độ khó, cấu trúc đánh giá và hành vi học tập khác nhau
- thêm ngữ cảnh này giúp mô hình dự đoán chính xác hơn

---

## 9. Các kỹ thuật Data Mining được áp dụng

Đây là phần cốt lõi để chứng minh đề tài đúng bản chất môn Data Mining.

### 9.1. Data Integration

Project sử dụng dữ liệu từ nhiều bảng khác nhau và tích hợp thành một bảng phân tích thống nhất. Đây là kỹ thuật nền tảng trong data mining vì tri thức thường không nằm trọn trong một bảng duy nhất.

### 9.2. Data Preprocessing

Bao gồm:

- xử lý missing values
- chuẩn hóa dữ liệu số
- mã hóa dữ liệu phân loại
- tạo nhãn phân lớp
- kiểm soát leakage bằng cách chỉ dùng dữ liệu trước mốc 25%

### 9.3. Feature Engineering

Đây là phần rất quan trọng của project:

- trích xuất đặc trưng hành vi học tập từ clickstream
- trích xuất đặc trưng kết quả học tập từ assessment
- tạo đặc trưng xu hướng hoạt động
- xây dựng đặc trưng tổng hợp như `assessment_submission_rate`

### 9.4. Behavior Mining

Project không chỉ dự đoán mà còn khai phá hành vi người học:

- phân cụm sinh viên theo đặc trưng học tập sớm
- xác định các nhóm hành vi có mức rủi ro khác nhau

### 9.5. Classification

Project xây dựng nhiều mô hình phân lớp để dự đoán nhãn `is_at_risk`.

### 9.6. Model Selection

Project dùng:

- `GridSearchCV`
- `StratifiedKFold`

để chọn cấu hình tốt nhất cho từng mô hình.

### 9.7. Group-Aware Validation

Đây là một điểm nâng cấp quan trọng về mặt học thuật.

Thay vì chỉ chia dữ liệu ngẫu nhiên, project còn dùng:

- `GroupKFold`

với nhóm là:

- `module_presentation`

Mục đích là kiểm tra xem mô hình có thực sự tổng quát hóa sang các đợt học khác nhau hay không.

### 9.8. Interpretation

Project dùng:

- permutation importance
- phân tích ablation theo nhóm đặc trưng

để diễn giải vì sao mô hình hoạt động tốt.

---

## 10. Phân cụm hành vi sinh viên

### 10.1. Mục tiêu

Ngoài bài toán phân lớp, project sử dụng **KMeans clustering** để tìm ra các nhóm sinh viên có hành vi học tập tương tự trong giai đoạn đầu khóa học.

Các đặc trưng được dùng để phân cụm:

- `assessment_submission_rate`
- `mean_score`
- `mean_days_early_late`
- `total_clicks`
- `total_days_active`
- `num_distinct_materials`
- `mean_clicks_per_day`
- `activity_trend`

### 10.2. Chọn số cụm

Project thử số cụm từ 2 đến 6 và dùng **silhouette score** để chọn số cụm tốt nhất.

Kết quả cuối cùng chọn **4 cụm**.

### 10.3. Kết quả phân cụm

Kết quả cho thấy tồn tại các nhóm hành vi rõ rệt:

#### Cụm 0

- số sinh viên: `8,203`
- tỷ lệ rủi ro: `93.38%`
- tỷ lệ nộp bài: rất thấp
- điểm trung bình gần như bằng 0
- số lượt click rất thấp

Diễn giải:

Đây là nhóm sinh viên gần như không tham gia học tập ở giai đoạn đầu. Đây là nhóm nguy cơ rất cao và cần can thiệp ngay.

#### Cụm 1

- số sinh viên: `610`
- tỷ lệ rủi ro: `62.46%`
- có nộp bài tương đối tốt
- mức độ tương tác ở mức trung bình

Diễn giải:

Đây là nhóm có tham gia nhưng chưa ổn định hoặc hiệu quả học tập chưa cao.

#### Cụm 3

- số sinh viên: `18,080`
- tỷ lệ rủi ro: `42.83%`
- hành vi học tập khá ổn
- số điểm và mức tương tác ở mức khá

Diễn giải:

Đây là nhóm trung bình, có thể tiếp tục học tốt nếu được hỗ trợ phù hợp.

#### Cụm 2

- số sinh viên: `5,700`
- tỷ lệ rủi ro: `24.98%`
- tỷ lệ nộp bài cao
- điểm tốt
- số click rất cao

Diễn giải:

Đây là nhóm sinh viên tích cực, nguy cơ thấp.

### 10.4. Ý nghĩa data mining của phần phân cụm

Phần phân cụm làm cho project có chiều sâu hơn so với một bài toán machine learning thông thường vì:

- phát hiện được các profile hành vi học tập
- hỗ trợ ra quyết định can thiệp theo nhóm
- tăng giá trị khai phá tri thức từ dữ liệu

---

## 11. Tiền xử lý cho mô hình phân lớp

### 11.1. Xử lý biến phân loại

Project dùng:

- `OneHotEncoder` cho các biến phân loại danh nghĩa
- `SimpleImputer` để điền giá trị thiếu

Các biến được xem là categorical bao gồm:

- `gender`
- `region`
- `highest_education`
- `imd_band`
- `age_band`
- `disability`
- `code_module`
- `code_presentation`
- `behavior_cluster`

### 11.2. Xử lý biến số

Project dùng:

- `SimpleImputer(strategy="median")`
- `StandardScaler`

đối với các biến số.

### 11.3. Pipeline xử lý

Toàn bộ bước tiền xử lý được gói vào `Pipeline` và `ColumnTransformer`.

Lợi ích:

- tránh leakage
- đảm bảo mọi bước tiền xử lý được fit đúng trên training data
- dễ lặp lại thí nghiệm

---

## 12. Các mô hình sử dụng

Project huấn luyện và so sánh ba mô hình chính:

### 12.1. Logistic Regression

Ưu điểm:

- đơn giản
- dễ diễn giải
- làm baseline tốt

### 12.2. Random Forest

Ưu điểm:

- bắt được quan hệ phi tuyến
- chống overfitting tốt hơn cây quyết định đơn
- đo feature importance khá hiệu quả

### 12.3. Gradient Boosting

Ưu điểm:

- thường cho hiệu quả cao trên dữ liệu tabular
- học tốt các quan hệ phức tạp
- phù hợp với bài toán dự đoán rủi ro

### 12.4. Tối ưu siêu tham số

Project sử dụng:

- `GridSearchCV`

để tìm tham số tốt nhất cho từng mô hình.

Điều này giúp đảm bảo kết quả không phụ thuộc vào việc chọn tham số ngẫu nhiên.

---

## 13. Thiết kế thực nghiệm

### 13.1. Train-test split

Project chia dữ liệu:

- `80%` train
- `20%` test

theo cách **stratified split** để giữ phân bố nhãn ổn định giữa train và test.

### 13.2. Cross-validation

Project sử dụng:

- `StratifiedKFold(n_splits=4)`

để so sánh và chọn mô hình trong giai đoạn tuning.

### 13.3. Group-aware validation

Sau khi chọn mô hình tốt nhất, project đánh giá lại bằng:

- `GroupKFold(n_splits=5)`

theo `module_presentation`.

Ý nghĩa:

- kiểm tra khả năng tổng quát hóa khi dữ liệu đến từ các đợt học khác nhau
- giảm nguy cơ đánh giá quá lạc quan

### 13.4. Ablation study

Project không chỉ huấn luyện mô hình đầy đủ mà còn so sánh theo từng nhóm đặc trưng:

- `demographic_only`
- `assessment_only`
- `engagement_only`
- `demographic_plus_behavior`
- `full_enhanced`

Đây là kỹ thuật quan trọng để phân tích mức đóng góp của từng nguồn dữ liệu.

---

## 14. Kết quả thực nghiệm

### 14.1. Mô hình tốt nhất

Kết quả tốt nhất đạt được bởi:

- **full_enhanced__gradient_boosting**

Chỉ số trên tập test:

- Accuracy: **0.8236**
- Precision: **0.8767**
- Recall: **0.7748**
- F1-score: **0.8226**
- ROC-AUC: **0.9043**

### 14.2. So sánh các mô hình chính

Các kết quả cho thấy:

- Gradient Boosting là mô hình tốt nhất
- Random Forest đứng thứ hai với hiệu năng rất gần
- Logistic Regression là baseline tốt nhưng thấp hơn hai mô hình ensemble

Diễn giải:

- dữ liệu có quan hệ phi tuyến và tương tác giữa đặc trưng
- các mô hình ensemble khai thác được cấu trúc đó tốt hơn mô hình tuyến tính

### 14.3. Kết quả group-aware validation

Khi đánh giá theo từng nhóm `module_presentation`, mô hình tốt nhất đạt:

- Mean F1: **0.8065**
- Mean ROC-AUC: **0.8851**
- Mean Precision: **0.8382**
- Mean Recall: **0.7797**

Diễn giải:

- mô hình vẫn hoạt động tốt ngay cả khi đánh giá ở các nhóm khóa học khác nhau
- điều này tăng độ tin cậy và giá trị thực tiễn cho mô hình

### 14.4. Kết quả ablation study

| Nhóm đặc trưng | Group CV F1 | Group CV ROC-AUC |
| --- | ---: | ---: |
| `full_enhanced` | 0.8053 | 0.8843 |
| `demographic_plus_behavior` | 0.7967 | 0.8762 |
| `assessment_only` | 0.7911 | 0.8542 |
| `engagement_only` | 0.7381 | 0.8197 |
| `demographic_only` | 0.6399 | 0.6525 |

Nhận xét:

- nhóm assessment là nhóm mạnh nhất nếu đứng riêng
- nhóm engagement cũng hữu ích nhưng yếu hơn assessment
- demographic chỉ tạo tín hiệu yếu
- khi kết hợp đầy đủ mọi nhóm đặc trưng, kết quả đạt tốt nhất

Kết luận quan trọng:

**Hành vi học tập sớm và kết quả assessment ban đầu là tín hiệu mạnh nhất để dự đoán sinh viên có nguy cơ rủi ro.**

---

## 15. Phân tích tầm quan trọng của đặc trưng

Project sử dụng **permutation importance** để đánh giá mức độ quan trọng của đặc trưng trên mô hình tốt nhất.

Top đặc trưng quan trọng nhất:

1. `mean_score`
2. `assessment_submission_rate`
3. `code_module`
4. `total_days_active`
5. `std_score`
6. `activity_trend`
7. `mean_days_early_late`
8. `code_presentation`
9. `clicks_quiz`
10. `imd_band`

### Nhận xét

- `mean_score` là tín hiệu mạnh nhất
- `assessment_submission_rate` cũng cực kỳ quan trọng
- `total_days_active` cho thấy mức độ đều đặn trong việc học là chỉ báo quan trọng
- `activity_trend` phản ánh sự thay đổi động lực học tập theo thời gian
- các biến nhân khẩu học như `imd_band` có tác động nhưng thấp hơn nhiều so với đặc trưng hành vi

Điều này phù hợp với trực giác giáo dục:

**sinh viên thể hiện hành vi học tập yếu trong giai đoạn đầu thường có xác suất rơi vào nhóm rủi ro cao hơn.**

---

## 16. Ý nghĩa thực tiễn của đề tài

Project có tính ứng dụng cao trong môi trường giáo dục trực tuyến:

- hỗ trợ phát hiện sớm sinh viên cần can thiệp
- giúp giảng viên theo dõi sinh viên có mức tương tác thấp
- có thể dùng để xây dựng hệ thống cảnh báo tự động
- hỗ trợ tư vấn học tập theo nhóm rủi ro

Ví dụ ứng dụng:

- nếu sinh viên thuộc cluster rủi ro cao và có `assessment_submission_rate` thấp, hệ thống có thể gửi cảnh báo
- nhà trường có thể ưu tiên hỗ trợ nhóm sinh viên ít tương tác với tài nguyên học tập

---

## 17. Điểm mạnh của đề tài

### 17.1. Có ý nghĩa thực tế

Đề tài giải quyết bài toán thật và có giá trị ứng dụng rõ ràng trong giáo dục.

### 17.2. Dùng dữ liệu thực, đa bảng

Không chỉ học từ một file duy nhất, project tích hợp nhiều bảng dữ liệu phức tạp.

### 17.3. Có feature engineering tốt

Project không dừng ở việc “đưa dữ liệu vào mô hình” mà tạo ra nhiều đặc trưng có ý nghĩa.

### 17.4. Có cả supervised và unsupervised mining

Đây là điểm giúp project mang đúng màu sắc Data Mining hơn:

- supervised: classification
- unsupervised: clustering

### 17.5. Có kiểm định chặt chẽ hơn mức cơ bản

Việc dùng `GroupKFold` giúp đánh giá khách quan hơn và tăng chất lượng học thuật.

### 17.6. Có khả năng diễn giải

Project không chỉ báo điểm số mô hình mà còn giải thích nguyên nhân nhờ:

- ablation study
- cluster profiling
- permutation importance

---

## 18. Hạn chế của đề tài

Mặc dù kết quả tốt, đề tài vẫn có một số hạn chế:

### 18.1. Chưa tách riêng Withdrawn và Fail

Hai nhóm này được gộp chung thành `At Risk`. Điều này hợp lý cho cảnh báo sớm, nhưng làm mất đi khả năng phân tích chi tiết nguyên nhân.

### 18.2. Chưa khai thác chuỗi thời gian sâu hơn

Project mới gộp hoạt động trong 25% đầu thành các đặc trưng tổng hợp. Nếu dùng mô hình chuỗi thời gian hoặc sequence mining, có thể khai thác sâu hơn.

### 18.3. Chưa thử các mô hình boosting hiện đại hơn

Chẳng hạn:

- XGBoost
- LightGBM
- CatBoost

Các mô hình này có thể cải thiện thêm hiệu năng.

### 18.4. Chưa có giải thích cá thể

Project mới dừng ở importance toàn cục. Nếu dùng SHAP thì có thể giải thích chi tiết cho từng sinh viên.

---

## 19. Hướng phát triển trong tương lai

Một số hướng mở rộng hợp lý:

1. Thử dự đoán ở nhiều mốc thời gian:
   - 10%
   - 25%
   - 50%

2. Chuyển từ nhị phân sang đa lớp:
   - Withdrawn
   - Fail
   - Pass
   - Distinction

3. Áp dụng SHAP để giải thích sâu hơn

4. Áp dụng các mô hình boosting hiện đại

5. Phân tích theo từng môn học riêng biệt

6. Xây dựng dashboard hoặc hệ thống cảnh báo sớm

---

## 20. Kết luận

Đề tài đã xây dựng thành công một hệ thống dự đoán sớm sinh viên có nguy cơ bỏ học hoặc trượt môn dựa trên dữ liệu từ **25% đầu khóa học** trong bộ dữ liệu OULAD.

Các đóng góp chính của đề tài bao gồm:

- tích hợp dữ liệu từ nhiều bảng
- xây dựng đặc trưng hành vi học tập có ý nghĩa
- sử dụng phân cụm để khai phá các nhóm hành vi sinh viên
- xây dựng và so sánh nhiều mô hình phân lớp
- đánh giá mô hình bằng cả cách thông thường và group-aware validation
- phân tích mức đóng góp của từng nhóm đặc trưng

Kết quả tốt nhất đạt:

- F1-score: **0.8226**
- ROC-AUC: **0.9043**

Kết quả này cho thấy:

**Việc dự đoán sớm sinh viên có nguy cơ rủi ro là hoàn toàn khả thi nếu khai thác tốt dữ liệu assessment và hành vi học tập trực tuyến trong giai đoạn đầu khóa học.**

Về mặt học thuật, project thể hiện đúng tinh thần Data Mining vì không chỉ xây dựng mô hình dự đoán mà còn khai phá tri thức từ dữ liệu thông qua:

- phân cụm hành vi
- phân tích đặc trưng
- phân tích mức đóng góp của các nguồn dữ liệu

Do đó, đây là một đề tài phù hợp và đủ mạnh cho final project môn Data Mining.

---

## 21. Tài liệu và file liên quan trong project

- Mã nguồn chính: [enhanced_data_mining_pipeline.py](D:\Data Mining\enhanced_data_mining_pipeline.py)
- File chạy project: [run_project.py](D:\Data Mining\run_project.py)
- Tóm tắt kết quả sinh tự động: [artifacts/final_summary.md](D:\Data Mining\artifacts\final_summary.md)
- Kết quả ablation: [artifacts/feature_ablation_results.csv](D:\Data Mining\artifacts\feature_ablation_results.csv)
- Kết quả phân cụm: [artifacts/behavior_cluster_profiles.csv](D:\Data Mining\artifacts\behavior_cluster_profiles.csv)
- Kết quả importance: [artifacts/permutation_importance_top20.csv](D:\Data Mining\artifacts\permutation_importance_top20.csv)

---

## 22. Hướng dẫn chạy lại project

### 22.1. Cài thư viện

```powershell
pip install -r requirements.txt
```

### 22.2. Chạy project

```powershell
python run_project.py
```

### 22.3. Kết quả đầu ra

Sau khi chạy, hệ thống sẽ sinh các file kết quả trong thư mục:

- `artifacts/`

Các file này có thể dùng trực tiếp để viết báo cáo hoặc chuyển sang Word/PDF.
