# Báo cáo Lab5 — Text Classification

## 1 Các bước triển khai (tóm tắt)
- Tải dataset HuggingFace `zeroshot/twitter-financial-news-sentiment`
- Loại bỏ mẫu neutral, giữ nhị phân (neg/pos)
- Baseline: LogisticRegression + TF-IDF
- Improved: MultinomialNB (giữ nguyên pipeline để so sánh công bằng)
- Đánh giá bằng Accuracy, Precision, Recall, F1 và so sánh

## 2 Cách chạy code
Tạo môi trường ảo trong terminal vscode: python -m venv venv
windows powershell : venv\Scripts\Activate (cd đến đúng thư mục chứa code)
Baseline (Task 2):
bash
python -m test.lab5_test --sample_size 5000 --test_size 0.2
Improved (Task 4):
bash
python -m test.lab5_improvement_test --sample_size 5000 --test_size 0.2

## 3 Kết quả và phân tích

Baseline — LogisticRegression

accuracy = 0.8530
f1       = 0.9167
Improved — MultinomialNB

Improved

accuracy = 0.8410
f1       = 0.9108
Nhận xét ngắn gọn

NB có Recall cao hơn nhưng LR cao hơn về Accuracy & F1

=> LogisticRegression vẫn tốt hơn tổng thể => cải tiến không hiệu quả trong trường hợp này

4) Khó khăn và cách xử lý
Không tạo được môi trường ảo => đảm bảo đúng vị trí file

Neutral gây nhiễu => drop để tránh lệch phân bố

Đảm bảo so sánh công bằng => giữ nguyên pipeline, chỉ thay model

Lỗi format dữ liệu khi load => chuẩn hóa nhãn trước huấn luyện

5) Tài liệu tham khảo
HuggingFace Datasets

Scikit-learn docs

Lab PDF 