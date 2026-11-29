# Phân tích cảm xúc bình luận tiếng Việt bằng Multinomial Naive Bayes

Đồ án môn **Khai phá dữ liệu** – Nhóm 17, Khoa Công nghệ thông tin, Trường Đại học Thủy Lợi.

Đề tài: *Xây dựng hệ thống phân tích cảm xúc bình luận tiếng Việt nhằm đánh giá mức độ hài lòng của khách hàng.*

Mô hình đọc nội dung một bình luận sản phẩm và phân loại thành **positive** (hài lòng) hoặc **negative** (không hài lòng). Mô hình chỉ dùng văn bản bình luận, không dùng số sao.

Thuật toán được làm hai lần:

- trên **Weka**;
- bằng **Python thuần**: chỉ dùng `dict`, `list` và `math`, không dùng scikit-learn, pandas hay nltk.

Hai kết quả được đối chiếu với nhau.

## Kết quả

| Chế độ đánh giá | Weka (FilteredClassifier) | Python thuần |
|---|---|---|
| Use training set (6.651 mẫu) | 91,8208 % – Kappa 0,8298 | 91,3396 % |
| Cross-validation 10 folds | 91,0540 % – Kappa 0,8139 | – |
| Supplied test set (2.850 mẫu) | **90,7719 %** – Kappa 0,8073 | **90,5614 %** |

Hai cách làm lệch nhau 0,21 % trên tập Test. Lý do là cách chọn từ điển khác nhau:

- Weka (`StringToWordVector`) lấy 1.000 từ cho **mỗi lớp**, gộp lại được 1.358 từ.
- Bản Python lấy 1.000 từ theo tần suất trên **toàn bộ tập Train**, được 1.005 từ.

## Cấu trúc thư mục

```
├── data/
│   └── combined_reviews_dataset.csv   # dữ liệu gốc từ Kaggle (10.947 bản ghi)
├── tao_du_lieu_train_test.py          # làm sạch + chia Train/Test 70/30
├── cleaned_text_dataset.csv           # 9.501 mẫu sau làm sạch (review, label)
├── train_text_70.csv                  # tập huấn luyện: 6.651 mẫu
├── test_text_30.csv                   # tập kiểm thử: 2.850 mẫu
├── train_naive_bayes.py               # cài đặt Multinomial Naive Bayes thuần Python
├── nb_model.txt                       # mô hình đã huấn luyện (tệp văn bản)
├── sentiment_app.py                   # ứng dụng dự đoán cảm xúc trên terminal
└── weka/
    ├── train_text_70.arff             # cùng dữ liệu, định dạng ARFF cho Weka
    ├── test_text_30.arff
    └── ket_qua_weka.txt               # đầu ra Weka của cả 3 chế độ đánh giá
```

## Cách chạy

Chỉ cần **Python 3.8 trở lên**, không phải cài thêm thư viện nào.

```bash
# 1. (Tùy chọn) Tạo lại tập Train/Test từ dữ liệu gốc - kết quả giống hệt các tệp CSV có sẵn
python tao_du_lieu_train_test.py

# 2. Huấn luyện, đánh giá trên Train/Test và lưu mô hình vào nb_model.txt
python train_naive_bayes.py

# 3. Nhập bình luận để dự đoán (gõ 'demo' để chạy ví dụ mẫu, 'q' để thoát)
python sentiment_app.py
```

Trên Windows, nếu terminal hiện tiếng Việt bị lỗi, chạy `chcp 65001` trước.

Ví dụ:

```
Nhập nội dung bình luận: Sản phẩm tốt, giao hàng nhanh
P(positive | X) = 99.55% | P(negative | X) = 0.45%
=> Positive (Khách hàng HÀI LÒNG với sản phẩm)
```

## Quy trình xử lý dữ liệu

1. Dữ liệu gốc có **10.947** bản ghi: 9.599 bình luận có dấu và 1.348 bình luận không dấu.
2. Bỏ bản ghi trùng `id` (cùng một bình luận ở hai dạng có dấu và không dấu), còn **9.619** bản ghi.
3. Thay ký tự xuống dòng, ký tự điều khiển, U+FFFC và dấu ngoặc kép bằng khoảng trắng.
4. Bỏ **118** bản ghi mâu thuẫn (1–2 sao nhưng gán positive, 4–5 sao nhưng gán negative), còn **9.501** bản ghi.
5. Xóa cột `rating`, để mô hình không đoán nhãn nhờ số sao thay vì đọc nội dung.
6. Trộn ngẫu nhiên với seed 42 theo đúng thuật toán `Randomize` của Weka (mô phỏng `java.util.Random`). Sau đó lấy 30 % làm tập Test, giống `RemovePercentage` của Weka.

## Tái lập kết quả trên Weka

Dùng Weka 3.8.x. Cách làm trên giao diện Explorer:

1. Mở `weka/train_text_70.arff`.
2. Sang tab **Classify**, chọn `meta → FilteredClassifier`, rồi đặt:
   - **filter**: `StringToWordVector`, với `attributeIndices = first`, `wordsToKeep = 1000`, `outputWordCounts = True`, `lowerCaseTokens = True`
   - **classifier**: `bayes → NaiveBayesMultinomial`
3. Chạy lần lượt Use training set, Cross-validation 10 folds và Supplied test set (chọn tệp `weka/test_text_30.arff`).

Hoặc chạy bằng dòng lệnh:

```bash
java -Dfile.encoding=UTF-8 -cp weka.jar weka.classifiers.meta.FilteredClassifier \
  -t weka/train_text_70.arff -T weka/test_text_30.arff -c last \
  -F "weka.filters.unsupervised.attribute.StringToWordVector -R first -W 1000 -C -L" \
  -W weka.classifiers.bayes.NaiveBayesMultinomial
```

Weka phải đọc tệp theo bảng mã **UTF-8**. Trên Windows, bản cài đặt Weka mặc định dùng `fileEncoding=Cp1252` (cài đặt trong `RunWeka.ini`). Khi đó tiếng Việt bị đọc sai và kết quả lệch đi một chút, ví dụ 6108 thay vì 6107 mẫu đúng. Hãy sửa dòng đó thành `fileEncoding=utf-8`.

## Hạn chế

- Mô hình dùng bag-of-words: chỉ đếm từng từ riêng lẻ, không hiểu phủ định. Ví dụ câu "không hề bị kích ứng" có thể bị đoán là negative.
- Mô hình học từ bình luận Shopee, chủ yếu về mỹ phẩm và hàng tiêu dùng. Với ngành hàng khác, độ chính xác có thể thấp hơn.
- Từ điển chỉ có 1.005 từ. Bình luận không chứa từ nào trong từ điển sẽ bị báo là không dự đoán được.

## Nguồn dữ liệu

Bộ dữ liệu [Shopee Vietnamese Product Reviews Sentiment](https://www.kaggle.com/datasets/dduongdev/shopee-vietnamese-product-reviews-sentiment) trên Kaggle, phát hành theo giấy phép **Apache License 2.0**.

Thư mục `data/` giữ nguyên tệp `combined_reviews_dataset.csv` của bộ dữ liệu. Các tệp `cleaned_text_dataset.csv`, `train_text_70.csv`, `test_text_30.csv` và `weka/*.arff` được nhóm tạo ra từ tệp đó bằng script `tao_du_lieu_train_test.py`. Những thay đổi so với dữ liệu gốc: bỏ bản ghi trùng `id`, làm sạch ký tự nhiễu, bỏ 118 bản ghi mâu thuẫn, xóa các cột `id` và `rating`, rồi chia thành tập Train và Test.

## Tài liệu tham khảo

- TS. Trần Mạnh Tuấn, *Bài giảng Khai phá dữ liệu*, Khoa CNTT – Trường Đại học Thủy Lợi.
- I. H. Witten, E. Frank, M. A. Hall, *Data Mining: Practical Machine Learning Tools and Techniques*.
- Vũ Hữu Tiệp, [Machine Learning cơ bản – Bài 32: Naive Bayes Classifier](https://machinelearningcoban.com/2017/08/08/nbc/).
