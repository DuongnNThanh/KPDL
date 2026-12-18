# Phân tích cảm xúc bình luận tiếng Việt (Naive Bayes, J48, SMO & ABSA)

Đồ án môn **Khai phá dữ liệu** – Nhóm 17, Khoa Công nghệ thông tin, Trường Đại học Thủy Lợi.

Đề tài: *Xây dựng hệ thống phân tích cảm xúc bình luận tiếng Việt nhằm đánh giá mức độ hài lòng của khách hàng.*

Mô hình đọc nội dung một bình luận sản phẩm (chỉ dùng văn bản `review`, loại bỏ hoàn toàn cột `rating` để chống rò rỉ nhãn) và thực hiện đồng thời:

- **Phân lớp cảm xúc toàn bình luận** với 3 thuật toán chuẩn (**Multinomial Naive Bayes**, **J48 – C4.5**, **SMO – Linear SVM**) và phiên bản nâng cấp **SMO Bigram (1–2 gram) TF-IDF (94,00%)**;
- **Mở rộng bài toán sang Phân tích cảm xúc theo khía cạnh (ABSA — 5 khía cạnh)** trên chính dữ liệu Shopee hiện có (Chất lượng sản phẩm, Giao hàng & Vận chuyển, Đóng gói & Bao bì, Giá cả, Dịch vụ & Tư vấn Shop), tích hợp phân tách mệnh đề tương phản, tách từ sạch emoji và xử lý phủ định tiếng Việt;
- **Triển khai 100% Python thuần** (`dict`, `list`, `math`, `re`) không cần thư viện học máy ngoài khi chạy suy luận.

*(Mã nguồn phần Web demo được tách riêng tại repo [DuongnNThanh/web-KPDL](https://github.com/DuongnNThanh/web-KPDL).)*

## Kết quả thực nghiệm (Train 6.651 / Test 2.850, không dùng cột `rating`)

### 1. So sánh các thuật toán phân lớp (1.358 từ khóa chuẩn `StringToWordVector -W 1000 -C -L`)

| Thuật toán | Use training set (6.651) | CV 10-folds (6.651) | Supplied test set (2.850) | Kappa (Test) | F-Measure (Test) | ROC Area (Test) |
|---|---:|---:|---:|---:|---:|---:|
| **Multinomial Naive Bayes (Weka)** | 91,8208% | 91,0540% | 90,7719% (2.587) | 0,8073 | 0,9084 | 0,9655 |
| **Multinomial Naive Bayes (Python thuần)** | 91,3396% | – | 90,5614% (2.581) | – | 0,9063 | – |
| **J48 – C4.5 (911 nút, 456 lá)** | 96,8727% | 83,7769% | 82,8421% (2.361) | 0,6351 | 0,8285 | 0,8568 |
| **SMO – Linear SVM (Unigram)** | 97,0831% | 92,9184% | **92,2807% (2.630)** | 0,8350 | 0,9226 | 0,9710 |
| **SMO Nâng cao – Bigram TF-IDF (12.000 đặc trưng)** | – | – | **94,0000% (2.679)** | **0,8718** | **0,9399** | **0,9857** |

### 2. Mở rộng Phân tích cảm xúc theo khía cạnh (ABSA — 9.501 bình luận)

- Độ phủ 5 khía cạnh: **8.286 / 9.501 bình luận (87,21%)**, trong đó **53,42%** bình luận đề cập đồng thời từ 2 khía cạnh trở lên.
- Điểm nghẽn tiêu cực lớn nhất: **Dịch vụ & Tư vấn Shop (70,51% tiêu cực)** và **Đóng gói & Bao bì (62,00% tiêu cực)**.
- Độ chính xác trung bình (Macro Avg) trên 5 khía cạnh ở tập Test 30%: **SMO 92,25%** > **Naive Bayes 92,00%** > **J48 84,37%**.

## Cấu trúc thư mục

```
├── data/
│   └── combined_reviews_dataset.csv     # dữ liệu gốc từ Kaggle (10.947 bản ghi)
├── tao_du_lieu_train_test.py            # làm sạch + chia Train/Test 70/30
├── cleaned_text_dataset.csv             # 9.501 mẫu sau làm sạch (review, label)
├── train_text_70.csv                    # tập huấn luyện: 6.651 mẫu
├── test_text_30.csv                     # tập kiểm thử: 2.850 mẫu
├── train_naive_bayes.py                 # cài đặt Multinomial Naive Bayes thuần Python
├── so_sanh_nb_j48_smo.py                # thực nghiệm đối chiếu NB, J48, SMO (3 chế độ)
├── phan_tich_cam_xuc_khia_canh.py       # khai phá & đánh giá ABSA 5 khía cạnh
├── export_j48_model.py                  # xuất cây quyết định J48 -> j48_model.txt
├── export_smo_model.py                  # xuất SMO Unigram -> smo_model.txt
├── export_smo_bigram.py                 # xuất SMO Bigram TF-IDF -> smo_bigram_model.txt
├── absa_analyzer.py                     # module suy luận thuần Python (4 mô hình + ABSA + phủ định)
├── nb_model.txt                         # mô hình Multinomial Naive Bayes thuần văn bản
├── j48_model.txt                        # mô hình cây quyết định J48 thuần văn bản (57 KB)
├── smo_model.txt                        # mô hình SMO Unigram thuần văn bản (28,6 KB)
├── smo_bigram_model.txt                 # mô hình SMO Bigram TF-IDF thuần văn bản (423 KB)
├── sentiment_app.py                     # ứng dụng Terminal dự đoán 4 mô hình + ABSA
├── bieu_do_mo_rong/                     # biểu đồ so sánh 3 thuật toán, ABSA & công thức
└── weka/
    ├── train_text_70.arff               # dữ liệu ARFF cho Weka
    ├── test_text_30.arff
    └── ket_qua_weka.txt                 # đầu ra Weka của cả 3 chế độ đánh giá
```

## Cách chạy

### Chạy ứng dụng suy luận Terminal (chỉ cần Python 3.8+, không cần thư viện ngoài)

```bash
# 1. Huấn luyện lại Naive Bayes thuần Python (tùy chọn)
python train_naive_bayes.py

# 2. Chạy ứng dụng Terminal dự đoán 4 mô hình + ABSA 5 khía cạnh (gõ 'demo' hoặc 'q')
python sentiment_app.py
```

### Tái lập thực nghiệm so sánh 3 thuật toán, ABSA và xuất mô hình (cần `scikit-learn`, `numpy`, `scipy`)

```bash
python so_sanh_nb_j48_smo.py
python phan_tich_cam_xuc_khia_canh.py
python export_j48_model.py
python export_smo_model.py
python export_smo_bigram.py
```

Trên Windows, nếu terminal hiện tiếng Việt bị lỗi, chạy `chcp 65001` trước.

## Quy trình xử lý dữ liệu

1. Dữ liệu gốc có **10.947** bản ghi: 9.599 bình luận có dấu và 1.348 bình luận không dấu.
2. Bỏ bản ghi trùng `id`, còn **9.619** bản ghi độc lập.
3. Chuẩn hóa ký tự xuống dòng, ký tự điều khiển, `U+FFFC` và dấu ngoặc kép về khoảng trắng đơn.
4. Bỏ **118** bản ghi mâu thuẫn (1–2 sao gán positive, 4–5 sao gán negative), còn **9.501** bản ghi sạch.
5. Xóa cột `rating` trước khi huấn luyện để chống rò rỉ nhãn.
6. Trộn ngẫu nhiên với seed `42` theo đúng `Randomize` của Weka và chia 70% Train / 30% Test (`RemovePercentage`).

## Tái lập kết quả trên Weka

```bash
java -Dfile.encoding=UTF-8 -cp weka.jar weka.classifiers.meta.FilteredClassifier \
  -t weka/train_text_70.arff -T weka/test_text_30.arff -c last \
  -F "weka.filters.unsupervised.attribute.StringToWordVector -R first -W 1000 -C -L" \
  -W weka.classifiers.bayes.NaiveBayesMultinomial
```

## Nguồn dữ liệu & Tài liệu tham khảo

- Bộ dữ liệu [Shopee Vietnamese Product Reviews Sentiment](https://www.kaggle.com/datasets/dduongdev/shopee-vietnamese-product-reviews-sentiment) trên Kaggle (Apache License 2.0).
- TS. Trần Mạnh Tuấn, *Bài giảng Khai phá dữ liệu*, Khoa CNTT – Trường Đại học Thủy Lợi.
- I. H. Witten, E. Frank, M. A. Hall, *Data Mining: Practical Machine Learning Tools and Techniques*.
- J. R. Quinlan, *C4.5: Programs for Machine Learning*, Morgan Kaufmann, 1993.
- J. C. Platt, *Fast Training of Support Vector Machines using Sequential Minimal Optimization*, MIT Press, 1998.
- Bing Liu, *Sentiment Analysis and Opinion Mining*, Morgan & Claypool, 2012.
