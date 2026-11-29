# -*- coding: utf-8 -*-
"""
Chương 4 - Mục 4.2: Ứng dụng dự đoán cảm xúc bình luận khách hàng (Python thuần)
Nhóm 17 - Trường Đại học Thủy Lợi

Người dùng CHỈ nhập nội dung bình luận (không cần nhập số sao đánh giá).
Chạy trước: python train_naive_bayes.py  (để tạo tệp mô hình nb_model.txt)
"""

import unicodedata

from train_naive_bayes import PureNaiveBayesClassifier, tokenize_pure, MODEL_PATH


def normalize_input(text):
    """Đưa tiếng Việt về dạng dựng sẵn NFC (bộ gõ 'Unicode tổ hợp' sinh dấu rời -> không khớp từ điển V)."""
    return unicodedata.normalize("NFC", text).replace("﻿", "").strip()


def convert_label(label):
    if label == "positive":
        return "Positive (Khách hàng HÀI LÒNG với sản phẩm)"
    return "Negative (Khách hàng KHÔNG HÀI LÒNG với sản phẩm)"


def predict_custom_input(model, review_text):
    print("#" * 28 + " Predict " + "#" * 28)
    print(f"Input Review : {review_text}")

    # 1. Kiểm tra bình luận rỗng
    if not review_text or not review_text.strip() or review_text.strip().lower() == "null":
        print(f"Sentiment prediction with data => {{review='{review_text}'}} is : "
              f"Unpredictable !!! (Nội dung bình luận rỗng)")
        print("-" * 65)
        return

    # 2. Kiểm tra phạm vi từ vựng (Out-of-Vocabulary)
    matched_tokens = [t for t in tokenize_pure(review_text) if t in model.vocab]
    if len(matched_tokens) == 0:
        print(f"Sentiment prediction with data => {{review='{review_text}'}} is : "
              f"Unpredictable !!! (Không chứa từ khóa tiếng Việt trong phạm vi từ điển V)")
        print("-" * 65)
        return

    # 3. Dự đoán và hiển thị xác suất hậu nghiệm
    probs = model.predict_proba_single(review_text)
    pred_label = "positive" if probs["positive"] >= probs["negative"] else "negative"
    print(f"Từ khóa đặc trưng nhận diện : {', '.join(matched_tokens)}")
    print(f"P(positive | X) = {probs['positive'] * 100:.2f}% | P(negative | X) = {probs['negative'] * 100:.2f}%")
    print(f"Sentiment prediction with data => {{review='{review_text}'}} is : {convert_label(pred_label)}")
    print("-" * 65)


def run_demo(model):
    # Kịch bản 1: dữ liệu không hợp lệ (Hình 4.5)
    predict_custom_input(model, "null")
    predict_custom_input(model, "@@@ ### 123456789 ???")
    # Kịch bản 2: bình luận hợp lệ (Hình 4.6)
    predict_custom_input(model, "Shop giao hàng siêu nhanh, đóng gói cẩn thận, sản phẩm chất lượng đúng mô tả, sẽ ủng hộ tiếp")
    predict_custom_input(model, "Đóng gói quá sơ sài, hộp bị móp méo rò rỉ ra ngoài, nhắn tin shop không phản hồi, rất thất vọng")


def main():
    model = PureNaiveBayesClassifier.load(MODEL_PATH)
    print("=" * 65)
    print(" ỨNG DỤNG DỰ ĐOÁN CẢM XÚC BÌNH LUẬN TIẾNG VIỆT - NHÓM 17")
    print(" - Nhập bình luận rồi nhấn Enter để dự đoán")
    print(" - Gõ 'demo' để chạy các kịch bản mẫu, gõ 'q' để thoát")
    print("=" * 65)
    while True:
        try:
            text = normalize_input(input("\nNhập nội dung bình luận: "))
        except (EOFError, KeyboardInterrupt):      # Ctrl+Z / Ctrl+C hoặc hết dữ liệu đầu vào
            print("\nKết thúc chương trình. Tạm biệt!")
            break
        if text.lower() in ("q", "thoat", "thoát", "exit"):
            print("Kết thúc chương trình. Tạm biệt!")
            break
        print()
        if text.lower() == "demo":
            run_demo(model)
        else:
            predict_custom_input(model, text)


if __name__ == "__main__":
    main()
