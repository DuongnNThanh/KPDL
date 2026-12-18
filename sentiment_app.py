# -*- coding: utf-8 -*-
"""
Chương 4 - Mục 4.2: Ứng dụng dự đoán cảm xúc bình luận khách hàng (Python thuần)
Nhóm 17 - Trường Đại học Thủy Lợi

Người dùng CHỈ nhập nội dung bình luận (không cần nhập số sao đánh giá).
Chạy trước: python train_naive_bayes.py  (để tạo tệp mô hình nb_model.txt)
"""

import os
import unicodedata

from train_naive_bayes import PureNaiveBayesClassifier, MODEL_PATH
from absa_analyzer import (
    tokenize_pure,
    PureBigramSMOClassifier,
    PureSMOClassifier,
    PureJ48Classifier,
    analyze_review_aspects,
    has_vietnamese_sentiment_cue,
    classify_overall_sentiment,
)

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def normalize_input(text):
    """Đưa tiếng Việt về dạng dựng sẵn NFC (bộ gõ 'Unicode tổ hợp' sinh dấu rời -> không khớp từ điển V)."""
    return unicodedata.normalize("NFC", text).replace("﻿", "").strip()


def convert_label(label):
    if label == "positive":
        return "Positive (Khách hàng HÀI LÒNG với sản phẩm)"
    if label == "mixed":
        return "Mixed / Neutral (Cảm xúc HỖN HỢP hoặc TRUNG TÍNH – có cả điểm khen và điểm cần cải thiện)"
    return "Negative (Khách hàng CHƯA HÀI LÒNG với sản phẩm)"


def predict_custom_input(model, review_text, smo_model=None, j48_model=None, smo_bg_model=None):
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
    if len(matched_tokens) == 0 and not has_vietnamese_sentiment_cue(review_text):
        print(f"Sentiment prediction with data => {{review='{review_text}'}} is : "
              f"Unpredictable !!! (Không chứa từ khóa tiếng Việt trong phạm vi từ điển V)")
        print("-" * 65)
        return

    # 3. Dự đoán và hiển thị xác suất hậu nghiệm (Naive Bayes, J48, SMO Unigram & SMO Bigram TF-IDF)
    probs = model.predict_proba_single(review_text) if matched_tokens else {"positive": 0.5, "negative": 0.5}
    pred_label = "positive" if probs["positive"] >= probs["negative"] else "negative"
    base_p = probs["positive"]
    if matched_tokens:
        print(f"Từ khóa đặc trưng nhận diện : {', '.join(matched_tokens)}")
        print(f"[Naive Bayes] P(positive | X) = {probs['positive'] * 100:6.2f}% | P(negative | X) = {probs['negative'] * 100:6.2f}% => {pred_label.upper()}")
        if j48_model is not None:
            j_lbl, j_ppos, nid, nc, pc = j48_model.predict_with_leaf(review_text)
            print(f"[J48  - C4.5] P(positive | X) = {j_ppos * 100:6.2f}% | P(negative | X) = {(1 - j_ppos) * 100:6.2f}% => {j_lbl.upper()} (Leaf #{nid}: {pc} pos / {nc} neg)")
        if smo_model is not None:
            s_probs = smo_model.predict_proba_single(review_text)
            s_lbl = "positive" if s_probs["positive"] >= s_probs["negative"] else "negative"
            print(f"[SMO Unigram] P(positive | X) = {s_probs['positive'] * 100:6.2f}% | P(negative | X) = {s_probs['negative'] * 100:6.2f}% => {s_lbl.upper()}")
            base_p = s_probs["positive"]
        if smo_bg_model is not None:
            bg_probs = smo_bg_model.predict_proba_single(review_text)
            bg_lbl = "positive" if bg_probs["positive"] >= bg_probs["negative"] else "negative"
            print(f"[SMO Bigram ] P(positive | X) = {bg_probs['positive'] * 100:6.2f}% | P(negative | X) = {bg_probs['negative'] * 100:6.2f}% => {bg_lbl.upper()} (Mặc định - 94.00%)")
            base_p = bg_probs["positive"]
    else:
        base_p = 0.5

    # 4. Phân tích cảm xúc theo khía cạnh (ABSA dùng SMO Bigram + xử lý phủ định tiếng Việt)
    absa_clf = smo_bg_model if smo_bg_model is not None else (smo_model if smo_model is not None else model)
    aspects = analyze_review_aspects(review_text, absa_clf)
    final_label, adj_p = classify_overall_sentiment(review_text, base_p, aspects)
    print(f"Sentiment prediction with data => {{review='{review_text}'}} is : {convert_label(final_label)} [P_pos={adj_p * 100:.1f}%]")
    if aspects:
        print("[Phân tích theo khía cạnh - ABSA (SMO Bigram + Xử lý phủ định)]:")
        tag_map = {"positive": "Hài lòng (Positive)", "neutral": "Trung tính (Neutral)", "negative": "Chưa hài lòng (Neg)"}
        for asp, info in aspects.items():
            tag = tag_map.get(info["label"], info["label"])
            print(f"  - {asp:<24}: {tag:<20} (P_pos = {info['p_pos'] * 100:5.1f}%) | Mệnh đề: '{info['clause']}'")
    print("-" * 65)


def run_demo(model, smo_model=None, j48_model=None, smo_bg_model=None):
    # Kịch bản 1: dữ liệu không hợp lệ
    predict_custom_input(model, "null", smo_model, j48_model, smo_bg_model)
    predict_custom_input(model, "@@@ ### 123456789 ???", smo_model, j48_model, smo_bg_model)
    # Kịch bản 2: bình luận hợp lệ & phủ định trái chiều
    predict_custom_input(model, "Shop giao hàng siêu nhanh, đóng gói cẩn thận, sản phẩm chất lượng đúng mô tả, sẽ ủng hộ tiếp", smo_model, j48_model, smo_bg_model)
    predict_custom_input(model, "Đóng gói quá sơ sài, hộp bị móp méo rò rỉ ra ngoài, nhắn tin shop không phản hồi, rất thất vọng", smo_model, j48_model, smo_bg_model)
    predict_custom_input(model, "giao hàng nhanh, đóng gói chưa tốt, sản phẩm dùng tốt", smo_model, j48_model, smo_bg_model)


def main():
    model = PureNaiveBayesClassifier.load(MODEL_PATH)
    j48_model = PureJ48Classifier.load("j48_model.txt") if os.path.exists("j48_model.txt") else None
    smo_model = PureSMOClassifier.load("smo_model.txt") if os.path.exists("smo_model.txt") else None
    smo_bg_model = PureBigramSMOClassifier.load("smo_bigram_model.txt") if os.path.exists("smo_bigram_model.txt") else None
    print("=" * 65)
    print(" ỨNG DỤNG PHÂN TÍCH CẢM XÚC & ABSA TIẾNG VIỆT - NHÓM 17")
    print(" - Mô hình: SMO Bigram TF-IDF (94%) + SMO + NB + J48 + ABSA")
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
            run_demo(model, smo_model, j48_model, smo_bg_model)
        else:
            predict_custom_input(model, text, smo_model, j48_model, smo_bg_model)


if __name__ == "__main__":
    main()
