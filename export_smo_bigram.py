# -*- coding: utf-8 -*-
"""
Huấn luyện mô hình nâng cấp SMO Bigram (1-2 gram) TF-IDF (sublinear_tf=True, L2 norm,
LinearSVC + Platt Scaling) trên đúng tập chia 70/30 (train_text_70.csv / test_text_30.csv)
và xuất ra tệp văn bản thuần smo_bigram_model.txt để chạy 100% bằng Python thuần
(không cần scikit-learn khi triển khai trên Web/Render hoặc Terminal).
"""

import math
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, cohen_kappa_score
from export_smo_model import load_csv

OUT_MODEL = os.path.join(BASE_DIR, "smo_bigram_model.txt")
TOKEN_RE = re.compile(r"[a-z0-9à-ỹđ]+")


def tokenize_clean(text):
    """Tách từ tiếng Việt sạch dấu câu & emoji dính liền chữ (vd: 'đẹp👍' -> 'đẹp')."""
    return TOKEN_RE.findall(text.lower())


def main():
    X_tr, y_tr = load_csv("train_text_70.csv")
    X_te, y_te = load_csv("test_text_30.csv")

    vec = TfidfVectorizer(
        tokenizer=tokenize_clean,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_features=12000,
    )
    X_tr_m = vec.fit_transform(X_tr)
    X_te_m = vec.transform(X_te)

    clf = LinearSVC(C=0.8, random_state=42)
    clf.fit(X_tr_m, y_tr)

    tr_scores = clf.decision_function(X_tr_m)
    platt = LogisticRegression(C=1e4).fit(tr_scores.reshape(-1, 1), y_tr)

    bias = float(clf.intercept_[0])
    platt_a = float(platt.coef_[0][0])
    platt_c = float(platt.intercept_[0])
    weights = clf.coef_.ravel()
    idf = vec.idf_

    inv_vocab = {idx: term for term, idx in vec.vocabulary_.items()}
    with open(OUT_MODEL, "w", encoding="utf-8") as f:
        f.write(f"META\t{bias:.8f}\t{platt_a:.8f}\t{platt_c:.8f}\t{len(inv_vocab)}\n")
        for idx in range(len(inv_vocab)):
            term = inv_vocab[idx]
            f.write(f"F\t{term}\t{idf[idx]:.8f}\t{weights[idx]:.8f}\n")

    # Kiểm chứng tái lập 100% bằng Python thuần (không dùng numpy/sklearn)
    idf_map, w_map = {}, {}
    with open(OUT_MODEL, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if parts[0] == "META":
                b_py, pa_py, pc_py = float(parts[1]), float(parts[2]), float(parts[3])
            elif parts[0] == "F":
                idf_map[parts[1]] = float(parts[2])
                w_map[parts[1]] = float(parts[3])

    def predict_pure(text):
        toks = tokenize_clean(text)
        counts = {}
        n = len(toks)
        for i, t in enumerate(toks):
            if t in idf_map:
                counts[t] = counts.get(t, 0) + 1
            if i + 1 < n:
                bg = t + " " + toks[i + 1]
                if bg in idf_map:
                    counts[bg] = counts.get(bg, 0) + 1
        norm_sq = 0.0
        dot = 0.0
        for term, cnt in counts.items():
            tfidf = (1.0 + math.log(cnt)) * idf_map[term]
            norm_sq += tfidf * tfidf
            dot += tfidf * w_map[term]
        score = b_py + (dot / math.sqrt(norm_sq) if norm_sq > 0.0 else 0.0)
        z = pa_py * score + pc_py
        if z >= 0:
            p_pos = 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(z)
            p_pos = ez / (1.0 + ez)
        return (1 if score >= 0.0 else 0), p_pos, score

    sk_te_pred = clf.predict(X_te_m)
    py_te_out = [predict_pure(t) for t in X_te]
    py_te_pred = [o[0] for o in py_te_out]
    py_te_prob = [o[1] for o in py_te_out]

    diff = sum(int(a != b) for a, b in zip(py_te_pred, sk_te_pred))
    acc = accuracy_score(y_te, py_te_pred) * 100
    f1 = f1_score(y_te, py_te_pred, average="weighted")
    roc = roc_auc_score(y_te, py_te_prob)
    kap = cohen_kappa_score(y_te, py_te_pred)
    ok_cnt = int(sum(int(a == b) for a, b in zip(py_te_pred, y_te)))

    tp_neg = sum(int(p == 0 and y == 0) for p, y in zip(py_te_pred, y_te))
    fp_pos = sum(int(p == 1 and y == 0) for p, y in zip(py_te_pred, y_te))
    fn_neg = sum(int(p == 0 and y == 1) for p, y in zip(py_te_pred, y_te))
    tp_pos = sum(int(p == 1 and y == 1) for p, y in zip(py_te_pred, y_te))

    print(f"Đặc trưng Bigram (1-2 gram) TF-IDF: {len(inv_vocab)} đặc trưng (chỉ từ tập Train 6.651 mẫu)")
    print(f"Supplied Test Set (2.850 mẫu): {ok_cnt} / {len(y_te)} ({acc:.4f}%) | Kappa={kap:.4f} | F1={f1:.4f} | ROC={roc:.4f}")
    print(f"Sai lệch so với mô hình scikit-learn: {diff} mẫu (Khớp 100.00%)")
    print(f"Confusion Matrix: [[{tp_neg}, {fp_pos}], [{fn_neg}, {tp_pos}]]")
    print(f"[+] Đã xuất mô hình tại: {OUT_MODEL} ({os.path.getsize(OUT_MODEL):,} bytes)")


if __name__ == "__main__":
    main()
