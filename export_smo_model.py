# -*- coding: utf-8 -*-
"""
Huấn luyện mô hình SMO (Linear SVM + MaxAbsScaler + Platt Scaling) trên train_text_70.csv
và xuất ra tệp văn bản thuần smo_model.txt để web_server.py và sentiment_app.py chạy
hoàn toàn bằng Python thuần (không cần scikit-learn khi triển khai lên Render).
"""

import csv
import math
import os
import numpy as np
from collections import Counter
from scipy.sparse import csr_matrix
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

os.chdir(os.path.dirname(os.path.abspath(__file__)))
DELIMITERS = set(" \r\n\t.,;:'\"()?!")


def weka_tokenize(text):
    tokens, cur = [], []
    for ch in text.lower():
        if ch in DELIMITERS:
            if cur:
                tokens.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        tokens.append("".join(cur))
    return tokens


def load_csv(path):
    texts, labels = [], []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            texts.append(row["review"])
            labels.append(1 if row["label"].strip() == "positive" else 0)
    return texts, np.array(labels)


def build_weka_vocab(texts, labels, words_to_keep=1000):
    tokenized = [weka_tokenize(t) for t in texts]
    vocab_set = set()
    for cls in (0, 1):
        counts = Counter()
        for toks, lbl in zip(tokenized, labels):
            if lbl == cls:
                counts.update(toks)
        sorted_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        cutoff = sorted_items[words_to_keep - 1][1] if len(sorted_items) > words_to_keep else 1
        for w, c in sorted_items:
            if c >= cutoff:
                vocab_set.add(w)
    return {w: i for i, w in enumerate(sorted(vocab_set))}


def vectorize(texts, vocab):
    rows, cols, data = [], [], []
    for r_idx, t in enumerate(texts):
        cnt = Counter(tok for tok in weka_tokenize(t) if tok in vocab)
        for w, c in cnt.items():
            rows.append(r_idx)
            cols.append(vocab[w])
            data.append(float(c))
    return csr_matrix((data, (rows, cols)), shape=(len(texts), len(vocab)), dtype=np.float64)


def main():
    X_tr, y_tr = load_csv("train_text_70.csv")
    X_te, y_te = load_csv("test_text_30.csv")
    vocab = build_weka_vocab(X_tr, y_tr, 1000)
    X_tr_m = vectorize(X_tr, vocab)
    X_te_m = vectorize(X_te, vocab)

    scaler = MaxAbsScaler().fit(X_tr_m)
    X_tr_s = scaler.transform(X_tr_m)
    X_te_s = scaler.transform(X_te_m)

    clf = SVC(kernel="linear", C=1.0, probability=False, random_state=42).fit(X_tr_s, y_tr)
    tr_scores = clf.decision_function(X_tr_s).reshape(-1, 1)
    cal = LogisticRegression().fit(tr_scores, y_tr)

    # Effective per-word weight after folding MaxAbsScaler: eff_w[w] = w[w] / max_abs[w]
    w_raw = clf.coef_.toarray().ravel()
    scales = scaler.scale_
    eff_w = np.where(scales > 0, w_raw / scales, 0.0)
    bias = float(clf.intercept_[0])
    platt_a = float(cal.coef_[0, 0])
    platt_c = float(cal.intercept_[0])

    # Save pure text model
    inv_vocab = {i: w for w, i in vocab.items()}
    with open("smo_model.txt", "w", encoding="utf-8") as f:
        f.write(f"META\t{bias!r}\t{platt_a!r}\t{platt_c!r}\n")
        for i in range(len(vocab)):
            f.write(f"W\t{inv_vocab[i]}\t{float(eff_w[i])!r}\n")

    # Verify exact match using pure Python dot product!
    w_dict = {inv_vocab[i]: float(eff_w[i]) for i in range(len(vocab))}
    correct = 0
    for text, lbl in zip(X_te, y_te):
        score = bias
        for tok in weka_tokenize(text):
            if tok in w_dict:
                score += w_dict[tok]
        pred = 1 if score >= 0.0 else 0
        if pred == lbl:
            correct += 1
    acc = correct / len(y_te) * 100.0
    print(f"Exported smo_model.txt ({len(vocab)} words) | Pure-Python Test Acc = {acc:.4f}% ({correct}/{len(y_te)})")

    # Print concrete example calculation for Section 3.4.2!
    sample = "Giao hàng nhanh, đóng gói cẩn thận, chất lượng tốt"
    toks = weka_tokenize(sample)
    s_val = bias
    contribs = []
    for tok in toks:
        wt = w_dict.get(tok, 0.0)
        s_val += wt
        contribs.append((tok, round(wt, 4)))
    p_pos = 1.0 / (1.0 + math.exp(-(platt_a * s_val + platt_c)))
    print(f"\nExample SMO calculation for: {sample!r}")
    print(f"  bias b = {bias:.4f}")
    print(f"  word weights: {contribs}")
    print(f"  decision score f(x) = {s_val:.4f} -> P(positive | x) = {p_pos*100:.2f}%")


if __name__ == "__main__":
    main()
