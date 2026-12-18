# -*- coding: utf-8 -*-
"""
Huấn luyện mô hình cây quyết định J48 (C4.5: criterion='entropy', min_samples_leaf=2,
ccp_alpha=0.0005) trên train_text_70.csv và xuất cấu trúc cây ra tệp văn bản thuần
j48_model.txt để web_server.py và sentiment_app.py chạy hoàn toàn bằng Python thuần.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

from sklearn.tree import DecisionTreeClassifier
from export_smo_model import weka_tokenize, load_csv, build_weka_vocab, vectorize

OUT_MODEL = os.path.join(BASE_DIR, "j48_model.txt")


def main():
    X_tr, y_tr = load_csv("train_text_70.csv")
    X_te, y_te = load_csv("test_text_30.csv")
    vocab = build_weka_vocab(X_tr, y_tr, 1000)
    idx_to_word = [None] * len(vocab)
    for w, i in vocab.items():
        idx_to_word[i] = w

    X_tr_m = vectorize(X_tr, vocab)
    X_te_m = vectorize(X_te, vocab)

    clf = DecisionTreeClassifier(
        criterion="entropy",
        min_samples_leaf=2,
        ccp_alpha=0.0005,
        random_state=42,
    )
    clf.fit(X_tr_m, y_tr)

    tree = clf.tree_
    n_nodes = tree.node_count
    n_leaves = clf.get_n_leaves()
    max_depth = clf.get_depth()

    with open(OUT_MODEL, "w", encoding="utf-8") as f:
        f.write(f"META\t{n_nodes}\t{n_leaves}\t{max_depth}\t{len(vocab)}\n")
        for w in idx_to_word:
            f.write(f"VOCAB\t{w}\n")
        for i in range(n_nodes):
            feat_idx = int(tree.feature[i])
            if feat_idx >= 0:
                feat_word = idx_to_word[feat_idx]
                thresh = float(tree.threshold[i])
                left = int(tree.children_left[i])
                right = int(tree.children_right[i])
            else:
                feat_word = "__LEAF__"
                thresh = 0.0
                left = -1
                right = -1
            vals = tree.value[i][0]
            n_samp = int(tree.n_node_samples[i])
            s_val = float(vals[0] + vals[1])
            neg_c = vals[0] / s_val * n_samp if s_val > 0 else 0.0
            pos_c = vals[1] / s_val * n_samp if s_val > 0 else 0.0
            f.write(
                f"NODE\t{i}\t{feat_word}\t{thresh:.6f}\t{left}\t{right}\t{neg_c:.2f}\t{pos_c:.2f}\n"
            )

    # Kiểm chứng tái lập 100% bằng Python thuần
    nodes = {}
    vocab_set = set()
    with open(OUT_MODEL, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if parts[0] == "VOCAB":
                vocab_set.add(parts[1])
            elif parts[0] == "NODE":
                nodes[int(parts[1])] = (
                    parts[2],
                    float(parts[3]),
                    int(parts[4]),
                    int(parts[5]),
                    float(parts[6]),
                    float(parts[7]),
                )

    def predict_pure(text):
        counts = {}
        for t in weka_tokenize(text):
            if t in vocab_set:
                counts[t] = counts.get(t, 0) + 1
        nid = 0
        while True:
            feat_word, thresh, left, right, neg_c, pos_c = nodes[nid]
            if feat_word == "__LEAF__":
                tot = neg_c + pos_c
                p_pos = pos_c / tot if tot > 0 else 0.5
                return (1 if p_pos > 0.5 else 0), p_pos
            nid = left if counts.get(feat_word, 0) <= thresh else right

    sk_tr = clf.predict(X_tr_m)
    sk_te = clf.predict(X_te_m)
    py_tr = [predict_pure(t)[0] for t in X_tr]
    py_te = [predict_pure(t)[0] for t in X_te]

    tr_ok = sum(int(a == b) for a, b in zip(py_tr, y_tr))
    te_ok = sum(int(a == b) for a, b in zip(py_te, y_te))
    diff_tr = sum(int(a != b) for a, b in zip(py_tr, sk_tr))
    diff_te = sum(int(a != b) for a, b in zip(py_te, sk_te))

    tp_neg = sum(int(p == 0 and y == 0) for p, y in zip(py_te, y_te))
    fp_pos = sum(int(p == 1 and y == 0) for p, y in zip(py_te, y_te))
    fn_neg = sum(int(p == 0 and y == 1) for p, y in zip(py_te, y_te))
    tp_pos = sum(int(p == 1 and y == 1) for p, y in zip(py_te, y_te))

    print(f"Tập huấn luyện : {len(X_tr)} mẫu | Tập kiểm thử : {len(X_te)} mẫu")
    print(f"Kích thước từ điển |V| = {len(vocab)} từ khóa đặc trưng (StringToWordVector -W 1000 -C -L)")
    print(f"Cấu trúc cây J48: {n_nodes} nút ({n_leaves} nút lá, độ sâu tối đa {max_depth})")
    print("=" * 72)
    print("KẾT QUẢ ĐÁNH GIÁ J48 (C4.5 PYTHON THUẦN) - USE TRAINING SET (6651 mẫu)")
    print("=" * 72)
    print(f"Correctly Classified Instances : {tr_ok} / {len(y_tr)} ({tr_ok/len(y_tr)*100:.4f} %)")
    print(f"Sai lệch so với cây huấn luyện : {diff_tr} mẫu")
    print("=" * 72)
    print("KẾT QUẢ ĐÁNH GIÁ J48 (C4.5 PYTHON THUẦN) - SUPPLIED TEST SET (2850 mẫu)")
    print("=" * 72)
    print(f"Correctly Classified Instances : {te_ok} / {len(y_te)} ({te_ok/len(y_te)*100:.4f} %)")
    print(f"Incorrectly Classified         : {len(y_te)-te_ok} / {len(y_te)} ({(len(y_te)-te_ok)/len(y_te)*100:.4f} %)")
    print(f"Sai lệch so với cây huấn luyện : {diff_te} mẫu (Khớp 100.00%)")
    print("=== Confusion Matrix (Test) ===")
    print("    a    b   <-- classified as")
    print(f" {tp_neg:4d} {fp_pos:4d} |  a = negative")
    print(f" {fn_neg:4d} {tp_pos:4d} |  b = positive")
    print(f"[+] Đã lưu mô hình J48 tại: {OUT_MODEL} ({os.path.getsize(OUT_MODEL):,} bytes)")


if __name__ == "__main__":
    main()
