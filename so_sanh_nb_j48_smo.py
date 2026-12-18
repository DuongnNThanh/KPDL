# -*- coding: utf-8 -*-
"""
Thực nghiệm mở rộng: So sánh Multinomial Naive Bayes, J48 (C4.5 Decision Tree)
và SMO (Support Vector Machine - Linear Kernel + MinMax Normalization)
trên cùng bộ dữ liệu Shopee Reviews (6.651 Train / 2.850 Test, chỉ dùng văn bản review).

Đảm bảo:
- Không dùng cột rating (chống Target Leakage).
- Bộ từ điển đặc trưng (StringToWordVector -W 1000 -C -L, per-class basis)
  chỉ được xây dựng trên tập huấn luyện (hoặc từng fold trong 10-fold CV)
  để chống Vocabulary Leakage hoàn toàn.
"""

import csv
import json
import time
import numpy as np
from collections import Counter
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score, average_precision_score,
    matthews_corrcoef, mean_absolute_error, root_mean_squared_error, roc_curve
)

TRAIN_PATH = "web-sanpham/train_text_70.csv"
TEST_PATH = "web-sanpham/test_text_30.csv"
DELIMITERS = set(" \r\n\t.,;:'\"()?!")


def load_csv(path):
    texts, labels = [], []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            texts.append(row["review"])
            labels.append(row["label"].strip())
    return texts, np.array([1 if y == "positive" else 0 for y in labels])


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


class WekaStringToWordVector(BaseEstimator, TransformerMixin):
    """Mô phỏng chính xác bộ lọc Weka StringToWordVector (-W 1000 -C -L):
    - Tách từ theo DELIMITERS chuẩn của Weka WordTokenizer, viết thường (-L)
    - Giữ top words_to_keep từ phổ biến nhất cho MỖI lớp (per-class basis)
    - Xuất ma trận tần suất từ (-C: outputWordCounts=True)
    """
    def __init__(self, words_to_keep=1000):
        self.words_to_keep = words_to_keep

    def fit(self, X, y=None):
        tokenized = [weka_tokenize(t) for t in X]
        vocab_set = set()
        if y is not None:
            for cls in np.unique(y):
                counts = Counter()
                for toks, lbl in zip(tokenized, y):
                    if lbl == cls:
                        counts.update(toks)
                sorted_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                if len(sorted_items) > self.words_to_keep:
                    cutoff = sorted_items[self.words_to_keep - 1][1]
                else:
                    cutoff = 1
                for w, c in sorted_items:
                    if c >= cutoff:
                        vocab_set.add(w)
        else:
            counts = Counter()
            for toks in tokenized:
                counts.update(toks)
            for w, _ in counts.most_common(self.words_to_keep):
                vocab_set.add(w)
        self.vocab_ = {w: i for i, w in enumerate(sorted(vocab_set))}
        return self

    def transform(self, X):
        rows, cols, data = [], [], []
        vocab = self.vocab_
        for r_idx, text in enumerate(X):
            cnt = Counter(t for t in weka_tokenize(text) if t in vocab)
            for w, c in cnt.items():
                rows.append(r_idx)
                cols.append(vocab[w])
                data.append(float(c))
        return csr_matrix((data, (rows, cols)), shape=(len(X), len(vocab)), dtype=np.float64)


def compute_metrics(y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred) * 100.0
    correct = int(np.sum(y_true == y_pred))
    incorrect = int(len(y_true) - correct)
    kappa = cohen_kappa_score(y_true, y_pred)
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])  # row 0 = neg, row 1 = pos
    mcc = matthews_corrcoef(y_true, y_pred)
    roc = roc_auc_score(y_true, y_prob)
    prc_pos = average_precision_score(y_true, y_prob)
    prc_neg = average_precision_score(1 - y_true, 1 - y_prob)
    w_prc = (prc_neg * sup[0] + prc_pos * sup[1]) / len(y_true)
    mae = mean_absolute_error(y_true, y_prob)
    rmse = root_mean_squared_error(y_true, y_prob)
    # FP rates
    tn, fp, fn, tp = cm.ravel()
    fpr_neg = fn / (fn + tp) if (fn + tp) else 0.0
    fpr_pos = fp / (tn + fp) if (tn + fp) else 0.0
    w_fpr = (fpr_neg * sup[0] + fpr_pos * sup[1]) / len(y_true)
    return {
        "total": int(len(y_true)),
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": round(acc, 4),
        "kappa": round(float(kappa), 4),
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
        "mcc": round(float(mcc), 4),
        "roc_area": round(float(roc), 4),
        "prc_area": round(float(w_prc), 4),
        "weighted_precision": round(float(w_prec), 4),
        "weighted_recall": round(float(w_rec), 4),
        "weighted_f1": round(float(w_f1), 4),
        "weighted_fpr": round(float(w_fpr), 4),
        "per_class": {
            "negative": {
                "tp_rate": round(float(rec[0]), 4),
                "fp_rate": round(float(fpr_neg), 4),
                "precision": round(float(prec[0]), 4),
                "recall": round(float(rec[0]), 4),
                "f1": round(float(f1[0]), 4),
                "support": int(sup[0]),
            },
            "positive": {
                "tp_rate": round(float(rec[1]), 4),
                "fp_rate": round(float(fpr_pos), 4),
                "precision": round(float(prec[1]), 4),
                "recall": round(float(rec[1]), 4),
                "f1": round(float(f1[1]), 4),
                "support": int(sup[1]),
            },
        },
        "confusion_matrix": cm.tolist(),  # [[tn, fp], [fn, tp]]
    }


def make_models():
    return {
        "NaiveBayesMultinomial": Pipeline([
            ("stwv", WekaStringToWordVector(words_to_keep=1000)),
            ("clf", MultinomialNB(alpha=1.0)),
        ]),
        "J48": Pipeline([
            ("stwv", WekaStringToWordVector(words_to_keep=1000)),
            # C4.5 / J48: entropy split, minNumObj=2, cost-complexity post-pruning (ccp_alpha=0.0005)
            ("clf", DecisionTreeClassifier(
                criterion="entropy",
                min_samples_leaf=2,
                ccp_alpha=0.0005,
                random_state=42,
            )),
        ]),
        "SMO": Pipeline([
            ("stwv", WekaStringToWordVector(words_to_keep=1000)),
            # Weka SMO default: Normalize features to [0, 1] (-N 0), Linear PolyKernel (-E 1.0), C=1.0
            ("norm", MaxAbsScaler()),
            ("clf", SVC(kernel="linear", C=1.0, probability=False, random_state=42)),
        ]),
    }


def get_probs(pipe, X, calibrator=None):
    if hasattr(pipe, "predict_proba"):
        try:
            return pipe.predict_proba(X)[:, 1]
        except Exception:
            pass
    scores = pipe.decision_function(X).reshape(-1, 1)
    if calibrator is not None:
        return calibrator.predict_proba(scores)[:, 1]
    return 1.0 / (1.0 + np.exp(-scores.ravel()))


def main():
    X_train, y_train = load_csv(TRAIN_PATH)
    X_test, y_test = load_csv(TEST_PATH)

    vec = WekaStringToWordVector(words_to_keep=1000).fit(X_train, y_train)
    print(f"Vocab size on Train (per-class top 1000): {len(vec.vocab_)}")

    models = make_models()
    results = {}
    roc_curves = {}
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)

    for name, pipe in models.items():
        print(f"\n{'='*70}\nRunning {name}...\n{'='*70}")
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        # Fit Platt logistic calibrator on training decision_function for SMO (like Weka -M)
        cal = None
        if name == "SMO":
            tr_scores = pipe.decision_function(X_train).reshape(-1, 1)
            cal = LogisticRegression().fit(tr_scores, y_train)

        # 1. Use training set
        t1 = time.perf_counter()
        y_pred_tr = pipe.predict(X_train)
        y_prob_tr = get_probs(pipe, X_train, cal)
        tr_eval_time = time.perf_counter() - t1
        m_train = compute_metrics(y_train, y_pred_tr, y_prob_tr)

        # 2. Supplied test set
        t2 = time.perf_counter()
        y_pred_te = pipe.predict(X_test)
        y_prob_te = get_probs(pipe, X_test, cal)
        te_eval_time = time.perf_counter() - t2
        m_test = compute_metrics(y_test, y_pred_te, y_prob_te)

        # ROC curve points for plotting
        fpr_arr, tpr_arr, _ = roc_curve(y_test, y_prob_te)
        roc_curves[name] = {
            "fpr": [round(float(x), 5) for x in fpr_arr],
            "tpr": [round(float(x), 5) for x in tpr_arr],
            "auc": m_test["roc_area"],
        }

        # 3. 10-fold Cross-validation (vocab built inside each fold -> zero leakage!)
        t3 = time.perf_counter()
        y_prob_cv = np.zeros(len(y_train))
        y_pred_cv = np.zeros(len(y_train), dtype=int)
        for tr_idx, va_idx in skf.split(X_train, y_train):
            X_tr_f = [X_train[i] for i in tr_idx]
            X_va_f = [X_train[i] for i in va_idx]
            fold_pipe = make_models()[name]
            fold_pipe.fit(X_tr_f, y_train[tr_idx])
            f_cal = None
            if name == "SMO":
                f_cal = LogisticRegression().fit(
                    fold_pipe.decision_function(X_tr_f).reshape(-1, 1), y_train[tr_idx]
                )
            y_pred_cv[va_idx] = fold_pipe.predict(X_va_f)
            y_prob_cv[va_idx] = get_probs(fold_pipe, X_va_f, f_cal)
        cv_time = time.perf_counter() - t3
        m_cv = compute_metrics(y_train, y_pred_cv, y_prob_cv)

        extra = {}
        if name == "J48":
            tree = pipe.named_steps["clf"].tree_
            extra["n_leaves"] = int(pipe.named_steps["clf"].get_n_leaves())
            extra["tree_size"] = int(tree.node_count)
            extra["max_depth"] = int(pipe.named_steps["clf"].get_depth())
            # Top 10 most important features
            imp = pipe.named_steps["clf"].feature_importances_
            inv_vocab = {idx: w for w, idx in pipe.named_steps["stwv"].vocab_.items()}
            top_idx = np.argsort(imp)[::-1][:10]
            extra["top_features"] = [(inv_vocab[i], round(float(imp[i]), 4)) for i in top_idx if imp[i] > 0]
        elif name == "SMO":
            clf = pipe.named_steps["clf"]
            extra["n_support_vectors"] = [int(x) for x in clf.n_support_]
            extra["total_support_vectors"] = int(sum(clf.n_support_))
            # Top positive and negative weight features
            w_coef = clf.coef_.toarray().ravel()
            inv_vocab = {idx: w for w, idx in pipe.named_steps["stwv"].vocab_.items()}
            top_pos = np.argsort(w_coef)[::-1][:10]
            top_neg = np.argsort(w_coef)[:10]
            extra["top_positive_words"] = [(inv_vocab[i], round(float(w_coef[i]), 4)) for i in top_pos]
            extra["top_negative_words"] = [(inv_vocab[i], round(float(w_coef[i]), 4)) for i in top_neg]

        results[name] = {
            "train_time_sec": round(train_time, 3),
            "test_time_sec": round(te_eval_time, 3),
            "cv_time_sec": round(cv_time, 3),
            "train": m_train,
            "cv10": m_cv,
            "test": m_test,
            "extra": extra,
        }

        print(f"  Train time: {train_time:.3f}s | CV10 time: {cv_time:.3f}s | Test time: {te_eval_time:.3f}s")
        print(f"  Use training set : Acc={m_train['accuracy']:.4f}% ({m_train['correct']}/{m_train['total']}), Kappa={m_train['kappa']:.4f}, F1={m_train['weighted_f1']:.4f}, ROC={m_train['roc_area']:.4f}")
        print(f"  10-fold CV       : Acc={m_cv['accuracy']:.4f}% ({m_cv['correct']}/{m_cv['total']}), Kappa={m_cv['kappa']:.4f}, F1={m_cv['weighted_f1']:.4f}, ROC={m_cv['roc_area']:.4f}")
        print(f"  Supplied test set: Acc={m_test['accuracy']:.4f}% ({m_test['correct']}/{m_test['total']}), Kappa={m_test['kappa']:.4f}, F1={m_test['weighted_f1']:.4f}, ROC={m_test['roc_area']:.4f}")
        print(f"  Test CM [[TN, FP], [FN, TP]]: {m_test['confusion_matrix']}")
        if extra:
            print(f"  Extra: {extra}")

    out_path = r"C:\Users\LENOVO\.gemini\antigravity\brain\a55743e6-3693-4714-b4af-7120144a40fa\scratch\cls_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"vocab_size": len(vec.vocab_), "results": results, "roc_curves": roc_curves}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
