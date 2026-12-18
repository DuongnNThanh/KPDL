# -*- coding: utf-8 -*-
"""
Mở rộng Bài toán: Phân tích cảm xúc theo khía cạnh (Aspect-Based Sentiment Analysis - ABSA)
trên bộ dữ liệu Shopee Reviews (9.501 mẫu sạch; chia 6.651 Train / 2.850 Test không rò rỉ).
So sánh 3 thuật toán: Multinomial Naive Bayes, J48 (C4.5) và SMO (Linear SVM).
"""

import csv
import json
import re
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
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix
)

CLEAN_PATH = "web-sanpham/cleaned_text_dataset.csv"
TRAIN_PATH = "web-sanpham/train_text_70.csv"
TEST_PATH = "web-sanpham/test_text_30.csv"
DELIMITERS = set(" \r\n\t.,;:'\"()?!")

ASPECT_LEXICON = {
    "Chất lượng sản phẩm": [
        "chất lượng", "chat luong", "đúng với mô tả", "dung voi mo ta", "đúng mô tả", "dung mo ta",
        "mùi hương", "mui huong", "hương thơm", "huong thom", "hương vị", "huong vi",
        "thơm", "thom", "công dụng", "cong dung", "hiệu quả", "hieu qua",
        "chính hãng", "chinh hang", "hàng giả", "hang gia", "hàng nhái", "hang nhai", "fake", "pha ke",
        "chất liệu", "chat lieu", "màu sắc", "mau sac", "kích ứng", "kich ung", "dị ứng", "di ung",
        "hết hạn", "het han", "cận date", "can date", "hạn sử dụng", "han su dung", "hsd",
        "hư hỏng", "hu hong", "bị hỏng", "bi hong", "bị lỗi", "bi loi", "hàng lỗi", "hang loi",
        "lợi ích", "loi ich", "sản phẩm", "san pham", "hàng tốt", "hang tot", "dùng tốt", "dung tot",
        "xài tốt", "xai tot", "dùng thích", "xài thích", "ngon", "mềm mịn", "dịu nhẹ", "rất tốt", "rat tot",
        "kém chất lượng", "kem chat luong", "hàng đểu", "hang deu", "không đúng mô tả", "khong dung mo ta",
        "sử dụng", "su dung", "cấp ẩm", "dưỡng ẩm", "làm sạch", "tẩy trang", "sữa rửa mặt", "kem chống nắng"
    ],
    "Giao hàng & Vận chuyển": [
        "giao hàng", "giao hang", "vận chuyển", "van chuyen", "ship", "shiper", "shipper",
        "giao nhanh", "giao chậm", "giao cham", "giao lâu", "giao lau", "giao trễ", "giao tre",
        "giao tới", "giao toi", "nhận hàng", "nhan hang", "nhận được hàng", "nhan duoc hang",
        "bưu tá", "buu ta", "đơn vị vận chuyển", "don vi van chuyen", "hỏa tốc", "hoa toc",
        "giao đúng hẹn", "giao dung hen", "giao siêu nhanh", "giao cực nhanh", "giao hơi lâu",
        "đợi hàng", "chờ hàng", "thời gian giao", "nhanh chóng", "chuyển phát"
    ],
    "Đóng gói & Bao bì": [
        "đóng gói", "dong goi", "bao bì", "bao bi", "mẫu mã", "mau ma",
        "chống sốc", "chong soc", "bọc xốp", "boc xop", "bọc kỹ", "bọc kĩ", "gói kỹ", "gói kĩ",
        "gói cẩn thận", "đóng cẩn thận", "hộp móp", "móp méo", "mop meo", "bị móp", "bi mop",
        "bị vỡ", "bi vo", "bị bể", "bi be", "bị đổ", "bi do", "bị chảy", "bi chay", "bị tràn",
        "bị rách", "bi rach", "rò rỉ", "ro ri", "sơ sài", "so sai", "cẩn thận", "can than",
        "chắc chắn", "chac chan", "nguyên seal", "tem niêm phong", "vỏ hộp", "vo hop", "hộp bị",
        "nát bét", "bị nát", "tuột nắp", "vỡ nắp", "nứt", "bọc hàng", "gói hàng"
    ],
    "Giá cả": [
        "giá cả", "gia ca", "giá thành", "gia thanh", "giá rẻ", "gia re", "giá tốt", "gia tot",
        "giá hợp lý", "gia hop ly", "giá phải chăng", "giá ok", "giá ổn", "giá cao", "giá đắt",
        "giá mắc", "tầm giá", "tam gia", "đáng tiền", "dang tien", "xứng đáng", "xung dang",
        "phí tiền", "phi tien", "tốn tiền", "ton tien", "tiếc tiền", "tiec tien", "mất tiền",
        "rất rẻ", "siêu rẻ", "hơi đắt", "quá đắt", "hơi mắc", "quá mắc", "rẻ hơn",
        "săn sale", "san sale", "flash sale", "voucher", "khuyến mãi", "khuyen mai",
        "ưu đãi", "uu dai", "phí ship", "phi ship", "freeship", "giảm giá", "giam gia", "hời",
        "giá tiền", "gia tien", "giá này", "gia nay", "mức giá", "muc gia", "giá bán", "gia ban",
        "giá hơi", "giá quá", "giá siêu", "giá cực", "rẻ", "đắt", "mắc"
    ],
    "Dịch vụ & Tư vấn Shop": [
        "shop", "chủ shop", "chu shop", "nhân viên", "nhan vien", "tư vấn", "tu van",
        "nhiệt tình", "nhiet tinh", "thân thiện", "than thien", "chu đáo", "chu dao",
        "rep tin", "rep nhanh", "trả lời", "tra loi", "phản hồi", "phan hoi", "thái độ", "thai do",
        "đổi trả", "doi tra", "hoàn tiền", "hoan tien", "trả hàng", "tra hang", "bảo hành", "bao hanh",
        "tặng quà", "tang qua", "quà tặng", "qua tang", "tặng kèm", "tang kem",
        "giao thiếu", "giao thieu", "giao nhầm", "giao nham", "giao sai", "giao sai",
        "thiếu hàng", "thieu hang", "nhầm hàng", "nham hang", "sai hàng", "sai hang",
        "gửi thiếu", "gửi sai", "gửi nhầm", "nhắn tin", "nhan tin", "inbox", "chăm sóc khách",
        "uy tín", "uy tin", "lừa đảo", "lua dao", "phục vụ", "phuc vu", "cskh", "hỗ trợ", "ho tro"
    ],
}

def make_pat(kws):
    parts = [r"(?<![a-zA-Z0-9à-ỹđ])" + re.escape(k) + r"(?![a-zA-Z0-9à-ỹđ])" for k in sorted(kws, key=len, reverse=True)]
    return re.compile("|".join(parts))

ASPECT_PATTERNS = {a: make_pat(kws) for a, kws in ASPECT_LEXICON.items()}

CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.,;!?\n]+|\b(?:nhưng mà|nhưng|tuy nhiên|mỗi tội|chỉ có điều|tuy vậy|nhung ma|nhung|tuy nhien|moi toi)\b)",
    flags=re.IGNORECASE,
)


def split_clauses(text):
    parts = CLAUSE_SPLIT_RE.split(text)
    clauses = [p.strip() for p in parts if p and p.strip()]
    return clauses if clauses else [text.strip()]


def detect_aspects(text):
    low = text.lower()
    return [a for a, pat in ASPECT_PATTERNS.items() if pat.search(low)]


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
    def __init__(self, words_to_keep=800):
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
                cutoff = sorted_items[self.words_to_keep - 1][1] if len(sorted_items) > self.words_to_keep else 1
                for w, c in sorted_items:
                    if c >= cutoff:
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


def load_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append((r["review"], 1 if r["label"].strip() == "positive" else 0))
    return rows


def make_absa_models():
    return {
        "NaiveBayesMultinomial": Pipeline([
            ("stwv", WekaStringToWordVector(words_to_keep=800)),
            ("clf", MultinomialNB(alpha=1.0)),
        ]),
        "J48": Pipeline([
            ("stwv", WekaStringToWordVector(words_to_keep=800)),
            ("clf", DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, ccp_alpha=0.0005, random_state=42)),
        ]),
        "SMO": Pipeline([
            ("stwv", WekaStringToWordVector(words_to_keep=800)),
            ("norm", MaxAbsScaler()),
            ("clf", SVC(kernel="linear", C=1.0, probability=False, random_state=42)),
        ]),
    }


def predict_prob_pos(pipe, X, cal=None):
    if cal is not None:
        return cal.predict_proba(pipe.decision_function(X).reshape(-1, 1))[:, 1]
    return pipe.predict_proba(X)[:, 1]


def main():
    clean_rows = load_csv(CLEAN_PATH)
    train_rows = load_csv(TRAIN_PATH)
    test_rows = load_csv(TEST_PATH)

    # 1. Dataset-level Aspect EDA (on 9,501 clean reviews)
    aspect_eda = {}
    multi_counts = Counter()
    cooc = {a: {b: 0 for b in ASPECT_LEXICON} for a in ASPECT_LEXICON}
    for text, lbl in clean_rows:
        found = detect_aspects(text)
        multi_counts[len(found)] += 1
        for a in found:
            if a not in aspect_eda:
                aspect_eda[a] = {"total": 0, "negative": 0, "positive": 0}
            aspect_eda[a]["total"] += 1
            if lbl == 1:
                aspect_eda[a]["positive"] += 1
            else:
                aspect_eda[a]["negative"] += 1
            for b in found:
                cooc[a][b] += 1

    for a in ASPECT_LEXICON:
        s = aspect_eda[a]
        s["pct_dataset"] = round(s["total"] / len(clean_rows) * 100, 2)
        s["pct_negative"] = round(s["negative"] / s["total"] * 100, 2)
        s["pct_positive"] = round(s["positive"] / s["total"] * 100, 2)

    covered = sum(v for k, v in multi_counts.items() if k > 0)
    multi_2plus = sum(v for k, v in multi_counts.items() if k >= 2)
    print(f"ABSA Coverage: {covered}/{len(clean_rows)} ({covered/len(clean_rows)*100:.2f}%), >=2 aspects: {multi_2plus} ({multi_2plus/len(clean_rows)*100:.2f}%)")
    for a, s in aspect_eda.items():
        print(f"  {a:<26}: {s['total']:4d} ({s['pct_dataset']:5.2f}%) | Neg: {s['negative']:4d} ({s['pct_negative']:5.2f}%) | Pos: {s['positive']:4d} ({s['pct_positive']:5.2f}%)")

    # 2. Train & evaluate MNB, J48, SMO per aspect on 70/30 split
    aspect_results = {}
    trained_smo_models = {}
    trained_nb_models = {}

    for aspect in ASPECT_LEXICON:
        tr_sub = [(t, y) for t, y in train_rows if ASPECT_PATTERNS[aspect].search(t.lower())]
        te_sub = [(t, y) for t, y in test_rows if ASPECT_PATTERNS[aspect].search(t.lower())]
        X_tr = [t for t, _ in tr_sub]
        y_tr = np.array([y for _, y in tr_sub])
        X_te = [t for t, _ in te_sub]
        y_te = np.array([y for _, y in te_sub])

        aspect_results[aspect] = {
            "n_train": len(X_tr),
            "n_test": len(X_te),
            "test_neg": int(np.sum(y_te == 0)),
            "test_pos": int(np.sum(y_te == 1)),
            "models": {},
        }

        print(f"\n--- Aspect: {aspect} (Train={len(X_tr)}, Test={len(X_te)}) ---")
        for m_name, pipe in make_absa_models().items():
            pipe.fit(X_tr, y_tr)
            cal = None
            if m_name == "SMO":
                cal = LogisticRegression().fit(pipe.decision_function(X_tr).reshape(-1, 1), y_tr)
            y_pred = pipe.predict(X_te)
            y_prob = predict_prob_pos(pipe, X_te, cal)
            acc = accuracy_score(y_te, y_pred) * 100.0
            kappa = cohen_kappa_score(y_te, y_pred)
            w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(y_te, y_pred, average="weighted", zero_division=0)
            roc = roc_auc_score(y_te, y_prob)
            cm = confusion_matrix(y_te, y_pred, labels=[0, 1]).tolist()
            aspect_results[aspect]["models"][m_name] = {
                "accuracy": round(float(acc), 2),
                "kappa": round(float(kappa), 4),
                "precision": round(float(w_prec), 4),
                "recall": round(float(w_rec), 4),
                "f1": round(float(w_f1), 4),
                "roc_area": round(float(roc), 4),
                "confusion_matrix": cm,
            }
            print(f"  {m_name:<22}: Acc={acc:6.2f}% | Kappa={kappa:.4f} | F1={w_f1:.4f} | ROC={roc:.4f}")
            if m_name == "SMO":
                trained_smo_models[aspect] = (pipe, cal)
            elif m_name == "NaiveBayesMultinomial":
                trained_nb_models[aspect] = pipe

    # Macro average across all 5 aspects
    macro_avg = {}
    for m_name in ["NaiveBayesMultinomial", "J48", "SMO"]:
        accs = [aspect_results[a]["models"][m_name]["accuracy"] for a in ASPECT_LEXICON]
        f1s = [aspect_results[a]["models"][m_name]["f1"] for a in ASPECT_LEXICON]
        rocs = [aspect_results[a]["models"][m_name]["roc_area"] for a in ASPECT_LEXICON]
        kappas = [aspect_results[a]["models"][m_name]["kappa"] for a in ASPECT_LEXICON]
        macro_avg[m_name] = {
            "accuracy": round(float(np.mean(accs)), 2),
            "kappa": round(float(np.mean(kappas)), 4),
            "f1": round(float(np.mean(f1s)), 4),
            "roc_area": round(float(np.mean(rocs)), 4),
        }
    print("\n=== Macro Average across 5 Aspects (Test 30%) ===")
    for m_name, vals in macro_avg.items():
        print(f"  {m_name:<22}: Acc={vals['accuracy']:6.2f}% | Kappa={vals['kappa']:.4f} | F1={vals['f1']:.4f} | ROC={vals['roc_area']:.4f}")

    # 3. Clause-level Mixed-Sentiment ABSA Analysis (using SMO global/aspect classifiers)
    # Train a global SMO model on full 6,651 Train for clean clause scoring
    global_smo = make_absa_models()["SMO"]
    X_tr_all = [t for t, _ in train_rows]
    y_tr_all = np.array([y for _, y in train_rows])
    global_smo.fit(X_tr_all, y_tr_all)
    global_cal = LogisticRegression().fit(global_smo.decision_function(X_tr_all).reshape(-1, 1), y_tr_all)

    def analyze_mixed_review(review_text):
        clauses = split_clauses(review_text)
        aspect_clauses = {a: [] for a in ASPECT_LEXICON}
        for cl in clauses:
            for a in detect_aspects(cl):
                aspect_clauses[a].append(cl)
        out = {}
        for a, cl_list in aspect_clauses.items():
            if not cl_list:
                continue
            combined = ". ".join(cl_list)
            # Combine clause-specific SMO aspect model + global SMO for balanced probability on short clauses
            asp_pipe, asp_cal = trained_smo_models[a]
            p_asp = float(predict_prob_pos(asp_pipe, [combined], asp_cal)[0])
            p_glb = float(predict_prob_pos(global_smo, [combined], global_cal)[0])
            p_pos = 0.5 * p_asp + 0.5 * p_glb
            lbl = "Positive" if p_pos >= 0.5 else "Negative"
            out[a] = {
                "clause": combined,
                "sentiment": lbl,
                "prob_positive": round(p_pos * 100, 1),
            }
        return out

    # Test on real mixed reviews from test set + illustrative Shopee cases
    demo_reviews = [
        "Sản phẩm chất lượng tốt, mùi thơm dịu nhẹ nhưng giao hàng quá chậm và hộp đóng gói bị móp méo",
        "Giá rẻ đáng tiền, shop tư vấn nhiệt tình nhưng giao thiếu hàng và đóng gói sơ sài bị đổ chảy",
        "Đóng gói cẩn thận chắc chắn, shipper giao hàng siêu nhanh, chất lượng đúng với mô tả sẽ ủng hộ shop tiếp",
        "Hàng giả kém chất lượng, dùng bị kích ứng da, giá đắt mà shop không trả lời tin nhắn đổi trả",
    ]
    # Also find real mixed-sentiment reviews from test_rows!
    real_mixed_examples = []
    for text, lbl in test_rows:
        if 60 <= len(text) <= 220 and any(w in text.lower() for w in ["nhưng", "tuy nhiên", "mỗi tội"]):
            res = analyze_mixed_review(text)
            sentiments = {v["sentiment"] for v in res.values()}
            if len(res) >= 2 and len(sentiments) == 2:
                real_mixed_examples.append({
                    "review": text,
                    "overall_label": "positive" if lbl == 1 else "negative",
                    "aspects": res,
                })
                if len(real_mixed_examples) >= 5:
                    break

    demo_outputs = [{"review": r, "aspects": analyze_mixed_review(r)} for r in demo_reviews]
    print("\n=== Demo Mixed-Sentiment ABSA ===")
    for item in demo_outputs:
        print(f"Review: {item['review']}")
        for a, info in item["aspects"].items():
            print(f"  - {a}: {info['sentiment']} (P_pos={info['prob_positive']}%) | Clause: '{info['clause']}'")
    print("\n=== Real Mixed-Sentiment Examples from Test Set (2,850 samples) ===")
    for item in real_mixed_examples[:3]:
        print(f"Review ({item['overall_label']}): {item['review']}")
        for a, info in item["aspects"].items():
            print(f"  - {a}: {info['sentiment']} (P_pos={info['prob_positive']}%) | Clause: '{info['clause']}'")

    out_path = r"C:\Users\LENOVO\.gemini\antigravity\brain\a55743e6-3693-4714-b4af-7120144a40fa\scratch\absa_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_reviews": len(clean_rows),
            "covered_reviews": covered,
            "coverage_pct": round(covered / len(clean_rows) * 100, 2),
            "multi_aspect_2plus": multi_2plus,
            "multi_aspect_2plus_pct": round(multi_2plus / len(clean_rows) * 100, 2),
            "multi_aspect_dist": dict(sorted(multi_counts.items())),
            "aspect_eda": aspect_eda,
            "cooccurrence": cooc,
            "aspect_classification": aspect_results,
            "macro_avg": macro_avg,
            "demo_mixed": demo_outputs,
            "real_mixed_test": real_mixed_examples,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved ABSA results to {out_path}")


if __name__ == "__main__":
    main()
