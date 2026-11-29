# -*- coding: utf-8 -*-
"""
SCRIPT PHỤ TRỢ (thay thế các bước làm trên Weka ở Chương 2)
-----------------------------------------------------------
Tạo 2 tệp train_text_70.csv (6.651 mẫu) và test_text_30.csv (2.850 mẫu)
từ dữ liệu gốc, mô phỏng đúng các bước nhóm đã làm trên Weka:
  1. Đọc combined_reviews_dataset.csv (9.599 có dấu + 1.348 không dấu) -> 10.947 bản ghi
  2. Khử trùng lặp theo id (giữ bản xuất hiện đầu tiên)        -> 9.619 bản ghi
  3. Chuẩn hóa ký tự xuống dòng / ký tự điều khiển / U+FFFC / dấu ngoặc kép
  4. Lọc 118 bản ghi mâu thuẫn (1-2 sao mà positive, 4-5 sao mà negative) -> 9.501
  5. Bỏ cột id, rating -> chỉ còn (review, label)
  6. Randomize (randomSeed = 42)  - mô phỏng java.util.Random của Weka
  7. RemovePercentage 30%: 2.850 mẫu đầu -> Test, 6.651 mẫu còn lại -> Train

Nếu nhóm đã có 2 tệp train/test xuất trực tiếp từ Weka thì KHÔNG cần chạy script này,
chỉ cần chép 2 tệp đó vào cùng thư mục với train_naive_bayes.py.
"""

import csv

RAW_PATH = "data/combined_reviews_dataset.csv"   # 10.947 bản ghi (id, review, rating, label) - nguồn Kaggle
CLEAN_PATH = "cleaned_text_dataset.csv"
TRAIN_PATH = "train_text_70.csv"
TEST_PATH = "test_text_30.csv"


class JavaRandom:
    """Mô phỏng java.util.Random (bộ sinh số ngẫu nhiên Weka dùng trong bộ lọc Randomize)."""
    MASK = (1 << 48) - 1

    def __init__(self, seed):
        self.seed = (seed ^ 0x5DEECE66D) & self.MASK

    def next_bits(self, bits):
        self.seed = (self.seed * 0x5DEECE66D + 0xB) & self.MASK
        return self.seed >> (48 - bits)

    def next_int(self, bound):
        if (bound & -bound) == bound:
            return (bound * self.next_bits(31)) >> 31
        while True:
            bits = self.next_bits(31)
            val = bits % bound
            if bits - val + (bound - 1) < (1 << 31):
                return val


def clean_text(text):
    text = str(text).replace("￼", " ").replace('"', " ")
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    return " ".join(text.split())


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("review,label\n")
        for review, label in rows:
            f.write('"' + review + '",' + label + "\n")


def main():
    with open(RAW_PATH, encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    print(f"[1] Dữ liệu thô                 : {len(records)} bản ghi")

    seen, unique = set(), []
    for r in records:
        if r["id"] not in seen:
            seen.add(r["id"])
            unique.append(r)
    print(f"[2] Sau khử trùng lặp id         : {len(unique)} bản ghi")

    clean, rating_dist = [], {}
    for r in unique:
        rating, label = int(float(r["rating"])), r["label"].strip()
        if (rating <= 2 and label == "positive") or (rating >= 4 and label == "negative"):
            continue
        clean.append((clean_text(r["review"]), label))
        rating_dist[rating] = rating_dist.get(rating, 0) + 1
    print(f"[4] Sau lọc mâu thuẫn rating/label: {len(clean)} bản ghi")
    print(f"    Phân bố số sao (chỉ để EDA)   : {dict(sorted(rating_dist.items()))}")
    write_csv(CLEAN_PATH, clean)

    # Randomize -S 42 (giống Instances.randomize của Weka)
    rnd = JavaRandom(42)
    data = list(clean)
    for j in range(len(data) - 1, 0, -1):
        k = rnd.next_int(j + 1)
        data[j], data[k] = data[k], data[j]

    # RemovePercentage -P 30: số mẫu bị tách = round(N * 30 / 100)
    n_test = int(len(data) * 30 / 100 + 0.5)
    test, train = data[:n_test], data[n_test:]
    write_csv(TRAIN_PATH, train)
    write_csv(TEST_PATH, test)

    def dist(rows):
        neg = sum(1 for _, l in rows if l == "negative")
        return f"{len(rows)} mẫu ({neg} negative, {len(rows) - neg} positive)"

    print(f"[7] Train 70% -> {TRAIN_PATH}: {dist(train)}")
    print(f"    Test  30% -> {TEST_PATH} : {dist(test)}")


if __name__ == "__main__":
    main()
