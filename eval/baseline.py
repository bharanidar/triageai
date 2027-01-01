"""scikit-learn baseline: TF-IDF + logistic regression.

Trained on ``data/train.csv`` and evaluated on the held-out
``data/test.csv``.  This is the cheap, honest comparison point for
the LLM / fallback classifier: if the fancy path cannot beat a
bag-of-words model, it is not earning its cost.

Run standalone:  python -m eval.baseline
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def make_pipeline() -> Pipeline:
    # Word + character TF-IDF: character n-grams help with typos and
    # word variants in messy complaints. Chosen by cross-validation
    # on the training split only (category CV 0.73 vs 0.64 word-only).
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5),
                sublinear_tf=True, min_df=1)),
        ]
    )
    return Pipeline(
        [
            ("tfidf", features),
            ("clf", LogisticRegression(
                max_iter=1000, class_weight="balanced", C=4.0)),
        ]
    )


class Baseline:
    """Category + urgency baseline models trained on the train split."""

    def __init__(self, train_rows: list[dict]) -> None:
        texts = [row["text"] for row in train_rows]
        self.category_model = make_pipeline().fit(
            texts, [row["category"] for row in train_rows])
        self.urgency_model = make_pipeline().fit(
            texts, [row["urgency"] for row in train_rows])

    def predict(self, texts: list[str]) -> tuple[list[str], list[str]]:
        return (
            list(self.category_model.predict(texts)),
            list(self.urgency_model.predict(texts)),
        )


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    train = load_csv(data_dir / "train.csv")
    test = load_csv(data_dir / "test.csv")
    start = time.perf_counter()
    baseline = Baseline(train)
    categories, urgencies = baseline.predict([r["text"] for r in test])
    elapsed = time.perf_counter() - start
    cat_acc = sum(p == r["category"] for p, r in zip(categories, test)) / len(test)
    urg_acc = sum(p == r["urgency"] for p, r in zip(urgencies, test)) / len(test)
    print(f"Baseline (TF-IDF + logistic regression), {len(test)} test tickets")
    print(f"  category accuracy: {cat_acc:.1%}")
    print(f"  urgency accuracy:  {urg_acc:.1%}")
    print(f"  train+predict time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
