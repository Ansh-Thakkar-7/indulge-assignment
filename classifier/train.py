"""Train the small "request or not_request" model.

    python classifier/train.py

Steps:
  1. Load data/classifier/train.csv and normalise the text.
  2. Clean label noise: the same message sometimes has both labels. Keep the
     majority label; on a tie, keep "request" (missing a request costs more).
  3. Hold out 20% of the unique messages and measure on them.
  4. Pick the decision threshold with recall in mind (F2 score: recall counts double).
  5. Retrain on all data and save classifier/model.joblib.

Model: TF-IDF on words (1-2 grams) + characters (2-5 grams), then logistic regression.
Character n-grams cope with typos, Hinglish and emoji; the whole model is ~1 MB and
predicts thousands of messages per second on a laptop CPU.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, fbeta_score, precision_score, recall_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "classifier" / "train.csv"
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
METRICS_PATH = Path(__file__).resolve().parent / "metrics.json"


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def load_clean() -> tuple[list[str], np.ndarray, dict]:
    labels_by_text: dict[str, list[str]] = defaultdict(list)
    with DATA.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels_by_text[normalise(row["text"])].append(row["label"])

    texts, labels, conflicts = [], [], 0
    for text, labels_seen in labels_by_text.items():
        counts = Counter(labels_seen)
        if len(counts) > 1:
            conflicts += 1
        label = "request" if counts["request"] >= counts["not_request"] else "not_request"
        texts.append(text)
        labels.append(1 if label == "request" else 0)
    stats = {"rows": sum(len(v) for v in labels_by_text.values()), "unique": len(texts), "conflicting_labels": conflicts}
    return texts, np.array(labels), stats


def build_model() -> Pipeline:
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    return Pipeline([("features", features),
                     ("clf", LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000))])


def pick_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Threshold with the best F2 (recall weighted twice as much as precision)."""
    candidates = np.arange(0.15, 0.61, 0.01)
    scores = [fbeta_score(y_true, proba >= t, beta=2) for t in candidates]
    return float(round(candidates[int(np.argmax(scores))], 2))


def report(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float((tp + tn) / len(y_true)), 3),
        "recall_request": round(float(recall_score(y_true, y_pred)), 3),
        "precision_request": round(float(precision_score(y_true, y_pred)), 3),
        "missed_requests": int(fn),
        "false_alarms": int(fp),
        "n": int(len(y_true)),
    }


def main() -> None:
    texts, y, stats = load_clean()
    print("data:", stats)

    # 1) Honest check on messages the model never saw.
    x_train, x_test, y_train, y_test = train_test_split(texts, y, test_size=0.2, stratify=y, random_state=7)
    proba_cv = cross_val_predict(build_model(), x_train, y_train, cv=5, method="predict_proba")[:, 1]
    threshold = pick_threshold(y_train, proba_cv)
    model = build_model().fit(x_train, y_train)
    held_out = report(y_test, model.predict_proba(x_test)[:, 1] >= threshold)
    print(f"threshold: {threshold}")
    print("held-out:", held_out)

    # 2) Final model on all the data, same settings.
    final = build_model().fit(texts, y)
    joblib.dump({"model": final, "threshold": threshold}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({"data": stats, "threshold": threshold, "held_out": held_out}, indent=2))
    print(f"saved {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
