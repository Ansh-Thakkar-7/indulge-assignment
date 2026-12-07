"""Is a member message a real request, or just chatter?

    from classifier.predict import predict
    predict(["Book Koen for 8pm", "thanks!!"])   # -> ["request", "not_request"]

Runs offline on a CPU. Train first with `python classifier/train.py`.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


def _normalise(text: str) -> str:
    return " ".join(str(text).lower().split())


@lru_cache(maxsize=1)
def _load() -> dict:
    return joblib.load(MODEL_PATH)


def predict(texts: list[str]) -> list[str]:
    if not texts:
        return []
    bundle = _load()
    proba = bundle["model"].predict_proba([_normalise(t) for t in texts])[:, 1]
    # The threshold is below 0.5 on purpose: when unsure, call it a request.
    return ["request" if p >= bundle["threshold"] else "not_request" for p in proba]
