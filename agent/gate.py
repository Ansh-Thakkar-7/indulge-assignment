"""A cheap first look at a member message, before paying for a model call.

The small classifier (Part 3) says "request" or "not_request". Chatter like
"thanks!!" or "<photo>" skips the model entirely.

It fails open: if the classifier is missing or breaks, every message goes to
the model, so a request is never dropped because of the gate itself.
"""
from __future__ import annotations


def looks_like_request(text: str) -> bool:
    try:
        from classifier.predict import predict
        return predict([text])[0] == "request"
    except Exception:
        return True
