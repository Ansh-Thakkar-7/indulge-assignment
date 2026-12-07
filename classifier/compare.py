"""Compare the small model with Claude on 100 held-out messages.

    python classifier/compare.py            # small model only + Claude cost ESTIMATE
    python classifier/compare.py --live     # also asks Claude (needs ANTHROPIC_API_KEY)

Reports accuracy, missed requests, cost per 1,000 messages and speed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classifier.train import build_model, load_clean  # noqa: E402
from world.pricing import cost_usd  # noqa: E402

PROMPT = ("Label this WhatsApp message to a luxury concierge. Answer with exactly one word: "
          "request (the member wants something done, checked or fixed) or not_request (chatter, thanks, greetings).\n\n"
          "Message: {text}")


def score(truth: list[int], labels: list[str]) -> dict:
    pred = [1 if label == "request" else 0 for label in labels]
    return {
        "accuracy": round(float(sum(p == t for p, t in zip(pred, truth))) / len(truth), 3),
        "missed_requests": sum(1 for p, t in zip(pred, truth) if t == 1 and p == 0),
        "false_alarms": sum(1 for p, t in zip(pred, truth) if t == 0 and p == 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model", default="claude-haiku-5-5")
    args = parser.parse_args()

    texts, y, _ = load_clean()
    x_train, x_test, y_train, y_test = train_test_split(texts, y, test_size=0.2, stratify=y, random_state=7)
    sample, truth = x_test[:100], list(y_test[:100])

    # Small model, trained without these 100 messages.
    import joblib
    threshold = joblib.load(Path(__file__).resolve().parent / "model.joblib")["threshold"]
    model = build_model().fit(x_train, y_train)
    started = time.perf_counter()
    small = ["request" if p >= threshold else "not_request" for p in model.predict_proba(sample)[:, 1]]
    small_ms = (time.perf_counter() - started) * 1000 / len(sample)
    print(f"small model : {score(truth, small)} | {small_ms:.2f} ms/message | $0 per 1,000 (runs on CPU)")

    if not args.live:
        # Estimate: ~90 input tokens per message (prompt + text), ~3 output tokens.
        per_1000 = cost_usd(args.model, 90 * 1000, 3 * 1000)
        print(f"claude      : ESTIMATE ${per_1000:.4f} per 1,000 messages on {args.model}, "
              f"~300-800 ms/message (network round trip). Run with --live for real numbers.")
        return

    import anthropic
    client = anthropic.Anthropic()
    labels, tokens_in, tokens_out = [], 0, 0
    started = time.perf_counter()
    for text in sample:
        response = client.messages.create(model=args.model, max_tokens=5,
                                          messages=[{"role": "user", "content": PROMPT.format(text=text)}])
        answer = response.content[0].text.strip().lower()
        labels.append("not_request" if answer.startswith("not") else "request")
        tokens_in += response.usage.input_tokens
        tokens_out += response.usage.output_tokens
    claude_ms = (time.perf_counter() - started) * 1000 / len(sample)
    per_1000 = cost_usd(args.model, tokens_in, tokens_out) * 1000 / len(sample)
    print(f"claude      : {score(truth, labels)} | {claude_ms:.0f} ms/message | ${per_1000:.4f} per 1,000 (REAL)")


if __name__ == "__main__":
    main()
