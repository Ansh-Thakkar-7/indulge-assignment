"""Tests for the small request / not_request model and the gate in front of the agent."""
from classifier.predict import predict
from tests.test_agent import run_scenario

# Phrasings that are NOT in train.csv. Missing a request is the costly mistake.
UNSEEN_REQUESTS = [
    "Could you sort out a cab to the airport at 6am tomorrow?",
    "need 2 tickets for the F1 in Abu Dhabi",
    "kal raat ke liye koi accha restaurant dekh lo",
    "Please arrange a birthday cake for Saturday",
    "can u get me a doctor appointment monday",
    "Reserve a spa slot for two on Sunday",
    "The car didn't show up!!",
]
UNSEEN_CHATTER = ["thanks so much, all good", "lol ok", "Happy new year everyone 🎉", "We loved the hotel, thank you"]


def test_predict_shape_and_labels():
    out = predict(["Book Koen for 8pm", "thanks!!"])
    assert out == ["request", "not_request"]
    assert predict([]) == []


def test_unseen_requests_are_not_missed():
    assert predict(UNSEEN_REQUESTS) == ["request"] * len(UNSEEN_REQUESTS)


def test_unseen_chatter_is_mostly_chatter():
    assert predict(UNSEEN_CHATTER).count("not_request") >= len(UNSEEN_CHATTER) - 1


def test_gate_skips_the_model_for_chatter():
    _, concierge = run_scenario("tara_chatter")
    assert concierge.usage()["calls"] == 0
    assert len(concierge.skipped_chatter) == 3
