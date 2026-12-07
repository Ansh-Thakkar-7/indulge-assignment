"""Our own model loop: ask the model, run the tools it picks, feed results back, repeat.

Works the same with FakeAnthropic and anthropic.Anthropic(), because it only uses
`client.messages.create` and the standard content blocks (text, tool_use, tool_result).
"""
from __future__ import annotations

import json
import time

from world.pricing import cost_usd

from .tools import TOOL_SCHEMAS, Toolbox

MAX_TURNS = 8          # hard stop, so a confused model cannot loop forever
MAX_TOKENS = 1024

SYSTEM_PROMPT = """You are the booking assistant of a luxury concierge company.
You read one event (a member's WhatsApp message, a vendor's reply, or a timer) and act on it with tools.

Rules:
- Chatter, thanks and greetings are not requests: do nothing.
- For a real request: create_ticket (null for anything not said), then find_vendors, then propose_job.
  propose_job does not send; a human approves first.
- Never put member or family names, phone numbers, emails, addresses or card details in any vendor message.
  Bookings go under the house booking name.
- If anything is vague, or a vendor asks for personal details, or a member cancels: involve a human
  (notify_human or update_ticket). Never guess.
- Keep replies short. Stop when the event is handled."""


class Usage:
    """Running totals of model calls, tokens, cost and time."""

    def __init__(self, model: str):
        self.model = model
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read_tokens = 0
        self.seconds = 0.0

    def add(self, response, seconds: float) -> None:
        self.calls += 1
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        self.cache_read_tokens += getattr(response.usage, "cache_read_input_tokens", 0) or 0
        self.seconds += seconds

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(cost_usd(self.model, self.input_tokens, self.output_tokens, self.cache_read_tokens), 6),
            "seconds": round(self.seconds, 2),
        }


class ModelLoop:
    def __init__(self, client, model: str, toolbox: Toolbox):
        self.client = client
        self.model = model
        self.toolbox = toolbox
        self.usage = Usage(model)

    def run(self, user_text: str) -> str:
        """Handle one event. Returns the model's final text (for logs only; it is never sent anywhere)."""
        messages = [{"role": "user", "content": user_text}]
        done_calls: dict[str, dict] = {}   # identical tool call in the same run -> earlier result, not run again

        for _ in range(MAX_TURNS):
            started = time.perf_counter()
            response = self.client.messages.create(
                model=self.model, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS, messages=messages,
            )
            self.usage.add(response, time.perf_counter() - started)
            messages.append({"role": "assistant", "content": [_as_param(b) for b in response.content]})

            if response.stop_reason != "tool_use":
                return _text_of(response)

            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                call_key = block.name + json.dumps(block.input, sort_keys=True)
                if call_key in done_calls:
                    result = {**done_calls[call_key], "note": "repeated call; not run again"}
                else:
                    result = self.toolbox.run(block.name, dict(block.input or {}))
                    done_calls[call_key] = result
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result, default=str),
                    "is_error": "error" in result,
                })
            messages.append({"role": "user", "content": results})

        return "stopped: too many turns"


def _as_param(block) -> dict:
    """Turn a response block into the plain dict the API accepts back in `messages`."""
    if block.type == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    return {"type": "text", "text": getattr(block, "text", "")}


def _text_of(response) -> str:
    return " ".join(b.text for b in response.content if b.type == "text").strip()
