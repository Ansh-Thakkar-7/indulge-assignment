"""The one place in the agent that sends anything to a vendor.

Every send:
  - is scanned for private data one last time (a final safety net),
  - carries a stable idempotency key, so the transport never delivers it twice,
  - is retried on a network timeout WITH THE SAME KEY. A timeout may hide a
    successful delivery; reusing the key makes the retry safe.
"""
from __future__ import annotations

from world.transport import TransportTimeout

from .privacy import find_private

MAX_ATTEMPTS = 3


class Outbox:
    def __init__(self, world):
        self.world = world
        self.members = list(world.data.members.values())
        self.house = world.data.house
        self._receipts: dict[str, dict] = {}   # idempotency key -> receipt

    def already_sent(self, key: str) -> bool:
        return key in self._receipts

    def send(self, vendor_id: str, ticket_id: str, text: str, key: str) -> dict:
        """Returns {"ok": True, "receipt": ...} or {"ok": False, "error": ...}. Never raises."""
        if key in self._receipts:
            return {"ok": True, "receipt": self._receipts[key], "duplicate": True}

        leaks = find_private(text, self.members, self.house)
        if leaks:
            return {"ok": False, "error": "blocked: private details found: " + ", ".join(leaks)}

        for _ in range(MAX_ATTEMPTS):
            try:
                receipt = self.world.send_to_vendor(vendor_id, ticket_id, text, idempotency_key=key)
            except TransportTimeout:
                continue  # same key on the next try, so no second delivery
            self._receipts[key] = receipt
            return {"ok": True, "receipt": receipt}
        return {"ok": False, "error": "network timeout; delivery unknown, left for a human"}
