"""In-memory state for the concierge: tickets, proposals waiting for approval, and alerts.

Nothing in here talks to the model or to a vendor. It only remembers things,
so the rest of the agent can ask simple questions like "is this ticket still open?"
or "have I already handled this message?".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

STATUSES = ("open", "needs_info", "awaiting_approval", "sent", "confirmed", "needs_human", "cancelled")
CLOSED_STATUSES = ("confirmed", "cancelled")


@dataclass
class Ticket:
    ticket_id: str
    member_id: str
    category: str
    request_summary: str
    venue: str | None
    date: str | None          # ISO "YYYY-MM-DD"
    time: str | None          # 24h "HH:MM"
    party_size: int | None
    status: str = "open"
    vendor_id: str | None = None
    sent_at: datetime | None = None       # when the first job message left
    last_reply_at: datetime | None = None # when the vendor last wrote to us
    reminded_at: datetime | None = None   # when we chased a silent vendor (once)
    notes: list[str] = field(default_factory=list)

    def missing_fields(self) -> list[str]:
        """The booking details a vendor needs that we do not have yet."""
        needed = {"venue": self.venue, "date": self.date, "time": self.time, "party size": self.party_size}
        return [name for name, value in needed.items() if not value]

    def as_dict(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "member_id": self.member_id,
            "category": self.category,
            "status": self.status,
            "venue": self.venue,
            "date": self.date,
            "time": self.time,
            "party_size": self.party_size,
            "vendor_id": self.vendor_id,
            "notes": list(self.notes),
        }


@dataclass
class Proposal:
    """A job message prepared for a vendor, waiting for a human to approve it."""
    proposal_id: str
    ticket_id: str
    vendor_id: str
    outbound_message: str     # exactly what will be sent
    held_back: list[str]      # what we removed, in plain words
    status: str = "pending"   # pending, sent, cancelled
    approved_by: str | None = None

    @property
    def idempotency_key(self) -> str:
        # Same proposal -> same key, so a retry can never deliver twice.
        return f"job:{self.proposal_id}"

    def as_dict(self) -> dict:
        return {
            "proposal_id": self.proposal_id,
            "ticket_id": self.ticket_id,
            "vendor_id": self.vendor_id,
            "outbound_message": self.outbound_message,
            "held_back": list(self.held_back),
        }


@dataclass
class Alert:
    ticket_id: str
    reason: str
    at: datetime


class Store:
    def __init__(self):
        self.tickets: dict[str, Ticket] = {}
        self.proposals: dict[str, Proposal] = {}
        self.alerts: list[Alert] = []
        self._seen_messages: set[str] = set()
        self._ticket_seq = 0
        self._proposal_seq = 0

    # ---- duplicate inbound messages ----------------------------------------
    def first_time_seen(self, message_id: str) -> bool:
        """True the first time we see a message id, False on every repeat."""
        if message_id in self._seen_messages:
            return False
        self._seen_messages.add(message_id)
        return True

    # ---- tickets ------------------------------------------------------------
    def new_ticket(self, **fields) -> Ticket:
        self._ticket_seq += 1
        ticket = Ticket(ticket_id=f"T-{self._ticket_seq:03d}", **fields)
        self.tickets[ticket.ticket_id] = ticket
        return ticket

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        return self.tickets.get(ticket_id)

    def open_tickets(self, member_id: str) -> list[Ticket]:
        return [t for t in self.tickets.values()
                if t.member_id == member_id and t.status not in CLOSED_STATUSES]

    # ---- proposals ----------------------------------------------------------
    def new_proposal(self, ticket_id: str, vendor_id: str, outbound_message: str, held_back: list[str]) -> Proposal:
        self._proposal_seq += 1
        proposal = Proposal(proposal_id=f"P-{self._proposal_seq:03d}", ticket_id=ticket_id,
                            vendor_id=vendor_id, outbound_message=outbound_message, held_back=held_back)
        self.proposals[proposal.proposal_id] = proposal
        return proposal

    def pending_proposal_for(self, ticket_id: str) -> Proposal | None:
        return next((p for p in self.proposals.values()
                     if p.ticket_id == ticket_id and p.status == "pending"), None)

    def pending_proposals(self) -> list[Proposal]:
        return [p for p in self.proposals.values() if p.status == "pending"]

    # ---- alerts -------------------------------------------------------------
    def add_alert(self, ticket_id: str, reason: str, at: datetime) -> Alert:
        alert = Alert(ticket_id=ticket_id, reason=reason, at=at)
        self.alerts.append(alert)
        return alert
