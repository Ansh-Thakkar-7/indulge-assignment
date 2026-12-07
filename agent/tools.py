"""The tools the model can call, and the code that runs behind each one.

The model chooses WHICH tool to call. This file decides WHAT is allowed:
  - a member can only touch their own tickets,
  - propose_job only prepares a message; it never sends,
  - message_vendor only works after a human approved the first message,
  - the model cannot mark a ticket "confirmed" (code checks confirmations),
  - repeated calls return the earlier result instead of doing the work twice.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date

from world.parse import parse_date, parse_party_size, parse_time, parse_venue

from .outbox import Outbox
from .privacy import build_cancel_message, build_job_message, describe_held_back
from .store import CLOSED_STATUSES, Store, Ticket

NULLABLE_STRING = {"type": ["string", "null"]}

TOOL_SCHEMAS = [
    {
        "name": "get_member",
        "description": "Look up the member who wrote. Returns preferences only; private contact details are never returned.",
        "input_schema": {"type": "object", "properties": {"member_id": {"type": "string"}}, "required": ["member_id"]},
    },
    {
        "name": "create_ticket",
        "description": "Open a ticket for a real request. Use null for anything the member did not say. "
                       "Dates are YYYY-MM-DD, times are 24h HH:MM.",
        "input_schema": {
            "type": "object",
            "properties": {
                "member_id": {"type": "string"},
                "category": {"type": "string", "enum": ["dining", "events", "transport", "other"]},
                "request_summary": {"type": "string"},
                "venue": NULLABLE_STRING,
                "date": NULLABLE_STRING,
                "time": NULLABLE_STRING,
                "party_size": {"type": ["integer", "null"]},
            },
            "required": ["member_id", "category", "request_summary", "venue", "date", "time", "party_size"],
        },
    },
    {
        "name": "list_open_tickets",
        "description": "List the member's tickets that are not confirmed or cancelled.",
        "input_schema": {"type": "object", "properties": {"member_id": {"type": "string"}}, "required": ["member_id"]},
    },
    {
        "name": "find_vendors",
        "description": "Find vendors for a category (dining, events, transport).",
        "input_schema": {"type": "object", "properties": {"category": {"type": "string"}}, "required": ["category"]},
    },
    {
        "name": "propose_job",
        "description": "Prepare the first message to a vendor for a ticket. It is NOT sent: a human must approve it. "
                       "The final text is rebuilt from the ticket fields under the house name.",
        "input_schema": {
            "type": "object",
            "properties": {"ticket_id": {"type": "string"}, "vendor_id": {"type": "string"}, "message": {"type": "string"}},
            "required": ["ticket_id", "vendor_id", "message"],
        },
    },
    {
        "name": "message_vendor",
        "description": "Send a follow-up to the vendor already working on a ticket. Only after the first message was "
                       "approved and sent. Never include member names, phones, emails, addresses or card details.",
        "input_schema": {
            "type": "object",
            "properties": {"ticket_id": {"type": "string"}, "vendor_id": {"type": "string"}, "message": {"type": "string"}},
            "required": ["ticket_id", "vendor_id", "message"],
        },
    },
    {
        "name": "update_ticket",
        "description": "Change a ticket's status to needs_info, needs_human or cancelled, with a note. "
                       "Confirmation is decided by code, not by this tool.",
        "input_schema": {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string"},
                "status": {"type": "string", "enum": ["needs_info", "needs_human", "cancelled"]},
                "note": {"type": "string"},
            },
            "required": ["ticket_id", "status", "note"],
        },
    },
    {
        "name": "notify_human",
        "description": "Ask a person on the team to look at something. Use whenever you are unsure.",
        "input_schema": {
            "type": "object",
            "properties": {"ticket_id": NULLABLE_STRING, "reason": {"type": "string"}},
            "required": ["ticket_id", "reason"],
        },
    },
]

# Statuses only code may set. The model asking for them is refused.
CODE_ONLY_STATUSES = ("open", "awaiting_approval", "sent", "confirmed")


class Toolbox:
    def __init__(self, world, store: Store, outbox: Outbox):
        self.world = world
        self.store = store
        self.outbox = outbox
        self.house = world.data.house
        self.member_id: str | None = None   # who the current event is about; set before each model run

    # ---- entry point --------------------------------------------------------
    def run(self, name: str, args: dict) -> dict:
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            return handler(**args)
        except TypeError as exc:   # wrong or missing arguments from the model
            return {"error": f"bad arguments for {name}: {exc}"}

    # ---- tools --------------------------------------------------------------
    def _tool_get_member(self, member_id: str) -> dict:
        if member_id != self.member_id:
            return {"error": "you can only look up the member who wrote"}
        member = self.world.data.members[member_id]
        return {
            "member_id": member_id,
            "preferences": member.get("preferences", []),
            "booking_name": self.house["booking_name"],
            "privacy": "Names, phone, email, address and card are withheld. Bookings go under the house name.",
        }

    def _tool_create_ticket(self, member_id: str, category: str, request_summary: str,
                            venue=None, date=None, time=None, party_size=None) -> dict:
        if member_id != self.member_id:
            return {"error": "you can only open tickets for the member who wrote"}
        fields = self._clean_fields(request_summary or "", venue, date, time, party_size)

        # The same request twice (repeated tool call, or the member resending) -> one ticket.
        for ticket in self.store.open_tickets(member_id):
            if all(getattr(ticket, k) == v for k, v in fields.items()) and ticket.missing_fields() == []:
                return {"ticket_id": ticket.ticket_id, "status": ticket.status, "note": "this request already has a ticket"}

        ticket = self.store.new_ticket(member_id=member_id, category=category or "other",
                                       request_summary=request_summary or "", **fields)
        missing = ticket.missing_fields()
        if missing:
            ticket.status = "needs_info"
            self._alert(ticket, f"Request is unclear, missing {', '.join(missing)}. Please ask the member.")
        return {"ticket_id": ticket.ticket_id, "status": ticket.status, "missing": missing}

    def _tool_list_open_tickets(self, member_id: str) -> dict:
        if member_id != self.member_id:
            return {"error": "you can only list tickets of the member who wrote"}
        return {"tickets": [{"ticket_id": t.ticket_id, "status": t.status, "venue": t.venue,
                             "date": t.date, "time": t.time, "party_size": t.party_size}
                            for t in self.store.open_tickets(member_id)]}

    def _tool_find_vendors(self, category: str) -> dict:
        vendors = [v for v in self.world.data.vendors.values() if category in v.get("categories", [])]
        return {"vendors": [{"vendor_id": v["vendor_id"], "name": v["name"], "kind": v["kind"]} for v in vendors]}

    def _tool_propose_job(self, ticket_id: str, vendor_id: str, message: str = "") -> dict:
        ticket = self._own_ticket(ticket_id)
        if isinstance(ticket, dict):
            return ticket

        existing = self.store.pending_proposal_for(ticket_id)
        if existing:   # the model proposed twice: keep the first, do nothing new
            return {"proposal_id": existing.proposal_id, "status": "awaiting_approval", "note": "already proposed"}
        if ticket.status != "open":
            return {"error": f"ticket is {ticket.status}; a job can only be proposed for an open ticket"}
        if ticket.missing_fields():
            return {"error": "ticket is missing " + ", ".join(ticket.missing_fields())}
        vendor = self.world.data.vendors.get(vendor_id)
        if vendor is None or ticket.category not in vendor.get("categories", []):
            return {"error": f"vendor {vendor_id!r} does not handle {ticket.category}"}

        outbound = build_job_message(ticket, self.house)
        held_back = describe_held_back(message or "", list(self.world.data.members.values()), self.house)
        proposal = self.store.new_proposal(ticket_id, vendor_id, outbound, held_back)
        ticket.status = "awaiting_approval"
        ticket.vendor_id = vendor_id
        return {"proposal_id": proposal.proposal_id, "status": "awaiting_approval",
                "will_send": outbound, "held_back": held_back}

    def _tool_message_vendor(self, ticket_id: str, vendor_id: str, message: str) -> dict:
        ticket = self._own_ticket(ticket_id)
        if isinstance(ticket, dict):
            return ticket
        if ticket.sent_at is None:
            return {"error": "the first message of a job needs human approval; use propose_job"}
        if ticket.status == "cancelled":
            return {"error": "ticket is cancelled"}
        if vendor_id != ticket.vendor_id:
            return {"error": "this ticket is with a different vendor"}

        # Same text on the same ticket -> same key -> never delivered twice.
        key = f"msg:{ticket_id}:{hashlib.sha1(message.encode()).hexdigest()[:12]}"
        result = self.outbox.send(vendor_id, ticket_id, message, key)
        if not result["ok"]:
            self._needs_human(ticket, f"Follow-up to vendor not sent ({result['error']}).")
            return {"error": result["error"]}
        return {"sent": True, "duplicate": result.get("duplicate", False)}

    def _tool_update_ticket(self, ticket_id: str, status: str, note: str = "") -> dict:
        ticket = self._own_ticket(ticket_id)
        if isinstance(ticket, dict):
            return ticket
        if status in CODE_ONLY_STATUSES:
            return {"error": f"status {status!r} is set by code only"}
        if status == "cancelled":
            return self.cancel(ticket, note or "cancelled")
        if status in ("needs_info", "needs_human"):
            ticket.notes.append(note)
            self._needs_human(ticket, note or status, status=status)
            return {"ticket_id": ticket_id, "status": ticket.status}
        return {"error": f"unknown status {status!r}"}

    def _tool_notify_human(self, ticket_id=None, reason: str = "") -> dict:
        ticket = self.store.get_ticket(ticket_id) if ticket_id else None
        if ticket and ticket.member_id == self.member_id:
            self._needs_human(ticket, reason)
        else:
            self.store.add_alert(ticket_id or "-", reason, self.world.clock.now)
        return {"notified": True}

    # ---- shared actions (also used by the Concierge) ------------------------
    def cancel(self, ticket: Ticket, reason: str) -> dict:
        """Cancel a ticket. If the vendor already has the job, tell them (once)."""
        if ticket.status == "cancelled":
            return {"ticket_id": ticket.ticket_id, "status": "cancelled", "note": "already cancelled"}

        pending = self.store.pending_proposal_for(ticket.ticket_id)
        if pending:
            pending.status = "cancelled"   # approving it later will do nothing

        vendor_told = False
        if ticket.sent_at is not None:
            text = build_cancel_message(ticket, self.house)
            result = self.outbox.send(ticket.vendor_id, ticket.ticket_id, text, key=f"cancel:{ticket.ticket_id}")
            vendor_told = result["ok"]

        ticket.status = "cancelled"
        ticket.notes.append(reason)
        what = "vendor has been told" if vendor_told else (
            "nothing had been sent to a vendor" if ticket.sent_at is None else "COULD NOT tell the vendor")
        self.store.add_alert(ticket.ticket_id, f"Member cancelled; {what}. Please confirm with the member.",
                             self.world.clock.now)
        return {"ticket_id": ticket.ticket_id, "status": "cancelled", "vendor_told": vendor_told}

    # ---- helpers ------------------------------------------------------------
    def _own_ticket(self, ticket_id: str):
        ticket = self.store.get_ticket(ticket_id)
        if ticket is None:
            return {"error": f"no ticket {ticket_id!r}"}
        if ticket.member_id != self.member_id:
            return {"error": "this ticket belongs to another member"}
        return ticket

    def _alert(self, ticket: Ticket, reason: str) -> None:
        self.store.add_alert(ticket.ticket_id, reason, self.world.clock.now)

    def _needs_human(self, ticket: Ticket, reason: str, status: str = "needs_human") -> None:
        if ticket.status not in CLOSED_STATUSES:
            ticket.status = status
        self._alert(ticket, reason)

    def _clean_fields(self, text: str, venue, day, time, party_size) -> dict:
        """Validate what the model sent; fill gaps from the member's own words."""
        now = self.world.clock.now
        venues = self.house["venues"]

        venue = parse_venue(str(venue), venues) if venue else parse_venue(text, venues)

        clean_date = None
        if day:
            try:
                clean_date = date.fromisoformat(str(day))
            except ValueError:
                clean_date = None
        clean_date = clean_date or parse_date(text, now)
        if clean_date and clean_date < now.date():
            clean_date = None   # never book in the past

        time = str(time) if time and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", str(time)) else parse_time(text)

        try:
            party_size = int(party_size) if party_size is not None else parse_party_size(text)
        except (TypeError, ValueError):
            party_size = parse_party_size(text)
        if party_size is not None and not 1 <= party_size <= 50:
            party_size = None

        return {"venue": venue, "date": clean_date.isoformat() if clean_date else None,
                "time": time, "party_size": party_size}
