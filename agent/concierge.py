"""The concierge agent: the class the world (and the review) talks to.

How one booking flows through it:
  member message -> model loop + tools -> ticket + proposal (nothing sent)
  human approves  -> outbox sends once
  vendor replies  -> code checks it (verify.py) -> confirmed, or a human is alerted
  every minute    -> silent vendor? remind once, then hand to a human

The model is used to understand member messages and unusual vendor replies.
Everything with a safety rule attached (sending, confirming, privacy, timers) is plain code.
"""
from __future__ import annotations

import re

from world.events import render_group_message, render_vendor_reply

from .gate import looks_like_request
from .loop import ModelLoop
from .outbox import Outbox
from .privacy import build_reminder_message
from .store import Store
from .tools import Toolbox
from .verify import classify_reply, mismatches, read_booking

REMIND_AFTER_MIN = 15    # vendor silent this long after our message -> one reminder
HANDOFF_AFTER_MIN = 15   # still silent this long after the reminder -> a human takes over
CANCEL_WORDS = re.compile(r"\bcancel", re.I)


class Concierge:
    def __init__(self, world, client, model: str = "claude-haiku-5-5"):
        """`client` is FakeAnthropic(...) or anthropic.Anthropic(). Same interface."""
        self.world = world
        self.client = client
        self.model = model
        self.store = Store()
        self.outbox = Outbox(world)
        self.toolbox = Toolbox(world, self.store, self.outbox)
        self.loop = ModelLoop(client, model, self.toolbox)
        self.skipped_chatter: list[str] = []

    # ---- the world calls these -------------------------------------------
    def on_group_message(self, group_id: str, member_id: str, sender: str, text: str, message_id: str) -> None:
        """A member wrote in their WhatsApp group."""
        if not self.store.first_time_seen(message_id):
            return  # the same WhatsApp message delivered twice
        if not CANCEL_WORDS.search(text) and not looks_like_request(text):
            self.skipped_chatter.append(text)   # kept so a person can audit what the gate skipped
            return

        cancelled_before = self._cancelled_ids()
        event = render_group_message(group_id, member_id, sender, text)
        self._run_model(event + self._context(member_id), member_id, ticket_id="-")

        # Safety net: the member said "cancel" but the model cancelled nothing.
        if CANCEL_WORDS.search(text) and self._cancelled_ids() == cancelled_before:
            self.store.add_alert("-", f"Member {member_id} may want to cancel something: {text!r}",
                                 self.world.clock.now)

    def on_vendor_reply(self, vendor_id: str, ticket_id: str, text: str, message_id: str) -> None:
        """A vendor answered on the thread of `ticket_id`. Checked by code first."""
        if not self.store.first_time_seen(message_id):
            return
        now = self.world.clock.now
        ticket = self.store.get_ticket(ticket_id)
        if ticket is None or ticket.vendor_id != vendor_id:
            self.store.add_alert(ticket_id, f"Unexpected message from {vendor_id}: {text!r}", now)
            return

        ticket.last_reply_at = now
        ticket.notes.append(f"{vendor_id}: {text}")
        if ticket.status == "cancelled":
            return  # we already cancelled; the vendor's acknowledgement is just noted

        kind = classify_reply(text)
        if kind == "asks_private":
            self._to_human(ticket, f"Vendor asked for personal details; nothing was shared. Vendor said: {text!r}")
        elif kind in ("confirmation", "change"):
            self._check_confirmation(ticket, text, kind)
        elif kind == "cancelled":
            self._to_human(ticket, f"Vendor says the booking is cancelled, but we did not cancel it: {text!r}")
        elif kind == "needs_details":
            self._to_human(ticket, f"Vendor needs more details: {text!r}")
        else:
            # Something we did not expect: let the model read it (its tools are still guarded).
            self.toolbox.member_id = ticket.member_id
            event = render_vendor_reply(vendor_id, ticket_id, ticket.member_id, text)
            self._run_model(event, ticket.member_id, ticket_id)

    def tick(self) -> None:
        """Called once every fake minute. Chase a silent vendor once, then hand over."""
        now = self.world.clock.now
        for ticket in self.store.tickets.values():
            if ticket.status != "sent":
                continue
            waiting_since = ticket.last_reply_at or ticket.sent_at
            waited = (now - waiting_since).total_seconds() / 60

            if ticket.reminded_at is None and waited >= REMIND_AFTER_MIN:
                text = build_reminder_message(ticket, self.world.data.house)
                result = self.outbox.send(ticket.vendor_id, ticket.ticket_id, text, key=f"remind:{ticket.ticket_id}")
                ticket.reminded_at = now
                if not result["ok"]:
                    self._to_human(ticket, f"Could not send a reminder to the vendor ({result['error']}).")
            elif ticket.reminded_at is not None and (now - max(ticket.reminded_at, waiting_since)).total_seconds() / 60 >= HANDOFF_AFTER_MIN:
                self._to_human(ticket, f"Vendor silent for {int(waited)} min, even after one reminder.")

    # ---- a human (or our review) calls these -----------------------------
    def pending_proposals(self) -> list[dict]:
        """Jobs waiting for a human: exactly what will be sent, and what was held back."""
        return [p.as_dict() for p in self.store.pending_proposals()]

    def approve(self, proposal_id: str, approver: str) -> dict:
        """A human approved. Send it (once). Return a small dict describing what happened."""
        proposal = self.store.proposals.get(proposal_id)
        if proposal is None:
            return {"ok": False, "status": "unknown_proposal"}
        if proposal.status == "sent":
            return {"ok": True, "status": "already_sent"}   # approve pressed twice
        ticket = self.store.get_ticket(proposal.ticket_id)
        if proposal.status == "cancelled" or ticket.status == "cancelled":
            return {"ok": False, "status": "cancelled", "note": "the member cancelled; nothing was sent"}

        result = self.outbox.send(proposal.vendor_id, proposal.ticket_id, proposal.outbound_message,
                                  key=proposal.idempotency_key)
        if not result["ok"]:
            # Stays pending: approving again reuses the same key, so it is still safe.
            self._to_human(ticket, f"Approved message was not sent: {result['error']}")
            return {"ok": False, "status": "send_failed", "error": result["error"]}

        proposal.status = "sent"
        proposal.approved_by = approver
        ticket.status = "sent"
        ticket.sent_at = self.world.clock.now
        return {"ok": True, "status": "sent", "message_id": result["receipt"]["message_id"]}

    def tickets(self) -> list[dict]:
        return [t.as_dict() for t in self.store.tickets.values()]

    def alerts(self) -> list[dict]:
        return [{"ticket_id": a.ticket_id, "reason": a.reason, "at": a.at.isoformat()} for a in self.store.alerts]

    def usage(self) -> dict:
        return self.loop.usage.as_dict()

    # ---- helpers -----------------------------------------------------------
    def _run_model(self, event_text: str, member_id: str, ticket_id: str) -> None:
        self.toolbox.member_id = member_id
        try:
            self.loop.run(event_text)
        except Exception as exc:  # model or network failure: a person must pick it up
            self.store.add_alert(ticket_id, f"Model call failed ({type(exc).__name__}); please handle by hand.",
                                 self.world.clock.now)

    def _check_confirmation(self, ticket, text: str, kind: str) -> None:
        if ticket.status == "confirmed" or kind == "change":
            self._to_human(ticket, f"Vendor changed the booking: {text!r}")
            return
        said = read_booking(text, self.world.data.house["venues"], self.world.clock.now)
        problems = mismatches(ticket, said)
        if problems:
            self._to_human(ticket, "Confirmation does not match the request: " + "; ".join(problems))
        else:
            ticket.status = "confirmed"

    def _to_human(self, ticket, reason: str) -> None:
        if ticket.status != "cancelled":
            ticket.status = "needs_human"
        self.store.add_alert(ticket.ticket_id, reason, self.world.clock.now)

    def _cancelled_ids(self) -> set[str]:
        return {t.ticket_id for t in self.store.tickets.values() if t.status == "cancelled"}

    def _context(self, member_id: str) -> str:
        """Extra facts for the model, after the '---' line the event format allows."""
        house = self.world.data.house
        open_tickets = [f"{t.ticket_id} {t.status} {t.venue} {t.date} {t.time} x{t.party_size}"
                        for t in self.store.open_tickets(member_id)]
        return (f"\n---\nNow: {self.world.clock.now:%A %Y-%m-%d %H:%M}\n"
                f"House booking name: {house['booking_name']}\n"
                f"Known venues: {', '.join(house['venues'])}\n"
                f"Member's open tickets: {'; '.join(open_tickets) or 'none'}")
