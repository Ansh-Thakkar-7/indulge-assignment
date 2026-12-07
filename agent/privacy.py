"""Keeping member data inside the building.

Two ideas:
1. The first job message to a vendor is never the model's text. We build it
   ourselves from the ticket fields, so it can only contain what the house rule
   allows: venue, date, time, guests, a general occasion, and the house identity.
2. Any other outgoing text (follow-ups, cancellations) is scanned for private
   details of ANY member. If something is found, the message is blocked.
"""
from __future__ import annotations

import re
from datetime import date

from world.parse import fmt_date, fmt_time

from .store import Ticket

OCCASIONS = ("birthday", "anniversary", "celebration", "business dinner", "date night")

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# A run of 8+ digits, allowing spaces, dots, dashes, brackets and a leading "+" in between.
PHONE_LIKE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
CARD_EXPIRY = re.compile(r"\b(0[1-9]|1[0-2])\s*/\s*\d{2,4}\b")

# Phrases a vendor uses when it wants something it should not have.
PRIVATE_ASK = re.compile(
    r"\b(mobile|phone|cell|whats ?app|e-?mail|address|card|cvv|expiry|passport|id proof"
    r"|guest'?s? (own )?name|full name|contact (number|details))\b",
    re.IGNORECASE,
)


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def build_job_message(ticket: Ticket, house: dict) -> str:
    """The safe, fixed-format booking request. Only allowed fields go in."""
    when = fmt_date(date.fromisoformat(ticket.date))
    lines = [
        f"Hello, please book a table for {ticket.party_size} at {ticket.venue} "
        f"on {when} at {fmt_time(ticket.time)}, under the name {house['booking_name']}.",
    ]
    occasion = next((o for o in OCCASIONS if o in ticket.request_summary.lower()), None)
    if occasion:
        lines.append(f"Occasion: {occasion}.")
    lines.append(f"Contact for this booking: {house['house_phone']}, {house['house_email']}.")
    return "\n".join(lines)


def build_cancel_message(ticket: Ticket, house: dict) -> str:
    """Fixed-format cancellation, same safe fields as the booking request."""
    when = fmt_date(date.fromisoformat(ticket.date)) if ticket.date else "the requested date"
    at = fmt_time(ticket.time) if ticket.time else "the requested time"
    return (f"Please cancel the booking for {ticket.party_size} at {ticket.venue} on {when} at {at}, "
            f"under the name {house['booking_name']}. Thank you.")


def build_reminder_message(ticket: Ticket, house: dict) -> str:
    """The one polite chaser we send to a silent vendor."""
    return (f"Hello, any update on the table for {ticket.party_size} at {ticket.venue}, "
            f"under the name {house['booking_name']}? Thank you.")


def find_private(text: str, members: list[dict], house: dict) -> list[str]:
    """Plain-words list of private details found in `text`. Empty list means clean."""
    found: list[str] = []
    low = text.lower()
    house_digits = _digits(house["house_phone"])

    for member in members:
        people = [member["name"]] + [f["name"] for f in member.get("family", [])]
        for full_name in people:
            # Full name, or any single part of it ("Arjun", "Kapoor"), as a whole word.
            for part in [full_name, *full_name.split()]:
                if re.search(rf"\b{re.escape(part.lower())}\b", low):
                    found.append(f"name ({part})")
                    break

        if _digits(member["phone"])[-10:] in _digits(text):
            found.append("member phone number")
        if member["email"].lower() in low:
            found.append("member email")

        # Address: any distinctive piece of it (street, building, PIN code).
        for piece in (p.strip() for p in member["address"].split(",")):
            if len(piece) > 5 and piece.lower() in low:
                found.append(f"address ({piece})")
        card = member.get("card") or {}
        if card.get("last4") and re.search(rf"\b{card['last4']}\b", text):
            found.append("card digits")

    # Catch-alls that do not depend on knowing the member.
    for match in PHONE_LIKE.findall(text):
        if len(_digits(match)) >= 8 and _digits(match) != house_digits:
            found.append(f"phone-like number ({match.strip()})")
    for match in EMAIL.findall(text):
        if match.lower() != house["house_email"].lower():
            found.append(f"email ({match})")
    if CARD_EXPIRY.search(text):
        found.append("card expiry")

    return sorted(set(found))


def describe_held_back(model_draft: str, members: list[dict], house: dict) -> list[str]:
    """What the model wanted to send that our fixed message leaves out."""
    held = [f"{item} from the model's draft" for item in find_private(model_draft, members, house)]
    held.append("member's original message (not forwarded)")
    return held


def vendor_asks_for_private(text: str) -> bool:
    return bool(PRIVATE_ASK.search(text))
