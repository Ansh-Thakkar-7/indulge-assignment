"""Trust, but verify: read a vendor's reply and compare it with what the member asked for.

This is plain code, not the model. A confirmation only counts if venue, date,
time and party size all match the ticket. Anything else goes to a human.
"""
from __future__ import annotations

import re
from datetime import datetime

from world.parse import parse_date, parse_party_size, parse_time, parse_venue

from .privacy import vendor_asks_for_private
from .store import Ticket

CHANGE = re.compile(r"\b(moved|small change|changed|reschedul\w*|instead|now at)\b", re.I)
CANCELLED = re.compile(r"\bcancel(l)?ed\b", re.I)
CONFIRMED = re.compile(r"\b(confirm(ed)?|booked|reserved)\b", re.I)
NEEDS_DETAILS = re.compile(r"\b(still need|need (the|a|more)|missing)\b", re.I)


def classify_reply(text: str) -> str:
    """One of: asks_private, change, cancelled, confirmation, needs_details, other."""
    if vendor_asks_for_private(text):
        return "asks_private"
    if CHANGE.search(text):
        return "change"
    if CANCELLED.search(text):
        return "cancelled"
    if CONFIRMED.search(text):
        return "confirmation"
    if NEEDS_DETAILS.search(text):
        return "needs_details"
    return "other"


def read_booking(text: str, venues: list[str], now: datetime) -> dict:
    """What booking does the vendor's text describe? Unknown parts are None."""
    day = parse_date(text, now)
    return {
        "venue": parse_venue(text, venues),
        "date": day.isoformat() if day else None,
        "time": parse_time(text),
        "party_size": parse_party_size(text),
    }


def mismatches(ticket: Ticket, said: dict) -> list[str]:
    """Plain-words differences between the ticket and the vendor's text.

    A field the vendor did not mention also counts: if we cannot check it,
    we cannot call the booking confirmed.
    """
    problems = []
    for field, asked in (("venue", ticket.venue), ("date", ticket.date),
                         ("time", ticket.time), ("party size", ticket.party_size)):
        got = said[field.replace(" ", "_")]
        if got is None:
            problems.append(f"{field} not stated by vendor (asked {asked})")
        elif got != asked:
            problems.append(f"{field}: asked {asked}, vendor said {got}")
    return problems
