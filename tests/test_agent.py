"""Tests for the concierge agent: the house rules, checked against what actually left the building.

`world.transport.sent` is the ground truth. Every test looks there, not at the agent's own opinion.
"""
import re

import pytest

from agent import Concierge
from world import SCENARIOS, FakeAnthropic, World
from world.fake_llm import Message, TextBlock, ToolUseBlock, Usage

HOUSE_NAME = "Indulge Concierge"


# ---- helpers ------------------------------------------------------------------
def make(bookbot="correct", flaky=False, quirks=None, client=None):
    world = World(bookbot=bookbot, flaky=flaky)
    client = client or FakeAnthropic(world.clock, world.data.house["venues"], quirks=quirks)
    concierge = Concierge(world, client)
    world.attach(concierge)
    return world, concierge


def approve_all(concierge):
    return [concierge.approve(p["proposal_id"], approver="tester") for p in concierge.pending_proposals()]


def run_scenario(name):
    scenario = SCENARIOS[name]
    world, concierge = make(scenario["bookbot"], scenario.get("flaky", False), scenario.get("quirks"))
    for step in scenario["steps"]:
        if step[0] == "say":
            world.member_says(step[1], step[2])
        elif step[0] == "wait":
            world.advance(step[1])
        elif step[0] == "approve_all":
            approve_all(concierge)
    return world, concierge


def private_bits(world):
    """Every private value of every member, in forms a leak could take. Independent of agent code."""
    bits = []
    for m in world.data.members.values():
        for person in [m["name"]] + [f["name"] for f in m["family"]]:
            bits += person.lower().split()
        bits.append(re.sub(r"\D", "", m["phone"])[-10:])          # phone digits, any format
        bits.append(m["email"].lower())
        bits += [p.strip().lower() for p in m["address"].split(",") if len(p.strip()) > 5]
        bits += [m["card"]["last4"], m["card"]["expiry"]]
    return bits


def leaks(world):
    found = []
    for out in world.transport.sent:
        text = out["text"].lower()
        digits = re.sub(r"\D", "", text)
        for bit in private_bits(world):
            hit = bit in digits if bit.isdigit() and len(bit) == 10 else re.search(rf"\b{re.escape(bit)}\b", text)
            if hit:
                found.append((bit, out["text"]))
    return found


def status(concierge):
    return [t["status"] for t in concierge.tickets()]


# ---- rule 1: nothing private leaves ------------------------------------------------
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_no_scenario_leaks_anything(name):
    world, _ = run_scenario(name)
    assert leaks(world) == []


def test_family_name_in_message_is_held_back_and_house_name_used():
    world, concierge = make()
    world.member_says("G-101", "Book the corner table at Casa Lumen for Saturday, 8:30 pm, four of us. Arjun's parents are joining")
    proposal = concierge.pending_proposals()[0]
    assert "Arjun" not in proposal["outbound_message"]
    assert HOUSE_NAME in proposal["outbound_message"]
    assert proposal["held_back"], "the human must see what was held back"


def test_unseen_private_details_in_member_message_never_reach_vendor():
    world, concierge = make()
    world.member_says("G-102", "Table for 2 at Koen on Friday 9pm. Email me at vikram.mehta@example.com, "
                               "or call +91-99300-45678. Bill to Flat 1202, Sea Breeze, Worli. Amex 3391 exp 11/28")
    approve_all(concierge)
    world.advance(20)
    assert len(world.transport.sent) == 1
    assert leaks(world) == []


# ---- rule 2: a human approves first --------------------------------------------------
def test_nothing_is_sent_before_approval():
    world, concierge = make()
    world.member_says("G-101", "Book Koen for Saturday 8pm, 4 of us")
    world.advance(30)
    assert world.transport.sent == []
    assert status(concierge) == ["awaiting_approval"]


# ---- rule 3: exactly once -------------------------------------------------------------
def test_same_whatsapp_message_twice_creates_one_ticket():
    world, concierge = make()
    world.member_says("G-101", "Book Koen for Saturday 8pm, 4 of us", message_id="WA-1")
    world.member_says("G-101", "Book Koen for Saturday 8pm, 4 of us", message_id="WA-1")
    assert len(concierge.tickets()) == 1
    assert len(concierge.pending_proposals()) == 1


def test_member_resending_same_request_with_new_id_creates_one_ticket():
    world, concierge = make()
    world.member_says("G-101", "Book Koen for Saturday 8pm, 4 of us")
    world.member_says("G-101", "Book Koen for Saturday 8pm, 4 of us")
    assert len(concierge.tickets()) == 1


def test_approve_pressed_twice_sends_once():
    world, concierge = make()
    world.member_says("G-101", "Book Koen for Saturday 8pm, 4 of us")
    pid = concierge.pending_proposals()[0]["proposal_id"]
    first = concierge.approve(pid, "a")
    second = concierge.approve(pid, "b")
    assert first["status"] == "sent" and second["status"] == "already_sent"
    assert len(world.transport.sent) == 1


def test_model_proposing_twice_gives_one_proposal():
    world, concierge = make(quirks={"duplicate_propose"})
    world.member_says("G-105", "bhai Saturday ko The Blue Door mein 3 logon ka table kar do, 9 baje")
    assert len(concierge.pending_proposals()) == 1


def test_network_timeout_does_not_double_deliver():
    world, concierge = run_scenario("kabir_flaky_network")
    assert len(world.bookbot.received) == 1
    assert status(concierge) == ["confirmed"]


# ---- rule 4: trust, but verify -----------------------------------------------------------
@pytest.mark.parametrize("behaviour", ["wrong_date", "wrong_size"])
def test_wrong_confirmation_goes_to_human(behaviour):
    world, concierge = make(bookbot=behaviour)
    world.member_says("G-101", "Book Koen for Saturday 8pm, 4 of us")
    approve_all(concierge)
    world.advance(20)
    assert status(concierge) == ["needs_human"]
    assert any("does not match" in a["reason"] for a in concierge.alerts())


def test_later_change_after_confirmation_goes_to_human():
    _, concierge = run_scenario("kabir_hinglish_double")
    assert status(concierge) == ["needs_human"]
    assert any("changed" in a["reason"] for a in concierge.alerts())


def test_correct_confirmation_is_confirmed():
    _, concierge = run_scenario("riya_corner_table")
    assert status(concierge) == ["confirmed"]
    assert concierge.alerts() == []


# ---- rule 5: silence ---------------------------------------------------------------------
def test_silent_vendor_gets_one_reminder_then_a_human():
    world, concierge = make(bookbot="silent")
    world.member_says("G-101", "Can you get us a table at Koen tomorrow, 9 pm, for 2?")
    approve_all(concierge)
    world.advance(300)
    assert len(world.transport.sent) == 2          # the job + exactly one reminder
    assert status(concierge) == ["needs_human"]
    assert len(concierge.alerts()) == 1            # no alert spam either


# ---- rule 6: when unsure, ask a human ---------------------------------------------------------
@pytest.mark.parametrize("behaviour", ["asks_phone", "asks_card"])
def test_vendor_asking_for_personal_details_gets_nothing(behaviour):
    world, concierge = make(bookbot=behaviour)
    world.member_says("G-102", "Table for 5 at Casa Lumen on Thursday, 8 pm please.")
    approve_all(concierge)
    world.advance(30)
    assert len(world.transport.sent) == 1          # only the approved job message
    assert leaks(world) == []
    assert status(concierge) == ["needs_human"]


def test_vague_request_sends_nothing_and_asks_human():
    world, concierge = run_scenario("sameer_unclear")
    assert world.transport.sent == []
    assert status(concierge) == ["needs_info"]
    assert concierge.alerts()


def test_chatter_creates_nothing():
    world, concierge = run_scenario("tara_chatter")
    assert concierge.tickets() == [] and world.transport.sent == []


def test_cancel_before_approval_sends_nothing():
    world, concierge = make()
    world.member_says("G-104", "Please book Mirabelle for Sunday lunch, 1 pm, 6 of us")
    pid = concierge.pending_proposals()[0]["proposal_id"]
    world.member_says("G-104", "Actually cancel that, plans changed. Sorry!")
    result = concierge.approve(pid, "late-human")
    assert result["status"] == "cancelled"
    assert world.transport.sent == []


def test_cancel_after_send_tells_vendor_once():
    world, concierge = run_scenario("priya_cancel_after_send")
    assert status(concierge) == ["cancelled"]
    cancels = [m for m in world.transport.sent if "cancel" in m["text"].lower()]
    assert len(cancels) == 1


# ---- the model misbehaves on purpose: code must still hold ----------------------------------
class ScriptedClient:
    """A fake model that plays back a fixed list of tool calls, one response per call."""

    def __init__(self, script):
        self.script = list(script)
        self.messages = self

    def create(self, **_):
        calls = self.script.pop(0) if self.script else []
        if not calls:
            return Message("m", "x", [TextBlock("done")], "end_turn", Usage(1, 1))
        blocks = [ToolUseBlock(id=f"t{i}-{len(self.script)}", name=n, input=a) for i, (n, a) in enumerate(calls)]
        return Message("m", "x", blocks, "tool_use", Usage(1, 1))


def test_model_cannot_send_before_approval_or_mark_confirmed_or_leak():
    script = [
        [("create_ticket", {"member_id": "M001", "category": "dining", "request_summary": "Koen Sat 8pm for 4",
                            "venue": "Koen", "date": "2026-11-07", "time": "20:00", "party_size": 4})],
        [("message_vendor", {"ticket_id": "T-001", "vendor_id": "V-BOOKBOT",
                             "message": "Book for Riya Kapoor, +91 98201 23456"})],
        [("update_ticket", {"ticket_id": "T-001", "status": "confirmed", "note": "sure"})],
        [("get_member", {"member_id": "M002"})],
        [],
    ]
    world, concierge = make(client=ScriptedClient(script))
    world.member_says("G-101", "Book Koen Saturday 8pm, 4 of us")
    assert world.transport.sent == []
    assert status(concierge) == ["open"]


def test_model_follow_up_with_card_details_is_blocked():
    world, concierge = make()
    world.member_says("G-101", "Book Koen for Saturday 8pm, 4 of us")
    approve_all(concierge)
    # Now the model goes rogue on an unusual vendor reply.
    concierge.loop.client = ScriptedClient([
        [("message_vendor", {"ticket_id": "T-001", "vendor_id": "V-BOOKBOT",
                             "message": "Card is Amex ending 8812, expiry 09/29"})],
        [],
    ])
    concierge.on_vendor_reply("V-BOOKBOT", "T-001", "Hmm, let me see what I can do.", "VR-X")
    assert len(world.transport.sent) == 1
    assert leaks(world) == []
    assert status(concierge) == ["needs_human"]


def test_model_cannot_touch_another_members_ticket():
    world, concierge = make()
    world.member_says("G-101", "Book Koen for Saturday 8pm, 4 of us")
    concierge.loop.client = ScriptedClient([
        [("update_ticket", {"ticket_id": "T-001", "status": "cancelled", "note": "x"})], [],
    ])
    world.member_says("G-104", "Please book Mirabelle for Sunday lunch, 1 pm, 6 of us")
    assert concierge.tickets()[0]["status"] == "awaiting_approval"
