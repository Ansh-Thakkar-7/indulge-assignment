# Notes

## How the agent is put together

One principle: **the model suggests, code decides.** The model is good at reading messy
WhatsApp text; everything a house rule depends on is plain, testable code.

```text
member message ─► gate (small classifier) ─► model loop + guarded tools ─► ticket + proposal (nothing sent)
human approves ─► outbox (privacy scan, idempotency key, timeout retry) ─► vendor
vendor reply   ─► verify.py (code, no model) ─► confirmed  |  alert for a human
every minute   ─► silent vendor: one reminder, then a human
```

| File | Job |
| --- | --- |
| `agent/concierge.py` | The required class; wires everything together |
| `agent/loop.py` | My own tool-use loop over `client.messages.create`; usage and cost tracking |
| `agent/tools.py` | The 8 tools. Guards: own-member only, `propose_job` never sends, model cannot set `confirmed` |
| `agent/privacy.py` | Builds the vendor message from ticket fields only; scans any other text for private data of *any* member |
| `agent/outbox.py` | The single exit. Final privacy scan, stable idempotency key, retries timeouts with the same key |
| `agent/verify.py` | Compares a vendor's confirmation with the ticket (venue, date, time, size) |
| `agent/store.py` | In-memory state: tickets, proposals, alerts, seen message ids |

How each rule is enforced:
1. **Nothing private leaves:** the first job message is built by code from allowed fields under the house name; the model's draft is only used to tell the approver what was held back. `get_member` never returns contact details, so the model cannot leak what it never saw.
2. **Human approves first:** `propose_job` only stores a proposal; `message_vendor` is refused until the job was approved and sent.
3. **Exactly once:** dedup on inbound message id, same-request dedup on tickets, repeat-call guard in the loop, one pending proposal per ticket, idempotency keys on every send (`job:`, `remind:`, `cancel:`, hashed follow-ups).
4. **Verify:** confirmations are parsed and compared in code. Any mismatch, a missing field, or a change after confirmation goes to a human.
5. **Silence:** 15 min → one reminder, 15 more → human. Exactly one reminder and one alert, however long the wait.
6. **Unsure → human:** vague requests (`needs_info`), cancellations, vendors asking for personal data, unexpected replies, model or network failures. 16 alert paths in total; 13 are raised by code, so they do not depend on the model.

## Numbers

`python play.py all`: all 11 scenarios behave as intended, **0 leaks, 0 double sends**. `pytest`: **40 passed**, including
a scripted "rogue model" that tries to send before approval, mark a ticket confirmed, send card details and touch another member's ticket.

**No API key was available, so every model number below comes from `FakeAnthropic`: token counts are its estimates
(characters / 4), priced at Haiku rates.** `scripts/bench.py --live` and `classifier/compare.py --live` produce real numbers when a key is set.

| | Model calls | Input tokens | Output tokens | Cost (USD) |
| --- | ---: | ---: | ---: | ---: |
| Typical booking (e.g. `riya_corner_table`) | 5 | 6,554 | 400 | 0.00086 |
| All 11 scenarios, before | 59 | 73,957 | 3,976 | 0.00939 |
| All 11 scenarios, after | 56 | 71,011 | 3,922 | 0.00906 |

**The change that cut cost:** the classifier runs before the model, and chatter skips the model entirely
(`tara_chatter`: 3 calls → 0). The scenarios are mostly bookings, so the total only drops about 3%. In `train.csv`, 57% of messages
are chatter, so on real traffic this removes roughly half of all first model calls, and their latency.
A second saving was a design choice from the start: vendor replies and timers are handled in code, so confirmations,
private-data requests and reminders cost **0 model calls**. Full tables: `results/numbers_before.md`, `results/numbers_after.md`.

## The small model (Part 3)

TF-IDF on words and character n-grams (handles typos, Hinglish, emoji) plus logistic regression; 0.1 MB, CPU only.
Before training, duplicates are merged and the 27 messages with conflicting labels take the majority label (ties → `request`).
The decision threshold is set to 0.43 using F2 (recall counts double), because a missed request costs more than a false alarm.

| On 100 held-out messages | Accuracy | Missed requests | Speed | Cost per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Small model | 97% | 2 | 0.2 ms | $0 |
| Claude Haiku (**estimated**, no key) | n/a | n/a | ~300–800 ms | ~$0.01 |

Most of the held-out "errors" turned out to be wrong labels in the data (e.g. "my new number is …" labelled `request`).
All the new phrasings I tried (cab, F1 tickets, Hinglish, doctor, spa) were caught.

**Where it fits and how to prove it is safe:** it is only a gate in front of the model, and it fails open (if it is
missing or errors, every message goes to the model). Messages containing "cancel" always bypass it. Skipped messages are kept
(`skipped_chatter`) so a person can audit them. Before relying on it in production I would label a few hundred real
messages a week, track recall on `request` (target ≥ 98%), sample the skipped messages by hand, and only then
raise the threshold.

## What breaks first at 1,000 members and 50 bookings a day

1. **State lives in memory.** A restart loses tickets, proposals and the idempotency record. → Postgres, with the seen-message
   ids and send keys written in the same transaction as the ticket change, so exactly-once survives a crash.
2. **One process, no locks.** Two workers could handle the same ticket. → A queue partitioned by ticket, or a row lock per ticket.
3. **Human approval becomes the bottleneck.** → An approval queue with priority and SLAs; later, auto-approve low-risk repeats
   (same member, same venue, code-built message) once there is a track record.
4. **Parsing.** Dates and times use the simple parsers in `world/parse.py`. "Next Friday" or "around 9" will produce `needs_info`
   more often than a person would. Safe, but it creates human work.
5. **Alerts are one flat list.** → Route by type and urgency (a wrong confirmation tonight beats a vague weekend idea).

## Unfinished, and what I would do with another day

- **Not run against real Claude** (no key). The loop uses only the standard SDK interface, but real prompts and tool
  descriptions need a live pass, plus prompt caching on the system prompt and tools.
- **No follow-up when a member or the team never replies** to a `needs_info` / `needs_human` ticket. I would add one
  escalation alert after a few hours, the same pattern as the silent vendor.
- Only dining with BookBot is exercised; transport (City Cars) and human vendors with replies hours later are untested.
- Phone numbers in member messages still reach our own model. I would mask them before the model sees them.

## How I used AI tools

I used Claude Code as a pair programmer. Before writing code I set the rules in `AGENTS.md` / `CLAUDE.md`
(never touch `world/`, the six safety rules, layout and style). Then I built in small steps (state → privacy → tools → loop →
concierge → tests → numbers → classifier). At each step I reviewed the design and code, ran the scenarios and tests, and
asked for changes. The key design choices were decided step by step: code-built vendor messages, idempotency keys,
code-side verification, and the classifier as a fail-open gate. The git history follows those steps.

## Running it

```bash
pip install -r requirements.txt
python play.py all          # 11 scenarios
pytest -q                   # 40 tests
python scripts/bench.py     # cost table
python classifier/train.py  # retrain the classifier; python classifier/compare.py to compare
```

Developed on Windows: run with `PYTHONUTF8=1`, because `world/data.py` reads files without an explicit encoding
and the emoji in `data/groups.json` fail under the Windows default code page.
