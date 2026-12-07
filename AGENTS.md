# Working rules for this repo

Rules for anyone (person or AI coding assistant) changing code here.
The assignment brief is in `README.md`; this file is how we work on it.

## Never change

- `world/` and the JSON files in `data/`. They are reviewed against a clean copy.
- The `Concierge` class name, its method names and their return shapes in `agent/concierge.py`.
- The tool names: `get_member`, `create_ticket`, `list_open_tickets`, `find_vendors`,
  `propose_job`, `message_vendor`, `update_ticket`, `notify_human`.

## Safety rules (code enforces them, never the prompt alone)

1. **Nothing private leaves.** No member or family names, phones (any format), emails,
   addresses or card details in anything passed to `world.send_to_vendor`. Bookings go under
   the house name from `data/house.json`.
2. **Human approves the first message of every job.** `propose_job` never sends.
3. **Exactly once.** Every send has a stable idempotency key. Duplicate inbound messages,
   repeated tool calls, double approvals and network timeouts must not cause a second delivery.
4. **Verify confirmations** against the ticket. Mismatches or later changes go to a human.
5. **Silent vendor:** remind once, then hand to a human.
6. **When unsure, ask a human** (vague requests, cancellations, vendors asking for personal data).

The model is treated as untrusted input: it can suggest, code decides.

## Code layout

```text
agent/
  concierge.py   the required class; wires everything together
  store.py       in-memory state: tickets, proposals, alerts, seen message ids
  privacy.py     builds the safe job message, scans outgoing text for private data
  outbox.py      the single place that sends to vendors (idempotent, retries timeouts)
  tools.py       tool schemas + the code behind each tool
  loop.py        the model loop over client.messages.create, usage tracking
  verify.py      checks a vendor confirmation against the ticket
classifier/      Part 3: request / not_request model
tests/           pytest tests
```

## Code style

- Python 3.10+, standard library first. No agent frameworks.
- Small functions with clear names. A short docstring on every module and on any non-obvious function.
- Comments explain *why*, not *what*.
- Tool results are JSON objects; failures return `{"error": "..."}`.
- Must run unchanged with `FakeAnthropic` and `anthropic.Anthropic()`.

## Workflow

- One small step per commit, with a message that says what and why.
- Run before committing: `pytest -q` and `python play.py all`.
- On Windows set `PYTHONUTF8=1` (the world reads data files with the default encoding).
