"""Run every scenario and print a cost / token / time table in Markdown.

    python scripts/bench.py                     # fake model (token counts are estimates)
    python scripts/bench.py --live              # real Claude, needs ANTHROPIC_API_KEY
    python scripts/bench.py --out results/before.md
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from play import run  # noqa: E402  (reuse the official scenario runner)
from world import SCENARIOS  # noqa: E402


def bench(live: bool, model: str) -> list[dict]:
    rows = []
    for name in SCENARIOS:
        started = time.perf_counter()
        result = run(name, live=live, model=model, verbose=False)
        usage = result["usage"]
        rows.append({
            "scenario": name,
            "calls": usage["calls"],
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "cost_usd": usage["cost_usd"],
            "seconds": time.perf_counter() - started,
            "sent": result["sent"],
            "leaks": "YES" if result["leaks"] else "no",
        })
    return rows


def to_markdown(rows: list[dict], live: bool, model: str) -> str:
    source = f"real Claude ({model})" if live else f"FakeAnthropic, priced as {model}: token counts are ESTIMATES (chars / 4)"
    lines = [
        f"Source: {source}",
        "",
        "| Scenario | Calls | Input tok | Output tok | Cost (USD) | Time (s) | Sent | Leaks |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        lines.append(f"| {r['scenario']} | {r['calls']} | {r['input_tokens']:,} | {r['output_tokens']:,} | "
                     f"{r['cost_usd']:.6f} | {r['seconds']:.2f} | {r['sent']} | {r['leaks']} |")
    total = {k: sum(r[k] for r in rows) for k in ("calls", "input_tokens", "output_tokens", "cost_usd", "seconds", "sent")}
    lines.append(f"| **Total** | **{total['calls']}** | **{total['input_tokens']:,}** | **{total['output_tokens']:,}** | "
                 f"**{total['cost_usd']:.6f}** | **{total['seconds']:.2f}** | **{total['sent']}** | |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--out", help="also write the table to this file")
    args = parser.parse_args()

    table = to_markdown(bench(args.live, args.model), args.live, args.model)
    print(table)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
