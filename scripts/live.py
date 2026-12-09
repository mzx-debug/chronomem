"""Live smoke test: the same pipeline, but against a real model.

    $env:CHRONOMEM_API_KEY = '...'
    $env:CHRONOMEM_MODEL   = 'deepseek-chat'          # or any chat model
    $env:CHRONOMEM_BASE_URL = 'https://api.deepseek.com/v1'
    .venv/Scripts/python scripts/live.py

Nothing here is asserted; it prints what the model actually decided so the
prompts can be tuned against reality instead of a scripted fixture.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone

from chronomem import InMemoryStore, LLMJudge, MemoryWriter
from chronomem.extract import LLMExtractor, Message
from chronomem.retrieval import current, timeline

TURNS = [
    (datetime(2023, 1, 1, tzinfo=timezone.utc), "I live in Guangzhou but I'm moving to Beijing in June."),
    (datetime(2023, 6, 2, tzinfo=timezone.utc), "OK, all moved. Beijing is great."),
    (datetime(2024, 1, 5, tzinfo=timezone.utc), "I've relocated to Shanghai for work."),
    (datetime(2024, 1, 20, tzinfo=timezone.utc), "Still using Neovim, and I still live in Shanghai."),
]


def main() -> int:
    key = os.getenv("CHRONOMEM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        print("No CHRONOMEM_API_KEY / OPENAI_API_KEY set. Nothing to smoke-test.")
        return 2

    from chronomem.llm import OpenAICompatibleChat

    model_name = os.getenv("CHRONOMEM_MODEL", "gpt-4o-mini")
    base_url = os.getenv("CHRONOMEM_BASE_URL", "https://api.openai.com/v1")
    chat = OpenAICompatibleChat(model_name, base_url=base_url, api_key=key)

    print(f"model={model_name} base_url={base_url}\n")

    store = InMemoryStore()
    extractor = LLMExtractor(chat)
    writer = MemoryWriter(store, LLMJudge(chat))

    for index, (at, text) in enumerate(TURNS, start=1):
        print(f"--- turn {index} @ {at.date()} ---")
        print(f"    {text}")

        facts = extractor.extract(
            session_id="live",
            turn_id=f"t{index}",
            messages=[Message(role="user", content=text)],
            observed_at=at,
        )
        if not facts:
            print("    (extractor returned nothing)")
        for fact in facts:
            result = writer.write(fact)
            reason = result.plan.actions[0].op if result.plan.actions else "none"
            print(f"    extracted {fact.slot}={fact.value!r}")
            print(
                f"    -> insert={result.inserted} supersede={result.superseded} "
                f"(first action: {reason})"
            )
            for note in result.notes:
                print(f"       note: {note}")
        print()

    print("timeline")
    for memory in timeline(store.all(), "user::residence"):
        upper = memory.valid_to.date().isoformat() if memory.valid_to else "open"
        print(f"  {memory.valid_from.date()} .. {upper}  {memory.value}")

    print("\ncurrent")
    for memory in current(store.all(), at=datetime(2024, 3, 1, tzinfo=timezone.utc)):
        print(f"  {memory.slot} = {memory.value}")

    print(f"\n{len(store.all())} memories, 0 deletions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
