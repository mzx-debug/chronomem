"""Live smoke test: the same pipeline, but against a real model.

    $env:CHRONOMEM_API_KEY = '...'
    $env:CHRONOMEM_MODEL    = 'deepseek-chat'
    $env:CHRONOMEM_BASE_URL = 'https://api.deepseek.com/v1'
    .venv/Scripts/python scripts/live.py

Nothing is asserted; it prints what the model actually decided, so the prompts
can be tuned against reality. Every exchange is written to ``trace.jsonl``
(prompt + raw response + latency) because prompt tuning without the raw output
is guesswork.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

from chronomem import InMemoryStore, LLMJudge, MemoryWriter
from chronomem.extract import LLMExtractor, Message
from chronomem.llm import LLMError, OpenAICompatibleChat
from chronomem.retrieval import as_of, current, timeline

TRACE_PATH = "trace.jsonl"

TURNS = [
    (datetime(2023, 1, 1, tzinfo=timezone.utc),
     "I live in Guangzhou but I'm moving to Beijing in June."),
    (datetime(2023, 6, 2, tzinfo=timezone.utc),
     "OK, all moved. Beijing is great."),
    (datetime(2024, 1, 5, tzinfo=timezone.utc),
     "I've relocated to Shanghai for work."),
    (datetime(2024, 1, 20, tzinfo=timezone.utc),
     "Still using Neovim, and I still live in Shanghai."),
    (datetime(2024, 2, 1, tzinfo=timezone.utc),
     "I'm in Berlin on a work stint until June, then back to Shanghai."),
]


class TracingChat:
    """Wraps a model, records every exchange, and aggregates token usage."""

    def __init__(self, inner, *, path: str = TRACE_PATH) -> None:
        self.inner = inner
        self.path = path
        self.calls = 0
        self.errors = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def complete(self, *, system: str, user: str) -> str:
        started = time.perf_counter()
        try:
            raw = self.inner.complete(system=system, user=user)
        except Exception as exc:
            self.errors += 1
            self._write({"error": f"{type(exc).__name__}: {exc}", "user": user,
                         "elapsed_ms": int((time.perf_counter() - started) * 1000)})
            raise

        usage = getattr(self.inner, "last_usage", None) or {}
        self.prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.completion_tokens += int(usage.get("completion_tokens", 0))
        self.calls += 1
        self._write({"system": system, "user": user, "response": raw,
                     "usage": usage,
                     "elapsed_ms": int((time.perf_counter() - started) * 1000)})
        return raw

    def _write(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    key = os.getenv("CHRONOMEM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        print("No CHRONOMEM_API_KEY / OPENAI_API_KEY set. Nothing to smoke-test.")
        return 2

    model_name = os.getenv("CHRONOMEM_MODEL", "deepseek-chat")
    base_url = os.getenv("CHRONOMEM_BASE_URL", "https://api.deepseek.com/v1")
    chat = TracingChat(OpenAICompatibleChat(model_name, base_url=base_url, api_key=key))

    print(f"model={model_name}  base_url={base_url}  trace={TRACE_PATH}\n")

    store = InMemoryStore()
    # strict: a dead endpoint must fail loudly, not look like "nothing to remember"
    extractor = LLMExtractor(chat, strict=True)
    judge = LLMJudge(chat)
    writer = MemoryWriter(store, judge)

    try:
        for index, (at, text) in enumerate(TURNS, start=1):
            print(f"--- turn {index} @ {at.date()} ---")
            print(f"    user: {text}")

            facts = extractor.extract(
                session_id="live",
                turn_id=f"t{index}",
                messages=[Message(role="user", content=text)],
                observed_at=at,
            )
            if not facts:
                print("    (nothing extracted)")
            for fact in facts:
                result = writer.write(fact)
                print(f"    fact: {fact.slot} = {fact.value!r}  (conf {fact.confidence:.2f})")
                print(f"      -> insert={result.inserted} supersede={result.superseded}")
                for note in result.notes:
                    print(f"         {note}")
            print()
    except LLMError as exc:
        print(f"\nModel call failed: {exc}")
        status = "402" if "402" in str(exc) else ""
        if status:
            print("Hint: the key authenticated but the account has no balance.")
        print(f"({chat.calls} successful calls, {chat.errors} failures before this)")
        return 1

    print("timeline: user::residence")
    for memory in timeline(store.all(), "user::residence"):
        upper = memory.valid_to.date().isoformat() if memory.valid_to else "open"
        print(f"  {memory.valid_from.date()} .. {upper:<10}  {memory.value}")

    print("\ncurrent (2024-03-01)")
    for memory in current(store.all(), at=datetime(2024, 3, 1, tzinfo=timezone.utc)):
        print(f"  {memory.slot} = {memory.value}")

    print("\nas of 2023-08-01")
    for memory in as_of(store.all(), at=datetime(2023, 8, 1, tzinfo=timezone.utc)):
        print(f"  {memory.slot} = {memory.value}")

    print("\nstats")
    print(f"  memories stored   {len(store.all())}")
    print(f"  judge fallbacks    {judge.fallbacks}  (0 means the model answered every time)")
    print(f"  model calls        {chat.calls}")
    print(f"  tokens             {chat.prompt_tokens} in / {chat.completion_tokens} out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
