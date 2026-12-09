"""End-to-end: build memory from a transcript, then ask questions at different times.

Compares two ways of handing memory to a reader:

* **assembled** — only the facts that hold at the question's instant, with their
  intervals (the output of ``context.assemble``);
* **naive** — every value ever stored, in no particular order, with no dates.

The second is what an append-only memory layer gives a model. If the assembler is
worth its existence, the gap should show up as wrong or evasive answers on the
naive side and correct ones on the assembled side.

    $env:CHRONOMEM_API_KEY = '...'
    .venv/Scripts/python scripts/ask.py
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

from chronomem import InMemoryStore, LLMJudge, MemoryWriter, Turn, assemble
from chronomem.extract import LLMExtractor, Message
from chronomem.llm import LLMError, OpenAICompatibleChat
from chronomem.models import Memory

READER_SYSTEM = """You answer questions about a user using ONLY the facts provided.

Rules:
- The facts are the only source of truth. Never use outside knowledge.
- The context begins with a reference time. Treat "now", "currently" and similar
  words as that reference time.
- Each fact carries a validity interval. A fact answers the question only if the
  questioned time falls inside its interval.
- If the facts do not determine the answer, reply exactly: I don't know
- Answer in one short sentence, no preamble."""

TURNS = [
    (datetime(2023, 1, 1, tzinfo=timezone.utc),
     "I live in Guangzhou but I'm moving to Beijing in June."),
    (datetime(2023, 6, 2, tzinfo=timezone.utc),
     "OK, all moved. Beijing is great."),
    (datetime(2024, 1, 5, tzinfo=timezone.utc),
     "I've relocated to Shanghai for work."),
    (datetime(2024, 2, 1, tzinfo=timezone.utc),
     "I'm in Berlin on a work stint until June, then back to Shanghai."),
]

QUESTIONS = [
    # Each question names the instant it is about; that instant — not the moment
    # the transcript ended — is what the context is assembled for.
    ("Where do I live now?", datetime(2024, 3, 1, tzinfo=timezone.utc),
     datetime(2024, 3, 1, tzinfo=timezone.utc), "Berlin"),
    ("Where did I live in August 2023?", datetime(2024, 3, 1, tzinfo=timezone.utc),
     datetime(2023, 8, 1, tzinfo=timezone.utc), "Beijing"),
    ("Where will I live in July 2024?", datetime(2024, 3, 1, tzinfo=timezone.utc),
     datetime(2024, 7, 1, tzinfo=timezone.utc), "Shanghai"),
    ("Which city was I in during December 2021?", datetime(2024, 3, 1, tzinfo=timezone.utc),
     datetime(2021, 12, 1, tzinfo=timezone.utc), "I don't know"),
]


def build(chat) -> tuple[InMemoryStore, object]:
    store = InMemoryStore()
    extractor = LLMExtractor(chat, strict=True)
    writer = MemoryWriter(store, LLMJudge(chat))

    for index, (at, text) in enumerate(TURNS, start=1):
        for fact in extractor.extract(
            session_id="ask",
            turn_id=f"t{index}",
            messages=[Message(role="user", content=text)],
            observed_at=at,
        ):
            writer.write(fact)
    return store, writer


def naive_context(memories: list[Memory]) -> str:
    """What an append-only store hands over: every value, no dates, no order."""
    lines = ["Known facts (in no particular order, dates unknown):"]
    for memory in memories:
        lines.append(f"- {memory.predicate}: {memory.value}")
    return "\n".join(lines)


def ask(chat, context: str, question: str) -> str:
    return chat.complete(
        system=READER_SYSTEM,
        user=f"{context}\n\nQuestion: {question}",
        json_mode=False,
    ).strip()


def correct(answer: str, expected: str) -> bool:
    if not answer:
        return False
    if expected == "I don't know":
        return "don't know" in answer.lower() or "do not know" in answer.lower()
    return expected.lower() in answer.lower()


def main() -> int:
    key = os.getenv("CHRONOMEM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        print("No CHRONOMEM_API_KEY / OPENAI_API_KEY set.")
        return 2

    model_name = os.getenv("CHRONOMEM_MODEL", "deepseek-chat")
    base_url = os.getenv("CHRONOMEM_BASE_URL", "https://api.deepseek.com/v1")
    chat = OpenAICompatibleChat(model_name, base_url=base_url, api_key=key)

    try:
        store, _writer = build(chat)
    except LLMError as exc:
        print(f"Model call failed while building memory: {exc}")
        return 1

    memories = store.all()
    print(f"{len(memories)} memories stored from {len(TURNS)} turns\n")

    score = {"assembled": 0, "naive": 0}
    rows: list[tuple[str, str, str, str, bool, bool]] = []

    for question, reference, at, expected in QUESTIONS:
        assembled = assemble(question, memories, at=at, budget=120)
        naive = naive_context(memories)

        try:
            answer_a = ask(chat, assembled.text, question)
            answer_n = ask(chat, naive, question)
        except LLMError as exc:
            print(f"Model call failed: {exc}")
            return 1

        ok_a = correct(answer_a, expected)
        ok_n = correct(answer_n, expected)
        score["assembled"] += ok_a
        score["naive"] += ok_n
        rows.append((question, expected, answer_a, answer_n, ok_a, ok_n))

    print(f"{'question':<38} {'expected':<10} {'assembled':<28} {'naive'}")
    print("-" * 100)
    for question, expected, answer_a, answer_n, ok_a, ok_n in rows:
        print(
            f"{question:<38} {expected:<10} "
            f"{('OK  ' if ok_a else 'XX  ') + answer_a[:22]:<28} "
            f"{('OK  ' if ok_n else 'XX  ') + answer_n[:22]}"
        )

    total = len(QUESTIONS)
    print(
        f"\nassembled {score['assembled']}/{total}   naive {score['naive']}/{total}"
    )
    print(f"\ncontext handed to the reader (first question):\n")
    print(assemble(QUESTIONS[0][0], memories, at=QUESTIONS[0][2], budget=120).text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
