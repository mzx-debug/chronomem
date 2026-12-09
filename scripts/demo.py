"""The full pipeline: dialogue -> facts -> judged writes -> temporal store.

Runs fully offline with a scripted model so the behaviour is inspectable
without an API key:

    .venv/Scripts/python scripts/demo.py
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from chronomem import InMemoryStore, LLMJudge, MemoryWriter, assemble
from chronomem.extract import LLMExtractor, Message
from chronomem.retrieval import current, timeline

SESSION = "user-42/session-7"


class ScriptedChat:
    """Stands in for a model: replies are keyed by the turn id in the prompt."""

    def __init__(self, script: dict[str, list[str] | str]) -> None:
        self.script = {
            turn_id: list(replies) if isinstance(replies, list) else [replies]
            for turn_id, replies in script.items()
        }

    def complete(self, *, system: str, user: str) -> str:
        for turn_id, replies in self.script.items():
            if f"turn={turn_id}" in user:
                return replies.pop(0)
        raise AssertionError(f"no scripted reply for prompt:\n{user}")


EXTRACTION = {
    "t1": '{"facts":[{"subject":"user","predicate":"lives in","value":"Guangzhou",'
          '"kind":"fact","confidence":0.8}]}',
    "t2": '{"facts":[{"subject":"user","predicate":"lives in","value":"Beijing",'
          '"kind":"fact","confidence":0.85}]}',
    "t3": '{"facts":[{"subject":"user","predicate":"lives in","value":"Shanghai",'
          '"kind":"fact","confidence":0.9}]}',
    "t4": '{"facts":[{"subject":"user","predicate":"prefers editor","value":"Neovim",'
          '"kind":"preference","confidence":0.7}]}',
    "t5": '{"facts":[{"subject":"user","predicate":"lives in","value":"Shanghai",'
          '"kind":"fact","confidence":0.9}]}',
}

TURNS = [
    ("t1", datetime(2023, 1, 1, tzinfo=timezone.utc), "user", "I live in Guangzhou."),
    ("t2", datetime(2023, 6, 1, tzinfo=timezone.utc), "user", "I just moved to Beijing."),
    ("t3", datetime(2024, 1, 1, tzinfo=timezone.utc), "user", "I'm in Shanghai now."),
    ("t4", datetime(2024, 2, 1, tzinfo=timezone.utc), "user", "I use Neovim, by the way."),
]


def run() -> None:
    store = InMemoryStore()
    extractor = LLMExtractor(ScriptedChat(EXTRACTION))

    # The judge gets a scripted verdict per write, mirroring what a model would
    # decide: restatements identical, later residences contradict, preferences
    # are their own slot.
    # Which values replace the newest incumbent. Everything else is its own slot.
    supersedes = {"Beijing", "Shanghai"}

    class ScriptedJudge:
        def classify(self, candidate, candidates):
            from chronomem.conflict import Relation, RelationVerdict

            if candidates and candidates[0].value == candidate.value:
                return RelationVerdict(
                    relation=Relation.DUPLICATE,
                    target_id=candidates[0].id,
                    reason="scripted: restatement",
                )
            if candidate.value in supersedes and candidates:
                return RelationVerdict(
                    relation=Relation.CONTRADICTS,
                    target_id=candidates[0].id,
                    reason="scripted: value changed over time",
                )
            return RelationVerdict(relation=Relation.UNRELATED, reason="scripted: new slot")

    writer = MemoryWriter(store, ScriptedJudge())

    print("=" * 72)
    for turn_id, at, role, text in TURNS:
        facts = extractor.extract(
            session_id=SESSION,
            turn_id=turn_id,
            messages=[Message(role=role, content=text)],
            observed_at=at,
        )
        print(f"\n{at.date()}  [{turn_id}]  {text}")
        for fact in facts:
            result = writer.write(fact)
            print(
                f"    -> write {fact.slot}: {fact.value!r} "
                f"(insert={result.inserted}, supersede={result.superseded})"
            )

    print("\n" + "=" * 72)
    print("timeline for user::residence\n")
    for memory in timeline(store.all(), "user::residence"):
        upper = memory.valid_to.date().isoformat() if memory.valid_to else "open".ljust(10)
        flag = "" if memory.valid_to is None else "  (closed)"
        print(
            f"  {memory.valid_from.date()} .. {upper}  "
            f"{memory.value:<10} confidence={memory.confidence:.2f}{flag}"
        )

    print("\ncurrent state")
    for memory in current(store.all(), at=datetime(2024, 3, 1, tzinfo=timezone.utc)):
        print(f"  {memory.slot} = {memory.value!r}")

    print("\nas of 2023-08-01")
    from chronomem import as_of

    for memory in as_of(store.all(), datetime(2023, 8, 1, tzinfo=timezone.utc)):
        print(f"  {memory.slot} = {memory.value!r}")

    print("\nre-stating the same fact (idempotence)")
    again = extractor.extract(
        session_id=SESSION,
        turn_id="t5",
        messages=[Message(role="user", content="Still in Shanghai.")],
        observed_at=datetime(2024, 3, 15, tzinfo=timezone.utc),
    )
    for fact in again or []:
        result = writer.write(fact)
        print(f"    -> {result.inserted} insert(s), {result.superseded} supersede(s)")

    print("\n" + "=" * 72)
    print("context assembly for the question 'Where do I live?'\n")
    assembled = assemble(
        "Where do I live?",
        store.all(),
        at=datetime(2024, 3, 1, tzinfo=timezone.utc),
        include_history=True,
        budget=120,
    )
    print(assembled.text)
    print(f"\n  {assembled.tokens} tokens, {len(assembled.included)} facts, "
          f"{len(assembled.dropped)} dropped to fit the budget")

    print("\n" + "=" * 72)
    print(f"{len(store.all())} memories stored; zero rows deleted.")


if __name__ == "__main__":
    run()
