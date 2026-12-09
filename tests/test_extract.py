"""Tests for the extractor: schema validation, date handling, failure policy."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from chronomem import InMemoryStore, MemoryWriter, RuleBasedJudge
from chronomem.extract import LLMExtractor, MAX_FACTS, Message
from chronomem.llm import LLMError
from chronomem.retrieval import timeline

T = datetime(2024, 3, 1, tzinfo=timezone.utc)


class ScriptedChat:
    def __init__(self, replies: list[str] | None = None, *, error: Exception | None = None):
        self.replies = replies or []
        self.error = error
        self.prompts: list[tuple[str, str]] = []
        self.calls = 0

    def complete(self, *, system: str, user: str) -> str:
        self.prompts.append((system, user))
        self.calls += 1
        if self.error is not None:
            raise self.error
        if not self.replies:
            raise AssertionError("script exhausted")
        return self.replies.pop(0)


def run(chat, *, turn_id="t1", observed_at=T, text="I live in Beijing."):
    extractor = LLMExtractor(chat)
    return extractor.extract(
        session_id="s1",
        turn_id=turn_id,
        messages=[Message(role="user", content=text)],
        observed_at=observed_at,
    )


GOOD = (
    '{"facts":[{"subject":"user","predicate":"lives in","value":"Beijing",'
    '"kind":"fact","confidence":0.8}]}'
)


def test_extracts_a_candidate_with_turn_timestamp():
    [fact] = run(ScriptedChat([GOOD]))
    assert fact.value == "Beijing"
    assert fact.slot == "user::residence", "predicate folding applies at extraction too"
    assert fact.valid_from == T, "an unstamped fact inherits the turn time"
    assert fact.source.session_id == "s1"
    assert fact.source.turn_id == "t1"


def test_explicit_valid_from_survives_extraction():
    reply = (
        '{"facts":[{"subject":"user","predicate":"employer","value":"Acme",'
        '"kind":"fact","confidence":0.9,"valid_from":"2023-03-01T00:00:00Z"}]}'
    )
    [fact] = run(ScriptedChat([reply]))
    assert fact.valid_from == datetime(2023, 3, 1, tzinfo=timezone.utc)
    assert fact.valid_from < T, "the stated start date must beat the turn time"


def test_bare_array_is_accepted():
    reply = '[{"subject":"user","predicate":"prefers editor","value":"Neovim"}]'
    [fact] = run(ScriptedChat([reply]))
    assert fact.value == "Neovim"
    assert fact.confidence == 0.7, "default confidence applies"


def test_out_of_range_confidence_is_clamped_not_rejected():
    reply = (
        '{"facts":[{"subject":"user","predicate":"lives in","value":"Oslo",'
        '"confidence":1.7}]}'
    )
    [fact] = run(ScriptedChat([reply]))
    assert fact.confidence == 1.0


def test_incomplete_items_are_dropped_without_failing_the_turn():
    reply = (
        '{"facts":[{"subject":"","predicate":"lives in","value":"X"},'
        '{"subject":"user","predicate":"","value":"Y"},'
        '{"subject":"user","predicate":"employer","value":"Acme"}]}'
    )
    facts = run(ScriptedChat([reply]))
    assert [f.value for f in facts] == ["Acme"], "only the complete item survives"


def test_fact_count_is_capped():
    items = ",".join(
        f'{{"subject":"user","predicate":"p{i}","value":"v{i}"}}' for i in range(MAX_FACTS + 5)
    )
    facts = run(ScriptedChat([f'{{"facts":[{items}]}}']))
    assert len(facts) == MAX_FACTS


def test_empty_result_is_a_legitimate_answer():
    assert run(ScriptedChat(['{"facts":[]}'])) == []


def test_malformed_json_is_retried():
    chat = ScriptedChat(["Sorry, this turn has nothing memorable.", GOOD])
    facts = run(chat)
    assert chat.calls == 2
    assert "Reply again with JSON only" in chat.prompts[1][1]
    assert [f.value for f in facts] == ["Beijing"]


def test_persistent_failure_yields_no_facts():
    chat = ScriptedChat(["nope", "still nope"])
    assert run(chat) == [], "a broken turn must not poison the store"


def test_transport_failure_yields_no_facts():
    assert run(ScriptedChat(error=LLMError("HTTP 500"))) == []


def test_prompt_includes_transcript_and_timestamp():
    chat = ScriptedChat([GOOD])
    run(chat, text="I just moved to Beijing.")
    system, user = chat.prompts[0]
    assert "I just moved to Beijing." in user
    assert T.isoformat() in user
    assert "valid_from" in system and "confidence" in system


def test_extraction_to_store_pipeline_builds_a_timeline():
    store = InMemoryStore()
    writer = MemoryWriter(store, RuleBasedJudge())

    replies = [
        '{"facts":[{"subject":"user","predicate":"lives in","value":"Guangzhou"}]}',
        '{"facts":[{"subject":"user","predicate":"lives in","value":"Beijing"}]}',
        '{"facts":[{"subject":"user","predicate":"lives in","value":"Shanghai"}]}',
    ]
    extractor = LLMExtractor(ScriptedChat(replies))
    for index, (day, text) in enumerate(
        [(0, "I live in Guangzhou."), (90, "I moved to Beijing."), (180, "Now in Shanghai.")],
        start=1,
    ):
        for fact in extractor.extract(
            session_id="s1",
            turn_id=f"t{index}",
            messages=[Message(role="user", content=text)],
            observed_at=T + timedelta(days=day),
        ):
            writer.write(fact)

    stories = timeline(store.all(), "user::residence")
    assert [m.value for m in stories] == ["Guangzhou", "Beijing", "Shanghai"]
    assert stories[-1].valid_to is None
    assert stories[0].valid_to == T + timedelta(days=90)
