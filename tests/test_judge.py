"""Tests for the LLM judge: prompt shape, output validation, retry, fallback.

No network is involved — ``ScriptedChat`` replays canned replies and records
the prompts it was given, so the failure modes (bad JSON, hallucinated ids)
are reproducible.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from chronomem import (
    CandidateFact,
    InMemoryStore,
    LLMJudge,
    MemoryWriter,
    MemoryStatus,
    RuleBasedJudge,
    SourceRef,
)
from chronomem.conflict import Relation, RelationVerdict
from chronomem.llm import LLMError

T = datetime(2024, 1, 1, tzinfo=timezone.utc)


class ScriptedChat:
    """Replays replies in order; raises if the script runs out."""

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


def fact(value: str, at: datetime, *, predicate: str = "lives in"):
    return CandidateFact(
        subject="user",
        predicate=predicate,
        value=value,
        valid_from=at,
        source=SourceRef(session_id="s1", turn_id=f"t-{at.isoformat()}"),
    )


def seed(store: InMemoryStore, value: str, at: datetime):
    writer = MemoryWriter(store, RuleBasedJudge())
    writer.write(fact(value, at))
    return store.all()[0]


def test_empty_slot_never_calls_the_model():
    chat = ScriptedChat([])
    judge = LLMJudge(chat)
    verdict = judge.classify(fact("Beijing", T), [])
    assert chat.calls == 0
    assert verdict.relation is Relation.UNRELATED


def test_prompt_carries_slot_candidate_and_competitors():
    store = InMemoryStore()
    existing = seed(store, "Beijing", T)

    chat = ScriptedChat(['{"relation":"contradicts","target_id":"%s","reason":"moved"}' % existing.id])
    judge = LLMJudge(chat)
    judge.classify(fact("Shanghai", T + timedelta(days=10)), [existing])

    system, user = chat.prompts[0]
    assert "user::residence" in user
    assert "'Shanghai'" in user
    assert str(existing.id) in user
    assert "valid_from" in user and "valid_to" in user
    assert "Do not decide which assertion wins" in system, (
        "the prompt must not outsource interval arithmetic to the model"
    )


def test_valid_json_is_mapped_to_a_verdict():
    store = InMemoryStore()
    existing = seed(store, "Beijing", T)
    chat = ScriptedChat(['{"relation":"contradicts","target_id":"%s","reason":"moved"}' % existing.id])

    verdict = LLMJudge(chat).classify(fact("Shanghai", T + timedelta(days=10)), [existing])
    assert verdict.relation is Relation.CONTRADICTS
    assert verdict.target_id == existing.id


def test_code_fences_are_tolerated():
    store = InMemoryStore()
    existing = seed(store, "Beijing", T)
    chat = ScriptedChat(
        ["```json\n" + '{"relation":"duplicate","target_id":"%s","reason":"same"}' % existing.id + "\n```"]
    )

    verdict = LLMJudge(chat).classify(fact("Beijing", T + timedelta(days=2)), [existing])
    assert verdict.relation is Relation.DUPLICATE


def test_malformed_json_is_retried_then_succeeds():
    store = InMemoryStore()
    existing = seed(store, "Beijing", T)
    chat = ScriptedChat(
        [
            "I think it contradicts, but I am not sure.",  # not JSON
            '{"relation":"contradicts","target_id":"%s","reason":"moved"}' % existing.id,
        ]
    )

    judge = LLMJudge(chat, max_retries=1)
    verdict = judge.classify(fact("Shanghai", T + timedelta(days=10)), [existing])

    assert chat.calls == 2
    assert "Reply again with JSON only" in chat.prompts[1][1], "retry must restate the schema"
    assert verdict.relation is Relation.CONTRADICTS


def test_hallucinated_target_id_degrades_to_unrelated():
    store = InMemoryStore()
    existing = seed(store, "Beijing", T)
    chat = ScriptedChat(
        ['{"relation":"contradicts","target_id":"00000000-0000-0000-0000-000000000000","reason":"x"}']
    )

    verdict = LLMJudge(chat).classify(fact("Shanghai", T + timedelta(days=10)), [existing])
    assert verdict.relation is Relation.UNRELATED
    assert verdict.target_id is None
    assert "not in candidate set" in verdict.reason


def test_transport_failure_falls_back_to_rule_based_judge():
    store = InMemoryStore()
    existing = seed(store, "Beijing", T)
    chat = ScriptedChat(error=LLMError("HTTP 503"))

    judge = LLMJudge(chat, max_retries=0)
    verdict = judge.classify(fact("Shanghai", T + timedelta(days=10)), [existing])

    assert verdict.relation is Relation.CONTRADICTS, "fallback reaches the same semantic answer"
    assert "fell back" in verdict.reason


def test_end_to_end_write_with_llm_judge_supersedes():
    store = InMemoryStore()
    beijing = seed(store, "Beijing", T)
    chat = ScriptedChat(['{"relation":"contradicts","target_id":"%s","reason":"moved"}' % beijing.id])
    writer = MemoryWriter(store, LLMJudge(chat))

    result = writer.write(fact("Shanghai", T + timedelta(days=10)))
    assert result.superseded == 1

    old = store.get(beijing.id)
    assert old is not None and old.status is MemoryStatus.SUPERSEDED
    assert old.valid_to == T + timedelta(days=10)


def test_backfill_ordering_is_enforced_by_code_not_the_model():
    """The model is told not to reason about time; even if it does, code wins."""
    store = InMemoryStore()
    writer = MemoryWriter(store, RuleBasedJudge())
    writer.write(fact("Beijing", T + timedelta(days=30)))
    far = store.all()[0]

    # A model that answers "contradicts" for an *earlier* assertion is not wrong
    # semantically; plan_resolution still clamps the interval correctly.
    chat = ScriptedChat(['{"relation":"contradicts","target_id":"%s","reason":"earlier"}' % far.id])
    judge = LLMJudge(chat)
    verdict = judge.classify(fact("Guangzhou", T), [far])
    assert verdict.relation is Relation.CONTRADICTS

    from chronomem.conflict import plan_resolution

    plan = plan_resolution(fact("Guangzhou", T), [far], verdict)
    [insert] = plan.actions
    assert insert.memory.valid_from == T
    assert insert.memory.valid_to == T + timedelta(days=30), "clamped by code, not by the model"


@pytest.mark.parametrize("relation", ["duplicate", "refines", "contradicts", "unrelated"])
def test_every_relation_value_round_trips(relation: str):
    store = InMemoryStore()
    existing = seed(store, "Beijing", T)
    chat = ScriptedChat(
        ['{"relation":"%s","target_id":"%s","reason":"r"}' % (relation, existing.id)]
    )
    judge = LLMJudge(chat)
    verdict = judge.classify(fact("Shanghai", T + timedelta(days=10)), [existing])
    assert verdict.relation is Relation(relation)


def test_unknown_relation_falls_back():
    store = InMemoryStore()
    existing = seed(store, "Beijing", T)
    chat = ScriptedChat(['{"relation":"supersedes","target_id":"%s"}' % existing.id])

    verdict = LLMJudge(chat, max_retries=0).classify(
        fact("Shanghai", T + timedelta(days=10)), [existing]
    )
    assert verdict.relation is Relation.CONTRADICTS
    assert "fell back" in verdict.reason


def test_fallbacks_are_counted_for_observability():
    """Silent degradation is fine; invisible degradation is not."""
    store = InMemoryStore()
    existing = seed(store, "Beijing", T)
    judge = LLMJudge(ScriptedChat(error=LLMError("down")), max_retries=0)

    assert judge.fallbacks == 0
    judge.classify(fact("Shanghai", T + timedelta(days=10)), [existing])
    assert judge.fallbacks == 1
    assert judge.last_error is not None

    judge.classify(fact("Oslo", T + timedelta(days=20)), [existing])
    assert judge.fallbacks == 2


def test_fallback_judge_is_configurable():
    store = InMemoryStore()
    existing = seed(store, "Beijing", T)

    class AlwaysUnrelated:
        def classify(self, candidate, candidates):
            return RelationVerdict(relation=Relation.UNRELATED, reason="stub")

    chat = ScriptedChat(error=LLMError("down"))
    verdict = LLMJudge(chat, fallback=AlwaysUnrelated(), max_retries=0).classify(
        fact("Shanghai", T + timedelta(days=10)), [existing]
    )
    assert verdict.relation is Relation.UNRELATED
