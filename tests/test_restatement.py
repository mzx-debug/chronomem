"""Tests for the restatement fast path.

Restating a fact is what users do most: "still in Shanghai", "yes, Berlin", "I
already told you". Each used to cost a judge call to conclude that nothing
changed. The fast path must save that call **without** changing what the store
does, including the case where the restatement carries a new end date.

Assertions are on the judge's call count rather than on exceptions: the point is
*when* the model is consulted, not what it says.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest

from chronomem import InMemoryStore, MemoryWriter
from chronomem.conflict import ResolutionError
from chronomem.judge import LLMJudge
from chronomem.models import CandidateFact, MemoryStatus, SourceRef

T = datetime(2023, 6, 1, tzinfo=timezone.utc)


class RecordingChat:
    """Answers with whatever the current test asks for, and counts calls."""

    def __init__(self) -> None:
        self.calls = 0
        self.answer: dict | None = None

    def complete(self, *, system, user, json_mode=None):
        self.calls += 1
        return json.dumps(self.answer or {"relation": "unrelated", "target_id": None})


def candidate(value: str, *, at: datetime = T, end: datetime | None = None) -> CandidateFact:
    return CandidateFact(
        subject="user",
        predicate="residence",
        value=value,
        valid_from=at,
        valid_to=end,
        confidence=0.9,
        source=SourceRef(session_id="s", turn_id=f"t{at.isoformat()}"),
    )


@pytest.fixture()
def rig():
    store = InMemoryStore()
    chat = RecordingChat()
    writer = MemoryWriter(store, LLMJudge(chat))
    return writer, store, chat


def contradicting(chat: RecordingChat, target_id: UUID) -> None:
    chat.answer = {"relation": "contradicts", "target_id": str(target_id), "reason": "test"}


def test_exact_restatement_never_calls_the_model(rig):
    writer, _store, chat = rig
    writer.write(candidate("Shanghai", at=T))  # empty slot: nothing to judge

    writer.write(candidate("Shanghai", at=T + timedelta(days=10)))

    assert chat.calls == 0, "an exact restatement must not cost a judge call"
    assert writer.skipped_judge_calls == 1


def test_restatement_case_and_spacing_are_not_a_difference(rig):
    writer, store, _chat = rig
    writer.write(candidate("New York", at=T))
    result = writer.write(candidate("  new   york ", at=T + timedelta(days=1)))

    assert writer.skipped_judge_calls == 1
    assert result.inserted == 0
    [memory] = store.all()
    assert memory.value == "New York", "a restatement must not rewrite the stored value"


def test_restatement_raises_confidence_without_adding_rows(rig):
    writer, store, _chat = rig
    writer.write(candidate("Shanghai", at=T))
    result = writer.write(candidate("Shanghai", at=T + timedelta(days=1)))

    assert result.inserted == 0
    [memory] = store.all()
    assert memory.confidence > 0.9
    assert memory.confidence < 1.0, "repetition must not manufacture certainty"


def test_restatement_with_a_new_end_date_still_supersedes(rig):
    writer, store, _chat = rig
    writer.write(candidate("Berlin", at=T))
    result = writer.write(
        candidate("Berlin", at=T + timedelta(days=1), end=T + timedelta(days=30))
    )

    assert result.superseded == 1, "an end date is new information, not a restatement"
    [memory] = store.all()
    assert memory.status is MemoryStatus.SUPERSEDED
    assert memory.valid_to == T + timedelta(days=30)


def test_a_different_value_is_still_judged(rig):
    writer, store, chat = rig
    writer.write(candidate("Guangzhou", at=T))

    contradicting(chat, store.all()[0].id)
    writer.write(candidate("Beijing", at=T + timedelta(days=30)))

    assert chat.calls == 1, "a new value in the same slot is a real conflict"
    assert writer.skipped_judge_calls == 0, "nothing was a restatement here"


def test_reasserting_an_expired_value_is_still_judged(rig):
    """Coming back to an old value after a gap is a conflict, not a repeat."""
    writer, store, chat = rig
    writer.write(candidate("Guangzhou", at=T))

    contradicting(chat, store.all()[0].id)
    writer.write(candidate("Beijing", at=T + timedelta(days=30)))

    contradicting(chat, [m for m in store.all() if m.value == "Beijing"][0].id)
    with pytest.raises(ResolutionError):
        writer.write(candidate("Guangzhou", at=T + timedelta(days=10)))

    assert chat.calls == 2, "the judge saw the conflict; the fast path did not"
