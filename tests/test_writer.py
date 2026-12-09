"""Contract tests for the write path, run against BOTH stores.

Every assertion here holds for the in-memory backend and the Postgres backend
alike; a divergence is a test failure, not a surprise in production.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from chronomem import (
    CandidateFact,
    InvariantViolation,
    Memory,
    MemoryStatus,
    MemoryWriter,
    RuleBasedJudge,
    SourceRef,
    as_of,
    current,
    utcnow,
)
from chronomem.conflict import InsertMemory, ResolutionPlan
from chronomem.retrieval import timeline
from chronomem.slots import slot_key
from chronomem.store import archive_stale

T = datetime(2023, 1, 1, tzinfo=timezone.utc)


def fact(value: str, at: datetime, *, predicate: str = "lives in", subject: str = "user"):
    return CandidateFact(
        subject=subject,
        predicate=predicate,
        value=value,
        valid_from=at,
        source=SourceRef(session_id="s1", turn_id=f"t-{at.isoformat()}"),
    )


def test_slot_normalisation_folds_synonyms():
    assert slot_key("User", "lives_in") == slot_key("the user", "residence")
    assert slot_key("User", "employer") != slot_key("User", "residence")


def test_first_assertion_inserts_open_interval(writer: MemoryWriter):
    writer.write(fact("Beijing", T))
    [memory] = writer.store.all()
    assert memory.valid_to is None
    assert memory.status is MemoryStatus.ACTIVE


def test_repeated_assertion_confirms_instead_of_duplicating(writer: MemoryWriter):
    writer.write(fact("Beijing", T))
    first_id = writer.store.all()[0].id

    writer.write(fact("Beijing", T + timedelta(days=3)))
    assert len(writer.store.all()) == 1, "a restatement must not create a second row"

    memory = writer.store.get(first_id)
    assert memory is not None
    assert memory.confidence > 0.7
    assert memory.last_confirmed_at == T + timedelta(days=3)


def test_newer_assertion_supersedes_and_closes_the_old_window(writer: MemoryWriter):
    writer.write(fact("Beijing", T))
    beijing_id = writer.store.all()[0].id

    t_move = T + timedelta(days=100)
    result = writer.write(fact("Shanghai", t_move))

    assert result.superseded == 1 and result.inserted == 1

    beijing = writer.store.get(beijing_id)
    assert beijing is not None
    assert beijing.valid_to == t_move
    assert beijing.status is MemoryStatus.SUPERSEDED

    shanghai = next(m for m in writer.store.all() if m.value == "Shanghai")
    assert shanghai.supersedes == beijing_id

    [live] = current(writer.store.all())
    assert live.value == "Shanghai"


def test_backfill_clamps_to_earliest_later_assertion(writer: MemoryWriter):
    writer.write(fact("Beijing", T + timedelta(days=30)))
    writer.write(fact("Shanghai", T + timedelta(days=90)))

    writer.write(fact("Guangzhou", T))  # "before that I lived in Guangzhou"

    stories = timeline(writer.store.all(), "user::residence")
    assert [m.value for m in stories] == ["Guangzhou", "Beijing", "Shanghai"]

    guangzhou = stories[0]
    assert guangzhou.valid_from == T
    assert guangzhou.valid_to == T + timedelta(days=30), "clamped by Beijing, not by Shanghai"
    assert guangzhou.status is MemoryStatus.ACTIVE


def test_time_travel_returns_the_then_true_fact(writer: MemoryWriter):
    writer.write(fact("Guangzhou", T))
    writer.write(fact("Beijing", T + timedelta(days=30)))
    writer.write(fact("Shanghai", T + timedelta(days=90)))

    everything = writer.store.all()
    [in_march] = as_of(everything, T + timedelta(days=45))
    assert in_march.value == "Beijing"

    [now] = current(everything, at=T + timedelta(days=200))
    assert now.value == "Shanghai"


def test_overlapping_active_windows_are_rejected(writer: MemoryWriter):
    writer.write(fact("Beijing", T))

    overlapping = Memory(
        slot="user::residence",
        subject="user",
        predicate="lives in",
        value="Shanghai",
        confidence=0.8,
        valid_from=T + timedelta(days=1),
        valid_to=None,
        source=SourceRef(session_id="s2", turn_id="t1"),
    )
    with pytest.raises(InvariantViolation):
        writer.store.apply(ResolutionPlan(actions=[InsertMemory(memory=overlapping)]))


def test_rejected_plan_leaves_no_partial_state(writer: MemoryWriter):
    writer.write(fact("Beijing", T))
    before = {m.id for m in writer.store.all()}

    bad = Memory(
        slot="user::residence",
        subject="user",
        predicate="lives in",
        value="Shanghai",
        confidence=0.8,
        valid_from=T,
        source=SourceRef(session_id="s2", turn_id="t1"),
    )
    with pytest.raises(InvariantViolation):
        writer.store.apply(ResolutionPlan(actions=[InsertMemory(memory=bad)]))

    assert {m.id for m in writer.store.all()} == before, "a failed plan must not mutate state"


def test_forgetting_only_touches_low_confidence_idle_open_memories():
    stale = Memory(
        slot="user::preference",
        subject="user",
        predicate="prefers",
        value="Vim",
        confidence=0.2,
        valid_from=T,
        last_confirmed_at=utcnow() - timedelta(days=400),
        source=SourceRef(session_id="s1", turn_id="t1"),
    )
    assert archive_stale([stale], max_idle_days=180, min_confidence=0.4) == [stale.id]

    confident = stale.model_copy(deep=True)
    confident.confidence = 0.9
    assert archive_stale([confident], max_idle_days=180) == []

    closed = stale.model_copy(deep=True)
    closed.valid_to = T + timedelta(days=1)
    closed.status = MemoryStatus.SUPERSEDED
    assert archive_stale([closed], max_idle_days=180) == [], "history must never be archived"
