"""valid_to: facts that stop being true at a known instant.

Run against both backends through the ``store`` fixture, so the interval
arithmetic is proven identical in memory and in SQL.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from chronomem import (
    CandidateFact,
    InMemoryStore,
    InvariantViolation,
    MemoryStatus,
    MemoryWriter,
    RuleBasedJudge,
    SourceRef,
    as_of,
)
from chronomem.conflict import Relation, RelationVerdict, plan_resolution

T0 = datetime(2023, 6, 1, tzinfo=timezone.utc)


def fact(value: str, *, start: datetime = T0, end: datetime | None = None, predicate: str = "resides in"):
    return CandidateFact(
        subject="user",
        predicate=predicate,
        value=value,
        valid_from=start,
        valid_to=end,
        source=SourceRef(session_id="s1", turn_id=f"t-{value}-{start.isoformat()}"),
    )


# -- model level ---------------------------------------------------------


def test_candidate_rejects_an_inverted_interval():
    with pytest.raises(ValueError, match="must be later than"):
        fact("Beijing", start=T0, end=T0 - timedelta(days=1))


def test_candidate_rejects_a_zero_length_interval():
    with pytest.raises(ValueError, match="must be later than"):
        fact("Beijing", start=T0, end=T0)


# -- write path ----------------------------------------------------------


def test_stated_end_is_stored(store):
    writer = MemoryWriter(store, RuleBasedJudge())
    writer.write(fact("Beijing", start=T0, end=T0 + timedelta(days=180)))

    [memory] = store.all()
    assert memory.valid_to == T0 + timedelta(days=180)
    assert memory.status is MemoryStatus.ACTIVE


def test_expired_fact_is_not_current(store):
    writer = MemoryWriter(store, RuleBasedJudge())
    writer.write(fact("Beijing", start=T0, end=T0 + timedelta(days=180)))

    at_query = T0 + timedelta(days=365)
    assert as_of(store.all(), at=at_query) == []


def test_scheduled_close_does_not_hide_the_fact_it_covered(store):
    """A row closed by a *later* assertion is still the answer for the time it
    was in force. Filtering on status would silently drop the whole history."""
    from chronomem import current

    writer = MemoryWriter(store, RuleBasedJudge())
    writer.write(fact("Shanghai", start=T0))
    writer.write(fact("Berlin", start=T0 + timedelta(days=100), end=T0 + timedelta(days=200)))
    writer.write(fact("Shanghai", start=T0 + timedelta(days=200)))

    mid_stint = T0 + timedelta(days=150)
    [during] = current(store.all(), at=mid_stint)
    assert during.value == "Berlin"
    assert during.is_open() is False, "the stated end is respected"


def test_successor_after_an_expired_fact_leaves_a_gap(store):
    """Contract ended in December, next job started in January: the gap is unknown,
    not filled by guessing."""
    writer = MemoryWriter(store, RuleBasedJudge())
    writer.write(fact("Acme", start=T0, end=T0 + timedelta(days=180), predicate="works at"))
    writer.write(fact("Globex", start=T0 + timedelta(days=210), predicate="works at"))

    gap = T0 + timedelta(days=195)
    assert as_of(store.all(), at=gap) == [], "between jobs, nothing is true"


def test_open_ended_insert_is_bounded_by_the_next_assertion(store):
    """An open-ended claim placed before existing history must not swallow it."""
    writer = MemoryWriter(store, RuleBasedJudge())
    writer.write(fact("Guangzhou", start=T0))
    writer.write(fact("Shanghai", start=T0 + timedelta(days=400)))

    # "I was already in Shenzhen before all that", with no stated end.
    result = writer.write(fact("Shenzhen", start=T0 - timedelta(days=200)))
    assert result.inserted == 1

    [shenzhen] = [m for m in store.all() if m.value == "Shenzhen"]
    assert shenzhen.valid_to == T0, "clamped where the earliest later assertion begins"
    mid = T0 - timedelta(days=100)
    assert [m.value for m in as_of(store.all(), at=mid)] == ["Shenzhen"]
    assert any("bounded" in note for note in result.notes)


def test_restating_with_an_end_closes_the_incumbent(store):
    """'I live in Beijing until December' restated after 'I live in Beijing'
    is new information: the fact now has an ending."""
    writer = MemoryWriter(store, RuleBasedJudge())
    writer.write(fact("Beijing", start=T0))
    writer.write(fact("Beijing", start=T0, end=T0 + timedelta(days=180)))

    [memory] = store.all()
    assert memory.valid_to == T0 + timedelta(days=180)
    assert memory.status is MemoryStatus.SUPERSEDED or memory.is_open() is False


def test_store_rejects_an_inverted_memory():
    """The store is the last line of defence: it never trusts the planner."""
    from chronomem.conflict import InsertMemory, ResolutionPlan
    from chronomem.models import Memory

    store = InMemoryStore()
    memory = Memory(
        slot="user::broken",
        subject="user",
        predicate="broken",
        value="x",
        valid_from=T0,
        valid_to=T0 - timedelta(seconds=1),
        source=SourceRef(session_id="s", turn_id="t"),
    )
    with pytest.raises(InvariantViolation, match="inverted interval"):
        store.apply(ResolutionPlan(actions=[InsertMemory(memory=memory)]))


def test_plan_rejects_a_claim_on_an_occupied_instant():
    """An unrelated assertion cannot simply land on top of an existing one."""
    from chronomem.conflict import ResolutionError

    existing = [_seed_memory(start=T0)]
    with pytest.raises(ResolutionError, match="already occupied"):
        plan_resolution(
            fact("X", start=T0 + timedelta(days=5), end=T0 + timedelta(days=50)),
            existing,
            RelationVerdict(relation=Relation.UNRELATED),
        )


def _seed_memory(*, start: datetime):
    from chronomem.models import Memory

    return Memory(
        slot="user::resides in",
        subject="user",
        predicate="resides in",
        value="Y",
        valid_from=start,
        source=SourceRef(session_id="s", turn_id="t"),
    )


def test_truncated_end_is_reported_in_notes(store):
    writer = MemoryWriter(store, RuleBasedJudge())
    writer.write(fact("Guangzhou", start=T0))
    writer.write(fact("Shanghai", start=T0 + timedelta(days=400)))

    candidate = fact("Shenzhen", start=T0 - timedelta(days=200), end=T0 + timedelta(days=100))
    result = writer.write(candidate)

    [shenzhen] = [m for m in store.all() if m.value == "Shenzhen"]
    assert shenzhen.valid_to == T0, (
        "a stated end past the next assertion must be truncated, not rejected"
    )
    assert any("truncated" in note for note in result.notes)
