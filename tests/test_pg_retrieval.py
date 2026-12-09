"""Postgres-only read paths.

These exercise the SQL side (``current_memory`` view and ``memory_as_of``
function) rather than the in-Python retrieval helpers, so a regression in the
schema surfaces here.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

from chronomem import CandidateFact, MemoryWriter, RuleBasedJudge, SourceRef
from chronomem.pg_store import PgStore

T = datetime(2024, 1, 1, tzinfo=timezone.utc)


@pytest.fixture()
def pg() -> PgStore:
    dsn = os.getenv("CHRONOMEM_TEST_DSN")
    if not dsn:
        pytest.skip("CHRONOMEM_TEST_DSN not set; skipping Postgres read tests")
    store = PgStore(dsn)
    store.reset()
    return store


def fact(value: str, at: datetime, *, predicate: str = "lives in"):
    return CandidateFact(
        subject="user",
        predicate=predicate,
        value=value,
        valid_from=at,
        source=SourceRef(session_id="s1", turn_id=f"t-{at.isoformat()}"),
    )


def _seed(writer: MemoryWriter) -> None:
    writer.write(fact("Guangzhou", T))
    writer.write(fact("Beijing", T + timedelta(days=60)))
    writer.write(fact("Shanghai", T + timedelta(days=180)))


def test_current_view_matches_python_retrieval(pg: PgStore):
    writer = MemoryWriter(pg, RuleBasedJudge())
    _seed(writer)

    rows = pg.current()
    assert [m.value for m in rows] == ["Shanghai"]


def test_as_of_function_reaches_into_closed_intervals(pg: PgStore):
    writer = MemoryWriter(pg, RuleBasedJudge())
    _seed(writer)

    in_february = pg.as_of(T + timedelta(days=90))
    assert [m.value for m in in_february] == ["Beijing"]

    before_anything = pg.as_of(T - timedelta(days=1))
    assert before_anything == []


def test_open_interval_has_infinite_upper_bound(pg: PgStore):
    writer = MemoryWriter(pg, RuleBasedJudge())
    _seed(writer)

    far_future = pg.as_of(T + timedelta(days=3650))
    assert [m.value for m in far_future] == ["Shanghai"], (
        "NULL valid_to must behave as infinity, not as 'unknown'"
    )
