"""Deterministic scenarios for the knowledge-update evaluation.

Each ``Change`` carries two times, and the distinction is the whole point of
the benchmark: ``at`` is when the fact became true, ``stated_at`` is when the
user actually said it. Real conversations drift apart on these two, and that
gap is what a temporal store has to handle.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from ..slots import slot_key


def _t(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Change:
    subject: str
    predicate: str
    value: str
    at: datetime
    stated_at: datetime | None = None
    until: datetime | None = None

    @property
    def slot(self) -> str:
        return slot_key(self.subject, self.predicate)

    @property
    def ingestion_time(self) -> datetime:
        return self.stated_at or self.at

    def holds_at(self, at: datetime) -> bool:
        return self.at <= at and (self.until is None or at < self.until)


@dataclass(frozen=True)
class Query:
    subject: str
    predicate: str
    at: datetime
    expected: str | None
    label: str = ""

    @property
    def slot(self) -> str:
        return slot_key(self.subject, self.predicate)


@dataclass(frozen=True)
class Scenario:
    name: str
    changes: list[Change]
    queries: list[Query]

    def ordered_changes(self) -> list[Change]:
        """Conversations arrive in the order they were spoken, not in validity order."""
        return sorted(self.changes, key=lambda c: (c.ingestion_time, c.at))


def scenarios() -> list[Scenario]:
    return [
        _ordered_updates(),
        _late_correction(),
        _restatement(),
        _interleaved_attributes(),
        _expired_facts(),
        _bounded_then_replaced(),
    ]


def _expired_facts() -> Scenario:
    """A fact with a stated end and nothing replacing it.

    "I'm in Beijing until December" is not vague; it is a fact whose truth stops
    at a known instant. A store with no column for that can only answer Beijing
    forever, which is wrong rather than merely imprecise.
    """
    return Scenario(
        name="expired_fact",
        changes=[
            Change("user", "residence", "Beijing", _t(2023, 6, 1), until=_t(2023, 12, 1)),
        ],
        queries=[
            Query("user", "residence", _t(2023, 8, 1), "Beijing", "still there"),
            Query("user", "residence", _t(2024, 3, 1), None, "expired, nothing replaced it"),
        ],
    )


def _bounded_then_replaced() -> Scenario:
    """A bounded fact, a gap, then a new fact: two places are genuinely unknown."""
    return Scenario(
        name="bounded_then_replaced",
        changes=[
            Change("user", "employer", "Acme", _t(2023, 1, 1), until=_t(2023, 12, 1)),
            Change("user", "employer", "Globex", _t(2024, 1, 1)),
        ],
        queries=[
            Query("user", "employer", _t(2023, 6, 1), "Acme", "during the contract"),
            Query("user", "employer", _t(2023, 12, 15), None, "between jobs"),
            Query("user", "employer", _t(2024, 3, 1), "Globex", "current"),
        ],
    )


def _ordered_updates() -> Scenario:
    """Every change arrives in chronological order — the easy case."""
    return Scenario(
        name="ordered_updates",
        changes=[
            Change("user", "residence", "Guangzhou", _t(2023, 1, 1)),
            Change("user", "residence", "Beijing", _t(2023, 6, 1)),
            Change("user", "residence", "Shanghai", _t(2024, 1, 5)),
        ],
        queries=[
            Query("user", "residence", _t(2023, 3, 1), "Guangzhou", "as of 2023-03"),
            Query("user", "residence", _t(2023, 8, 1), "Beijing", "as of 2023-08"),
            Query("user", "residence", _t(2024, 3, 1), "Shanghai", "current"),
            Query("user", "residence", _t(2022, 12, 1), None, "before any assertion"),
        ],
    )


def _late_correction() -> Scenario:
    """A fact supplied *after* later facts, but valid *before* them.

    This is where a store without temporal reasoning breaks: the newest thing
    written is not the newest thing true.
    """
    return Scenario(
        name="late_correction",
        changes=[
            Change("user", "residence", "Guangzhou", _t(2023, 1, 1)),
            Change("user", "residence", "Beijing", _t(2023, 6, 1)),
            Change("user", "residence", "Shanghai", _t(2024, 1, 5)),
            # "I forgot to mention I was in Shenzhen before that"
            Change("user", "residence", "Shenzhen", _t(2022, 6, 1), stated_at=_t(2024, 2, 1)),
        ],
        queries=[
            Query("user", "residence", _t(2022, 9, 1), "Shenzhen", "as of 2022-09"),
            Query("user", "residence", _t(2023, 3, 1), "Guangzhou", "as of 2023-03"),
            Query("user", "residence", _t(2023, 8, 1), "Beijing", "as of 2023-08"),
            Query("user", "residence", _t(2024, 3, 1), "Shanghai", "current"),
        ],
    )


def _restatement() -> Scenario:
    """The same value said twice must not become two competing facts."""
    return Scenario(
        name="restatement",
        changes=[
            Change("user", "residence", "Beijing", _t(2023, 6, 1)),
            Change("user", "employer", "Acme", _t(2023, 7, 1)),
            Change("user", "residence", "Beijing", _t(2023, 9, 1), stated_at=_t(2023, 9, 1)),
            Change("user", "employer", "Globex", _t(2024, 2, 1)),
        ],
        queries=[
            Query("user", "residence", _t(2023, 12, 1), "Beijing", "current residence"),
            Query("user", "employer", _t(2023, 8, 1), "Acme", "as of 2023-08"),
            Query("user", "employer", _t(2024, 3, 1), "Globex", "current employer"),
        ],
    )


def _interleaved_attributes() -> Scenario:
    """Two attributes changing at once must not contaminate each other."""
    return Scenario(
        name="interleaved_attributes",
        changes=[
            Change("user", "residence", "Guangzhou", _t(2023, 1, 1)),
            Change("user", "employer", "Acme", _t(2023, 2, 1)),
            Change("user", "residence", "Beijing", _t(2023, 6, 1)),
            Change("user", "employer", "Globex", _t(2023, 8, 1)),
            Change("user", "residence", "Shanghai", _t(2024, 1, 5)),
        ],
        queries=[
            Query("user", "residence", _t(2023, 4, 1), "Guangzhou", "residence 2023-04"),
            Query("user", "employer", _t(2023, 4, 1), "Acme", "employer 2023-04"),
            Query("user", "employer", _t(2024, 3, 1), "Globex", "employer current"),
            Query("user", "residence", _t(2024, 3, 1), "Shanghai", "residence current"),
            Query("user", "employer", _t(2022, 1, 1), None, "employer before any assertion"),
        ],
    )
