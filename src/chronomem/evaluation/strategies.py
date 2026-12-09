"""Baselines and the temporal store, behind one interface.

Each strategy answers from what it can actually represent. An append-only store
has no intervals, so its only ordering signal is ingestion order, and that is
what it answers with. Treating that as a handicap would be dishonest — it is
precisely the difference being measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from ..conflict import Relation
from ..judge import RuleBasedJudge
from ..models import CandidateFact, SourceRef
from ..retrieval import as_of
from ..store import InMemoryStore
from ..writer import MemoryWriter
from .scenarios import Change, Query


@dataclass(frozen=True)
class ContextItem:
    slot: str
    value: str
    valid_from: datetime
    valid_to: datetime | None

    def covers(self, at: datetime) -> bool:
        return self.valid_from <= at and (self.valid_to is None or at < self.valid_to)


class Strategy(Protocol):
    name: str

    def ingest(self, change: Change) -> None:
        ...

    def context(self, query: Query) -> list[ContextItem]:
        ...

    def answer(self, query: Query) -> str | None:
        ...


class _RowStore:
    """Shared plumbing for the interval-free baselines."""

    name = "override-me"

    def __init__(self) -> None:
        self.rows: list[ContextItem] = []

    def ingest(self, change: Change) -> None:
        # No intervals: a stated fact is simply "current" as far as this store knows.
        self.rows.append(ContextItem(change.slot, change.value, change.at, None))

    def _for_slot(self, query: Query) -> list[ContextItem]:
        return [row for row in self.rows if row.slot == query.slot]


class AppendOnly(_RowStore):
    """Everything ever said is kept; the newest write wins.

    This is the shape of most "add a memory, retrieve by relevance" systems.
    """

    name = "append-only"

    def context(self, query: Query) -> list[ContextItem]:
        return self._for_slot(query)

    def answer(self, query: Query) -> str | None:
        rows = self._for_slot(query)
        # Ingestion order *is* the ordering: the most recently written row wins,
        # regardless of when it was true.
        return rows[-1].value if rows else None


class AppendOnlyTimestamped(AppendOnly):
    """Same rows, but the reader consults ``valid_from``.

    This is the fair strong baseline: it keeps the timestamps the user actually
    stated and picks the latest one that predates the query. If a store can get
    history right with bare timestamps, the temporal store has to justify itself
    on something other than accuracy.
    """

    name = "append-only+time"

    def answer(self, query: Query) -> str | None:
        eligible = [row for row in self._for_slot(query) if row.valid_from <= query.at]
        if not eligible:
            return None
        return max(eligible, key=lambda row: row.valid_from).value


class AppendOnlyBounded(_RowStore):
    """Keeps a stated end date, but still never invalidates anything.

    The strong baseline for the ``valid_to`` work: if this one matches the
    temporal store, the store's advantage is not the column but the fact that
    ends get *inferred* from supersession rather than only accepted when stated.
    """

    name = "append-only+end"

    def ingest(self, change: Change) -> None:
        self.rows.append(ContextItem(change.slot, change.value, change.at, change.until))

    def context(self, query: Query) -> list[ContextItem]:
        return self._for_slot(query)

    def answer(self, query: Query) -> str | None:
        hits = [row for row in self._for_slot(query) if row.covers(query.at)]
        if not hits:
            return None
        return max(hits, key=lambda row: row.valid_from).value


class RecencyWindow(_RowStore):
    """Keeps the last k writes overall. Cheap context, no history."""

    def __init__(self, k: int = 3) -> None:
        super().__init__()
        self.k = k
        self.name = f"recency-{k}"

    def ingest(self, change: Change) -> None:
        super().ingest(change)
        self.rows = self.rows[-self.k :]

    def context(self, query: Query) -> list[ContextItem]:
        return self._for_slot(query)

    def answer(self, query: Query) -> str | None:
        rows = self._for_slot(query)
        return rows[-1].value if rows else None


class TemporalStore:
    """chronomem: intervals, supersede, and backfill all switched on."""

    name = "chronomem"

    def __init__(self) -> None:
        self.store = InMemoryStore()
        self.writer = MemoryWriter(self.store, RuleBasedJudge())
        self.writes = 0

    def ingest(self, change: Change) -> None:
        self.writes += 1
        self.writer.write(
            CandidateFact(
                subject=change.subject,
                predicate=change.predicate,
                value=change.value,
                valid_from=change.at,
                valid_to=change.until,
                confidence=0.9,
                source=SourceRef(session_id="eval", turn_id=f"t{self.writes}"),
            )
        )

    def context(self, query: Query) -> list[ContextItem]:
        live = as_of(self.store.all(), at=query.at)
        return [
            ContextItem(m.slot, m.value, m.valid_from, m.valid_to)
            for m in live
            if m.slot == query.slot
        ]

    def answer(self, query: Query) -> str | None:
        live = self.context(query)
        if not live:
            return None
        # Exactly one row can cover an instant; take it.
        return max(live, key=lambda item: item.valid_from).value

    def rows_stored(self) -> int:
        return len(self.store.all())
