"""Storage contract.

The in-memory implementation exists so the temporal invariants can be tested
without Postgres. ``schema.sql`` mirrors exactly the same invariants as database
constraints, so a bug that passes here should also be impossible there.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol
from uuid import UUID

from .conflict import (
    ConfirmMemory,
    InsertMemory,
    ResolutionPlan,
    ResolutionError,
    SupersedeMemory,
)
from .models import Memory, MemoryStatus, utcnow


class InvariantViolation(ResolutionError):
    """Two active assertions claim the same slot and the same instant."""


class MemoryStore(Protocol):
    def find_candidates(self, slot: str, limit: int = 5) -> list[Memory]:
        ...

    def get(self, memory_id: UUID) -> Memory | None:
        ...

    def all(self) -> list[Memory]:
        ...

    def apply(self, plan: ResolutionPlan) -> None:
        ...


class InMemoryStore:
    def __init__(self) -> None:
        self._items: dict[UUID, Memory] = {}

    def get(self, memory_id: UUID) -> Memory | None:
        return self._items.get(memory_id)

    def all(self) -> list[Memory]:
        return list(self._items.values())

    def reset(self) -> None:
        """Drop all rows. Test/dev helper, mirroring PgStore.reset()."""
        self._items.clear()

    def find_candidates(self, slot: str, limit: int = 5) -> list[Memory]:
        same_slot = [m for m in self._items.values() if m.slot == slot]
        same_slot.sort(key=lambda m: m.valid_from, reverse=True)
        return same_slot[:limit]

    # -- mutations -------------------------------------------------------

    def apply(self, plan: ResolutionPlan) -> None:
        # Validate on a shadow copy first, then commit in place. Mutating in
        # place keeps object identity stable for callers that hold a reference.
        working = {m.id: m.model_copy(deep=True) for m in self._items.values()}

        for action in plan.actions:
            if isinstance(action, InsertMemory):
                self._insert(working, action.memory)
            elif isinstance(action, SupersedeMemory):
                self._supersede(working, action.target_id, action.at)
            elif isinstance(action, ConfirmMemory):
                self._confirm(working, action.target_id, action.at, action.confidence)
            else:  # pragma: no cover - exhaustive by construction
                raise ResolutionError(f"unknown action {action!r}")

        for memory_id, memory in working.items():
            live = self._items.get(memory_id)
            if live is None:
                self._items[memory_id] = memory
            else:
                live.__dict__.update(memory.__dict__)

    def _insert(self, index: dict[UUID, Memory], memory: Memory) -> None:
        if memory.valid_to is not None and memory.valid_to <= memory.valid_from:
            # An inverted interval would make the GIST exclusion constraint
            # meaningless: it could never overlap anything.
            raise InvariantViolation(
                f"inverted interval for slot {memory.slot!r}: "
                f"{memory.valid_from.isoformat()}..{_fmt(memory.valid_to)}"
            )
        for existing in index.values():
            if existing.slot != memory.slot:
                continue
            if existing.overlaps(memory):
                raise InvariantViolation(
                    f"overlapping assertion for slot {memory.slot!r}: "
                    f"{existing.valid_from.isoformat()}..{_fmt(existing.valid_to)} "
                    f"vs {memory.valid_from.isoformat()}..{_fmt(memory.valid_to)}"
                )
        index[memory.id] = memory.model_copy(deep=True)

    def _supersede(self, index: dict[UUID, Memory], target_id: UUID, at: datetime) -> None:
        target = index.get(target_id)
        if target is None:
            raise ResolutionError(f"cannot supersede unknown memory {target_id}")
        if target.status is not MemoryStatus.ACTIVE:
            raise ResolutionError(f"cannot supersede {target.status} memory {target_id}")
        if at < target.valid_from:
            raise InvariantViolation(
                f"supersede instant {at.isoformat()} precedes "
                f"valid_from {target.valid_from.isoformat()}"
            )
        # Never extend a window: a fact can only stop being true earlier, never later.
        target.valid_to = at if target.valid_to is None else min(at, target.valid_to)
        target.status = MemoryStatus.SUPERSEDED

    def _confirm(
        self, index: dict[UUID, Memory], target_id: UUID, at: datetime, confidence: float
    ) -> None:
        target = index.get(target_id)
        if target is None:
            raise ResolutionError(f"cannot confirm unknown memory {target_id}")
        target.confidence = confidence
        target.last_confirmed_at = max(target.last_confirmed_at, at)


def _fmt(ts: datetime | None) -> str:
    return ts.isoformat() if ts else "open"


def archive_stale(
    memories: list[Memory],
    *,
    now: datetime | None = None,
    min_confidence: float = 0.4,
    max_idle_days: int = 180,
) -> list[UUID]:
    """Forgetting policy: which memories should stop competing for context.

    Only *open* low-confidence memories that have not been re-confirmed for a
    long time are archived. Closed intervals are untouched — they are history,
    not noise, and as-of queries still depend on them.
    """
    now = now or utcnow()
    doomed: list[UUID] = []
    for memory in memories:
        if not memory.is_open() or memory.status is not MemoryStatus.ACTIVE:
            continue
        idle_days = (now - memory.last_confirmed_at).days
        if memory.confidence < min_confidence and idle_days > max_idle_days:
            doomed.append(memory.id)
    return doomed
