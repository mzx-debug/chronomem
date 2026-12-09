"""Temporal retrieval.

The whole point of the validity model is visible here: retrieval has a *clock*.
Ask "where do I live?" and you get the currently valid answer. Ask "where did I
live in 2023?" and you get the closed interval that covered 2023. mem0's
append-only design cannot express the second question at all.
"""

from __future__ import annotations

from datetime import datetime

from .models import Memory, MemoryStatus, utcnow


def current(memories: list[Memory], *, at: datetime | None = None) -> list[Memory]:
    """Assertions valid at ``at`` (default: now).

    Membership depends on the *interval*, not on the record's status. A row
    scheduled to be closed by a later assertion still answers questions about
    the time it was in force; filtering on ``ACTIVE`` would make "where was I in
    March" return nothing merely because April had already been recorded.
    """
    at = at or utcnow()
    return [m for m in memories if m.status is not MemoryStatus.ARCHIVED and m.covers(at)]


def as_of(memories: list[Memory], at: datetime) -> list[Memory]:
    """Everything that was believed true at ``at``, including since-superseded facts."""
    return [m for m in memories if m.covers(at)]


def timeline(memories: list[Memory], slot: str) -> list[Memory]:
    """Full history for one slot, oldest first — the audit view."""
    items = [m for m in memories if m.slot == slot]
    items.sort(key=lambda m: m.valid_from)
    return items
