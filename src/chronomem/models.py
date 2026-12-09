"""Core types.

The central design decision: a memory is not a free-floating string, it is a
*Interval* over wall-clock time. Every stored fact occupies the half-open
window ``[valid_from, valid_to)`` inside a *slot*.

``valid_to is None`` means "still believed to be true". A non-null ``valid_to``
means the fact was true until that instant and has since been replaced,
retracted, or re-scoped. Nothing is ever deleted, so historical questions
("where did I live in 2023?") stay answerable.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MemoryKind(StrEnum):
    FACT = "fact"
    PREFERENCE = "preference"
    DECISION = "decision"
    EVENT = "event"


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    RETRACTED = "retracted"
    ARCHIVED = "archived"


class SourceRef(BaseModel):
    """Provenance. Every memory must be traceable back to a conversation turn."""

    session_id: str
    turn_id: str
    quote: str | None = None


class CandidateFact(BaseModel):
    """What the extractor proposes, before any conflict resolution happens."""

    subject: str
    predicate: str
    value: str
    kind: MemoryKind = MemoryKind.FACT
    valid_from: datetime = Field(default_factory=utcnow)
    valid_to: datetime | None = None
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    entities: list[str] = Field(default_factory=list)
    source: SourceRef

    @model_validator(mode="after")
    def _check_interval(self) -> "CandidateFact":
        # A candidate that ends before it starts is arithmetic nonsense; catching
        # it here keeps the invariant out of the conflict planner's branches.
        if self.valid_to is not None and self.valid_to <= self.valid_from:
            raise ValueError(
                f"valid_to ({self.valid_to.isoformat()}) must be later than "
                f"valid_from ({self.valid_from.isoformat()})"
            )
        return self

    @property
    def slot(self) -> str:
        from .slots import slot_key

        return slot_key(self.subject, self.predicate)

    @property
    def is_bounded(self) -> bool:
        return self.valid_to is not None

    @property
    def content(self) -> str:
        return f"{self.subject} {self.predicate} {self.value}"


class Memory(BaseModel):
    """A stored, time-bounded assertion."""

    id: UUID = Field(default_factory=uuid4)
    slot: str
    subject: str
    predicate: str
    value: str
    kind: MemoryKind = MemoryKind.FACT
    status: MemoryStatus = MemoryStatus.ACTIVE
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    valid_from: datetime
    valid_to: datetime | None = None
    supersedes: UUID | None = None
    entities: list[str] = Field(default_factory=list)
    source: SourceRef
    created_at: datetime = Field(default_factory=utcnow)
    last_confirmed_at: datetime = Field(default_factory=utcnow)

    def is_open(self) -> bool:
        return self.valid_to is None

    def covers(self, at: datetime) -> bool:
        """Half-open interval membership: ``valid_from <= at < valid_to``."""
        if at < self.valid_from:
            return False
        return self.valid_to is None or at < self.valid_to

    def overlaps(self, other: Memory) -> bool:
        if self.slot != other.slot:
            return False
        end_a = self.valid_to
        end_b = other.valid_to
        if end_a is not None and end_a <= other.valid_from:
            return False
        if end_b is not None and end_b <= self.valid_from:
            return False
        return True
