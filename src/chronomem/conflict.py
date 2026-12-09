"""Conflict resolution.

Two responsibilities are deliberately split:

* the LLM (or a rule based stand-in) judges *meaning* — duplicate, refinement,
  or contradiction, which is a semantic question humans argue about;
* this module owns *invariants* — ordering, interval closure, exclusivity —
  which are arithmetic and must never depend on model output.

That split is why the same code path works with a mock judge in tests and with
a real extractor in production.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from .models import CandidateFact, Memory, MemoryStatus


class Relation(StrEnum):
    DUPLICATE = "duplicate"
    REFINES = "refines"
    CONTRADICTS = "contradicts"
    UNRELATED = "unrelated"


class RelationVerdict(BaseModel):
    relation: Relation
    target_id: UUID | None = None
    reason: str = ""


class ResolutionError(Exception):
    """The requested plan would violate a temporal invariant."""


class InsertMemory(BaseModel):
    op: Literal["insert"] = "insert"
    memory: Memory


class ConfirmMemory(BaseModel):
    op: Literal["confirm"] = "confirm"
    target_id: UUID
    at: datetime
    confidence: float


class SupersedeMemory(BaseModel):
    op: Literal["supersede"] = "supersede"
    target_id: UUID
    at: datetime


Action = Annotated[
    InsertMemory | ConfirmMemory | SupersedeMemory,
    Field(discriminator="op"),
]


class ResolutionPlan(BaseModel):
    actions: list[Action]
    notes: list[str] = Field(default_factory=list)


def _materialise(
    candidate: CandidateFact,
    *,
    valid_to: datetime | None = None,
    supersedes: UUID | None = None,
) -> Memory:
    return Memory(
        slot=candidate.slot,
        subject=candidate.subject,
        predicate=candidate.predicate,
        value=candidate.value,
        kind=candidate.kind,
        status=MemoryStatus.ACTIVE,
        confidence=candidate.confidence,
        valid_from=candidate.valid_from,
        valid_to=valid_to,
        supersedes=supersedes,
        entities=candidate.entities,
        source=candidate.source,
        # A memory has been "confirmed" for decay purposes since the moment it
        # became true, not since the row happened to be written.
        last_confirmed_at=candidate.valid_from,
    )


def plan_resolution(
    candidate: CandidateFact,
    candidates: list[Memory],
    verdict: RelationVerdict,
) -> ResolutionPlan:
    """Turn a semantic verdict into a set of store mutations.

    Four branches, all of which keep the history intact:

    * ``unrelated`` / nothing comparable  -> plain insert
    * ``duplicate``                      -> bump confidence, no new row
    * ``refines`` / ``contradicts``, newer -> close the old interval, insert new
    * ``refines`` / ``contradicts``, older -> insert as a historical predecessor
    """
    if verdict.relation is Relation.UNRELATED or verdict.target_id is None:
        return ResolutionPlan(actions=[InsertMemory(memory=_materialise(candidate))])

    target = next((m for m in candidates if m.id == verdict.target_id), None)
    if target is None:
        return ResolutionPlan(
            actions=[InsertMemory(memory=_materialise(candidate))],
            notes=[f"verdict named unknown target {verdict.target_id}; inserted instead"],
        )

    if target.slot != candidate.slot:
        raise ResolutionError(
            f"verdict pairs candidate slot {candidate.slot!r} with target slot {target.slot!r}"
        )

    if target.status is not MemoryStatus.ACTIVE:
        return ResolutionPlan(
            actions=[InsertMemory(memory=_materialise(candidate))],
            notes=[f"target {target.id} is {target.status}; treated as unrelated"],
        )

    notes: list[str] = []
    others = [m for m in candidates if m.id != target.id and m.overlaps(target)]
    if others:
        notes.append(
            f"{len(others)} other active memory/ies overlap this slot; "
            "resolved against the best match only"
        )

    if verdict.relation is Relation.DUPLICATE:
        # Re-confirmation: the model says the same thing again. Raise confidence
        # but never let repeated paraphrases push it to certainty.
        new_conf = min(1.0, max(target.confidence, candidate.confidence) + 0.05)
        return ResolutionPlan(
            actions=[
                ConfirmMemory(
                    target_id=target.id,
                    at=candidate.valid_from,
                    confidence=new_conf,
                )
            ],
            notes=notes,
        )

    if candidate.valid_from >= target.valid_from:
        return ResolutionPlan(
            actions=[
                SupersedeMemory(target_id=target.id, at=candidate.valid_from),
                InsertMemory(memory=_materialise(candidate, supersedes=target.id)),
            ],
            notes=notes,
        )

    # Backfill: the new assertion describes an *earlier* state than the incumbent.
    # Closing the incumbent would create an inverted interval, so instead the new
    # fact becomes a predecessor. Its window must end where the *earliest*
    # later-starting assertion begins — not merely at the matched target — or it
    # would straddle several historical windows at once.
    later_starts = [m.valid_from for m in candidates if m.valid_from > candidate.valid_from]
    clamp = min(later_starts) if later_starts else None
    if clamp is None:
        raise ResolutionError("backfill has no later bound; candidate is not a predecessor")

    covering = [m for m in candidates if m.covers(candidate.valid_from)]
    if covering:
        raise ResolutionError(
            f"backfill instant {candidate.valid_from.isoformat()} is already occupied by "
            f"{covering[0].id}; a contradiction at that instant needs explicit resolution"
        )

    predecessor = _materialise(candidate, valid_to=clamp)
    notes.append(
        f"backfill: {predecessor.value!r} bounded at {clamp.isoformat()} "
        f"by the earliest later assertion"
    )
    return ResolutionPlan(
        actions=[InsertMemory(memory=predecessor)],
        notes=notes,
    )
