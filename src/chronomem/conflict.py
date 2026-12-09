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


_USE_CANDIDATE_END: object = object()


def _planned_end(
    candidate: CandidateFact,
    others: list[Memory],
    notes: list[str],
) -> datetime | None:
    """The end of the new assertion's window, bounded by the next claim.

    A stated or implied end can only shorten the window. Anything else would
    overlap the following assertion and violate the exclusivity invariant, so
    the plan would be rejected by the store instead of applied.
    """
    later = [m.valid_from for m in others if m.valid_from > candidate.valid_from]
    if not later:
        return candidate.valid_to

    next_start = min(later)
    if candidate.valid_to is None:
        notes.append(
            f"next assertion starts {next_start.isoformat()}; "
            "new window bounded there rather than left open"
        )
        return next_start
    if candidate.valid_to > next_start:
        notes.append(
            f"stated end {candidate.valid_to.isoformat()} truncated to "
            f"{next_start.isoformat()} by the next assertion"
        )
        return next_start
    return candidate.valid_to


def _insert_unrelated(candidate: CandidateFact, candidates: list[Memory]) -> ResolutionPlan:
    notes: list[str] = []
    end = _planned_end(candidate, candidates, notes)

    if end is not None and end <= candidate.valid_from:
        raise ResolutionError(
            f"assertion for {candidate.slot!r} would be empty: "
            f"{candidate.valid_from.isoformat()}..{end.isoformat()}"
        )

    covering = [m for m in candidates if m.covers(candidate.valid_from)]
    if covering:
        raise ResolutionError(
            f"instant {candidate.valid_from.isoformat()} is already occupied by "
            f"{covering[0].id}; an unrelated assertion cannot share it"
        )

    return ResolutionPlan(
        actions=[InsertMemory(memory=_materialise(candidate, valid_to=end))],
        notes=notes,
    )


def _materialise(
    candidate: CandidateFact,
    *,
    valid_to: object = _USE_CANDIDATE_END,
    supersedes: UUID | None = None,
) -> Memory:
    end = candidate.valid_to if valid_to is _USE_CANDIDATE_END else valid_to
    return Memory(
        slot=candidate.slot,
        subject=candidate.subject,
        predicate=candidate.predicate,
        value=candidate.value,
        kind=candidate.kind,
        status=MemoryStatus.ACTIVE,
        confidence=candidate.confidence,
        valid_from=candidate.valid_from,
        valid_to=end,  # type: ignore[arg-type]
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
        return _insert_unrelated(candidate, candidates)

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
        # A closed row can still be the historical predecessor, but it cannot be
        # superseded again. Route through the plain-insert path so the new claim
        # is clamped and checked like any other, instead of bypassing the guards.
        plan = _insert_unrelated(candidate, candidates)
        return plan.model_copy(
            update={
                "notes": plan.notes
                + [f"target {target.id} is {target.status}; resolved as a new assertion"]
            }
        )

    notes: list[str] = []
    others = [m for m in candidates if m.id != target.id and m.overlaps(target)]
    if others:
        notes.append(
            f"{len(others)} other active memory/ies overlap this slot; "
            "resolved against the best match only"
        )

    if verdict.relation is Relation.DUPLICATE:
        # A restatement that also states an end date is new information: the
        # fact stops being true then. Confirming alone would leave it open.
        if candidate.is_bounded and candidate.valid_to > target.valid_from:  # type: ignore[operator]
            return ResolutionPlan(
                actions=[SupersedeMemory(target_id=target.id, at=candidate.valid_to)],  # type: ignore[arg-type]
                notes=notes
                + [
                    f"restated with an end date; {target.value!r} closes at "
                    f"{candidate.valid_to.isoformat()}"  # type: ignore[union-attr]
                ],
            )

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
        others = [m for m in candidates if m.id != target.id]
        end = _planned_end(candidate, others, notes)
        if end is not None and end <= candidate.valid_from:
            raise ResolutionError(
                f"assertion for {candidate.slot!r} would be empty: "
                f"{candidate.valid_from.isoformat()}..{end.isoformat()}"
            )
        return ResolutionPlan(
            actions=[
                SupersedeMemory(target_id=target.id, at=candidate.valid_from),
                InsertMemory(memory=_materialise(candidate, valid_to=end, supersedes=target.id)),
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

    # A stated end can only shorten the window, never lengthen it past the next
    # assertion — otherwise the predecessor would overlap its successor.
    end = clamp
    if candidate.valid_to is not None and candidate.valid_to < clamp:
        end = candidate.valid_to
    elif candidate.valid_to is not None:
        notes.append(
            f"stated end {candidate.valid_to.isoformat()} truncated to "
            f"{clamp.isoformat()} by the next assertion"
        )

    covering = [m for m in candidates if m.covers(candidate.valid_from)]
    if covering:
        raise ResolutionError(
            f"backfill instant {candidate.valid_from.isoformat()} is already occupied by "
            f"{covering[0].id}; a contradiction at that instant needs explicit resolution"
        )

    predecessor = _materialise(candidate, valid_to=end)
    notes.append(
        f"backfill: {predecessor.value!r} bounded at {end.isoformat()} "
        f"by the earliest later assertion"
    )
    return ResolutionPlan(
        actions=[InsertMemory(memory=predecessor)],
        notes=notes,
    )
