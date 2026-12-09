"""Write path orchestration.

extract -> look up competing assertions in the same slot -> judge relation ->
plan -> apply.

The judge is the only component that needs a model; see ``judge.py``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .conflict import Relation, RelationVerdict, plan_resolution, ResolutionPlan
from .judge import Judge
from .models import CandidateFact, Memory, MemoryStatus
from .store import MemoryStore


class WriteResult(BaseModel):
    plan: ResolutionPlan
    notes: list[str] = Field(default_factory=list)

    @property
    def inserted(self) -> int:
        return sum(1 for a in self.plan.actions if a.op == "insert")

    @property
    def superseded(self) -> int:
        return sum(1 for a in self.plan.actions if a.op == "supersede")


class MemoryWriter:
    def __init__(self, store: MemoryStore, judge: Judge, *, candidate_limit: int = 5) -> None:
        self.store = store
        self.judge = judge
        self.candidate_limit = candidate_limit
        # Observable saving: restatements are the most common input in a real
        # session, and each one used to cost a judge call to learn nothing.
        self.skipped_judge_calls = 0

    def write(self, candidate: CandidateFact) -> WriteResult:
        candidates = self.store.find_candidates(candidate.slot, limit=self.candidate_limit)
        verdict = self._restatement(candidate, candidates) or self.judge.classify(
            candidate, candidates
        )
        plan = plan_resolution(candidate, candidates, verdict)
        self.store.apply(plan)
        return WriteResult(plan=plan, notes=plan.notes)

    def _restatement(
        self, candidate: CandidateFact, candidates: list[Memory]
    ) -> RelationVerdict | None:
        """An exact restatement of a fact that still holds needs no judge.

        The relation is not a judgement call when the strings are identical: the
        only question is whether the existing row covers this instant, which is
        arithmetic. Skipping the model here removes the single largest class of
        wasted calls in a long conversation, where users restate facts constantly.
        """
        wanted = _fingerprint(candidate.value)
        for memory in candidates:
            if memory.status is not MemoryStatus.ACTIVE:
                continue
            if not memory.covers(candidate.valid_from):
                continue
            if _fingerprint(memory.value) != wanted:
                continue
            self.skipped_judge_calls += 1
            return RelationVerdict(
                relation=Relation.DUPLICATE,
                target_id=memory.id,
                reason="exact restatement of a fact that still holds; no judge call",
            )
        return None


def _fingerprint(value: str) -> str:
    """Case and surrounding whitespace are not a semantic difference."""
    return " ".join(value.split()).casefold()
