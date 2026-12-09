"""Write path orchestration.

extract -> look up competing assertions in the same slot -> judge relation ->
plan -> apply.

The judge is the only component that needs a model; see ``judge.py``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .conflict import plan_resolution, ResolutionPlan
from .judge import Judge
from .models import CandidateFact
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

    def write(self, candidate: CandidateFact) -> WriteResult:
        candidates = self.store.find_candidates(candidate.slot, limit=self.candidate_limit)
        verdict = self.judge.classify(candidate, candidates)
        plan = plan_resolution(candidate, candidates, verdict)
        self.store.apply(plan)
        return WriteResult(plan=plan, notes=plan.notes)
