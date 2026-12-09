"""Write path orchestration.

extract -> look up competing assertions in the same slot -> judge relation ->
plan -> apply.

The judge is the only component that needs a model. Swapping ``RuleBasedJudge``
for an LLM-backed one changes nothing else in the pipeline, which is what makes
the whole thing testable offline.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from .conflict import Relation, RelationVerdict, plan_resolution, ResolutionPlan
from .models import CandidateFact, Memory
from .slots import _normalise_text  # noqa: PLC2701 - shared tokenizer
from .store import MemoryStore


class Judge(Protocol):
    def classify(self, candidate: CandidateFact, candidates: list[Memory]) -> RelationVerdict:
        ...


def _tokens(value: str) -> set[str]:
    return {t for t in _normalise_text(value).split() if t}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class RuleBasedJudge:
    """Deterministic stand-in for the LLM judge. Used in tests and as a fallback."""

    def __init__(self, *, duplicate_at: float = 0.9) -> None:
        self.duplicate_at = duplicate_at

    def classify(self, candidate: CandidateFact, candidates: list[Memory]) -> RelationVerdict:
        if not candidates:
            return RelationVerdict(relation=Relation.UNRELATED, reason="empty slot")

        # Sharing a slot already means the assertions compete for the same
        # attribute, so dissimilar values are a *contradiction*, not an
        # unrelated fact. Similarity only decides duplicate vs refinement.
        cand_tokens = _tokens(candidate.value)
        best: Memory | None = None
        best_score = -1.0
        for memory in candidates:
            if memory.value.strip().lower() == candidate.value.strip().lower():
                score = 1.0
            else:
                score = _jaccard(cand_tokens, _tokens(memory.value))
            if score > best_score:
                best, best_score = memory, score

        assert best is not None
        if best_score >= self.duplicate_at:
            return RelationVerdict(
                relation=Relation.DUPLICATE,
                target_id=best.id,
                reason=f"near-identical value (score {best_score:.2f})",
            )

        relation = Relation.REFINES if cand_tokens & _tokens(best.value) else Relation.CONTRADICTS
        return RelationVerdict(
            relation=relation,
            target_id=best.id,
            reason=f"same slot, score {best_score:.2f}",
        )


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
