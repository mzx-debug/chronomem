"""Judges: who decides what a new assertion means relative to existing ones.

Two implementations on one protocol:

* ``RuleBasedJudge`` — deterministic token overlap. Offline default and the
  fallback for the LLM judge.
* ``LLMJudge`` — asks a chat model, validates its structured output, retries
  once, and degrades to the rule-based judge rather than failing the write.

Hard rule for both: the judge returns a *relation and a target*, never a plan.
Interval arithmetic and ordering live in ``conflict.plan_resolution``, so a
model that misunderstands time can produce a worse answer but can never
corrupt the store.
"""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, ValidationError

from .conflict import Relation, RelationVerdict
from .llm import ChatModel, LLMError
from .models import CandidateFact, Memory
from .slots import _normalise_text  # noqa: PLC2701 - shared tokenizer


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
        scored: list[tuple[float, Memory]] = []
        for memory in candidates:
            if memory.value.strip().lower() == candidate.value.strip().lower():
                score = 1.0
            else:
                score = _jaccard(cand_tokens, _tokens(memory.value))
            scored.append((score, memory))

        best_score = max(score for score, _ in scored)
        pool = [memory for score, memory in scored if score == best_score]

        # Ties are the common case: two different values in one slot share no
        # tokens, so every candidate scores 0. Prefer the assertion that was
        # actually in force at the candidate's instant — the latest predecessor.
        # Falling back to "newest" instead would make an in-slot correction look
        # like a backfill and collide with the interval it is meant to replace.
        predecessors = [m for m in pool if m.valid_from <= candidate.valid_from]
        if predecessors:
            best = max(predecessors, key=lambda m: m.valid_from)
        else:
            best = min(pool, key=lambda m: m.valid_from)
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


SYSTEM_PROMPT = """\
You are the conflict resolver of a temporal memory store.

A memory asserts one value for one attribute ("slot") over the half-open interval
[valid_from, valid_to). valid_to = null means "still believed true".

You receive ONE new assertion and the existing assertions stored in the same slot.
Classify the new assertion against the single most relevant existing one:

- "duplicate":  same value, restated. Nothing changes.
- "refines":    same fact, more specific or cleaned up. The new one takes over.
- "contradicts": incompatible values for the same attribute. Normal when a fact
  changed over time — the new assertion may be later OR earlier than the target.
- "unrelated":  only when the assertions describe genuinely different attributes.

Do not decide which assertion wins, and do not reason about which timestamp is
larger. Report the relation and the target id only. The store performs the
ordering and interval arithmetic.

Reply with JSON only, no prose and no code fences:
{"relation": "duplicate|refines|contradicts|unrelated", "target_id": "<uuid or null>", "reason": "<one short sentence>"}"""

RETRY_HINT = """\
Your previous reply was not valid JSON matching the required schema.
Reply again with JSON only: {"relation": ..., "target_id": "<uuid from the list or null>", "reason": ...}"""


class JudgeOutput(BaseModel):
    relation: Relation
    target_id: UUID | None = None
    reason: str = ""


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1] if text.count("```") >= 2 else text.lstrip("`")
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    return text.strip().strip("`").strip()


def _describe(memory: Memory) -> str:
    upper = memory.valid_to.isoformat() if memory.valid_to else "open"
    return (
        f"- id={memory.id} value={memory.value!r} "
        f"valid_from={memory.valid_from.isoformat()} valid_to={upper} "
        f"status={memory.status}"
    )


class LLMJudge:
    def __init__(
        self,
        model: ChatModel,
        *,
        fallback: Judge | None = None,
        max_retries: int = 1,
    ) -> None:
        self.model = model
        self.fallback = fallback if fallback is not None else RuleBasedJudge()
        self.max_retries = max_retries
        # Observable degradation: a caller (or the eval harness) needs to know
        # how often the model was bypassed, not just that writes succeeded.
        self.fallbacks = 0
        self.calls = 0
        self.last_error: Exception | None = None

    def build_prompt(self, candidate: CandidateFact, candidates: list[Memory]) -> str:
        existing = "\n".join(_describe(m) for m in candidates)
        return (
            f"Slot: {candidate.slot}\n"
            f"New assertion: {candidate.value!r} "
            f"(stated at {candidate.valid_from.isoformat()}, "
            f"confidence {candidate.confidence:.2f})\n"
            f"Existing assertions in this slot:\n{existing}"
        )

    def classify(self, candidate: CandidateFact, candidates: list[Memory]) -> RelationVerdict:
        if not candidates:
            # No model call: an empty slot has nothing to resolve against.
            return RelationVerdict(relation=Relation.UNRELATED, reason="empty slot")

        prompt = self.build_prompt(candidate, candidates)
        last_error: Exception | None = None
        self.calls += 1

        for attempt in range(self.max_retries + 1):
            user = prompt if attempt == 0 else f"{prompt}\n\n{RETRY_HINT}"
            try:
                raw = self.model.complete(system=SYSTEM_PROMPT, user=user)
                output = JudgeOutput.model_validate_json(_strip_fences(raw))
                return self._to_verdict(output, candidates)
            except (ValidationError, LLMError, ValueError) as exc:
                last_error = exc

        reason = f"llm judge failed after {self.max_retries + 1} attempts ({last_error})"
        self.last_error = last_error
        self.fallbacks += 1
        verdict = self.fallback.classify(candidate, candidates)
        return verdict.model_copy(update={"reason": f"{reason}; fell back: {verdict.reason}"})

    def _to_verdict(self, output: JudgeOutput, candidates: list[Memory]) -> RelationVerdict:
        if output.relation is Relation.UNRELATED:
            return RelationVerdict(relation=Relation.UNRELATED, reason=output.reason)

        known = {m.id for m in candidates}
        if output.target_id is None or output.target_id not in known:
            # A hallucinated id must not become a silent overwrite.
            return RelationVerdict(
                relation=Relation.UNRELATED,
                reason=f"model named target {output.target_id} not in candidate set; "
                "treated as unrelated",
            )
        return RelationVerdict(
            relation=output.relation, target_id=output.target_id, reason=output.reason
        )
