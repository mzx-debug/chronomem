"""Turn local dialogue into candidate facts.

The extractor is deliberately conservative: it proposes, it does not write.
Everything it returns still goes through slot lookup and the judge, so an
over-eager extraction costs a wasted supersede, never a corrupted store.

Failure policy: if the model will not produce valid JSON after the retry, the
extractor returns an empty list. Losing one turn's memories is acceptable;
writing half-parsed garbage is not.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError

from .llm import ChatModel, LLMError
from .models import CandidateFact, MemoryKind, SourceRef

MAX_FACTS = 8


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class Extractor(Protocol):
    def extract(
        self,
        *,
        session_id: str,
        turn_id: str,
        messages: list[Message],
        observed_at: datetime,
    ) -> list[CandidateFact]:
        ...


SYSTEM_PROMPT = """\
You extract durable facts from a conversation turn for a long-term memory store.

Keep only what is worth remembering in a later session:
- stable preferences, personal or state facts, decisions, project conventions.
Drop small talk, questions, transient context, and anything the assistant only suggested.

Rules:
- One atomic fact per item: subject, predicate, value.
- predicate is a short canonical attribute name: residence, employer, role, uses,
  preference, decision, goal, constraint, ...
- valid_from: ISO-8601 timestamp ONLY when the text says when it started
  ("I moved in March 2023"). Otherwise null and the store stamps the turn time.
- valid_to: ISO-8601 timestamp ONLY when the text says when it stopped or stops
  being true ("until December", "I left Acme in December", "for three months"
  with a known start). Otherwise null. Never guess an end from a vague phrase.
- If the text gives only an end and no start ("I left Acme in December"), skip
  that fact: emitting it would require inventing a start it never stated.
- If the text announces a future change ("I'm moving to Beijing in June", "I start
  at Acme next month"), still use the SAME attribute. Emit the current value with
  its own valid_from AND the upcoming value with the date it takes effect. Never
  invent sub-attributes like "planned residence" or "future employer": splitting
  the attribute hides the change from the store and leaves the old value looking
  current forever.
- Emit items in chronological order when a turn describes a sequence.
- confidence: 0..1. Be honest; low confidence is fine and useful.
- At most %d items.

Reply with JSON only, no prose, no code fences:
{"facts":[{"subject":"user","predicate":"residence","value":"Beijing",
 "kind":"fact|preference|decision|event","confidence":0.8,
 "valid_from":"2023-03-01T00:00:00Z"|null,"valid_to":"2023-12-01T00:00:00Z"|null,
 "quote":"..."}]}

If nothing is worth remembering, reply {"facts":[]}.""" % MAX_FACTS

RETRY_HINT = """\
Your previous reply was not valid JSON matching the required schema.
Reply again with JSON only: {"facts":[...]} (an empty list is a valid answer)."""


class _RawFact(BaseModel):
    subject: str
    predicate: str
    value: str
    kind: MemoryKind = MemoryKind.FACT
    confidence: float = 0.7
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    quote: str | None = None

    def to_candidate(self, source: SourceRef, observed_at: datetime) -> CandidateFact:
        start = self.valid_from or observed_at
        return CandidateFact(
            subject=self.subject,
            predicate=self.predicate,
            value=self.value,
            kind=self.kind,
            # A stated end that precedes the resolved start is nonsense; drop it
            # rather than let the interval validator reject the whole item.
            valid_to=self.valid_to if self.valid_to and self.valid_to > start else None,
            valid_from=start,
            confidence=self.confidence,
            source=source.model_copy(update={"quote": self.quote}),
        )


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1] if text.count("```") >= 2 else text.lstrip("`")
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    return text.strip().strip("`").strip()


def _payload(raw: str) -> list[dict[str, Any]]:
    """Accept either {"facts": [...]} or a bare top-level array."""
    import json

    data = json.loads(_strip_fences(raw))
    if isinstance(data, dict):
        data = data.get("facts", [])
    if not isinstance(data, list):
        raise ValueError("expected an array of facts")
    return data


def _sanitise(items: list[dict[str, Any]]) -> list[_RawFact]:
    facts: list[_RawFact] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        # Clamp rather than reject: a sloppy 1.5 confidence should not discard
        # an otherwise usable fact.
        if "confidence" in item and isinstance(item["confidence"], (int, float)):
            item = {**item, "confidence": max(0.0, min(1.0, float(item["confidence"])))}
        try:
            parsed = _RawFact.model_validate(item)
        except ValidationError:
            continue
        if not (parsed.subject.strip() and parsed.predicate.strip() and parsed.value.strip()):
            continue
        facts.append(parsed)
        if len(facts) >= MAX_FACTS:
            break
    return facts


class LLMExtractor:
    def __init__(self, model: ChatModel, *, max_retries: int = 1, strict: bool = False) -> None:
        self.model = model
        self.max_retries = max_retries
        # strict=True re-raises transport failures instead of degrading. Debug
        # mode: without it, a dead endpoint looks identical to "this turn said
        # nothing worth remembering".
        self.strict = strict
        self.last_error: Exception | None = None

    def build_prompt(
        self,
        *,
        session_id: str,
        turn_id: str,
        messages: list[Message],
        observed_at: datetime,
    ) -> str:
        transcript = "\n".join(f"[{m.role}] {m.content}" for m in messages)
        return (
            f"session={session_id} turn={turn_id} observed_at={observed_at.isoformat()}\n"
            f"transcript:\n{transcript}"
        )

    def extract(
        self,
        *,
        session_id: str,
        turn_id: str,
        messages: list[Message],
        observed_at: datetime,
    ) -> list[CandidateFact]:
        prompt = self.build_prompt(
            session_id=session_id,
            turn_id=turn_id,
            messages=messages,
            observed_at=observed_at,
        )
        source = SourceRef(session_id=session_id, turn_id=turn_id)

        for attempt in range(self.max_retries + 1):
            user = prompt if attempt == 0 else f"{prompt}\n\n{RETRY_HINT}"
            try:
                raw = self.model.complete(system=SYSTEM_PROMPT, user=user)
                return [
                    parsed.to_candidate(source, observed_at)
                    for parsed in _sanitise(_payload(raw))
                ]
            except LLMError as exc:
                # Transport/auth/balance failures are not the model's judgement;
                # surface them unless the caller asked for silent degradation.
                self.last_error = exc
                if self.strict:
                    raise
                return []
            except (ValueError, ValidationError) as exc:
                # Malformed output is worth one retry, then give up quietly.
                self.last_error = exc
                continue

        # Silent, deliberate degradation: one lost turn beats a poisoned store.
        return []
