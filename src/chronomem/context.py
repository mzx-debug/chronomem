"""Context assembly: turn stored memories into a prompt the reader can use.

Three decisions make this more than string concatenation:

* **Only facts that hold at the query instant are included by default.** A
  superseded value in the prompt is an invitation for the reader to quote it,
  and the whole point of the store is that this cannot happen.
* **History is included only on request, and always labelled with its closed
  interval** So a reader can distinguish "true now" from "true until April".
* **The budget is enforced deterministically.** Fixed ordering, no sampling, so
  the same inputs always yield the same prompt — a benchmark needs that.

Token counts are approximations unless a real tokenizer is injected: CJK
characters count as one token each, and other runs of non-space characters
count as one word each. That is close enough for budgeting and needs no
dependency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Protocol, Sequence

from .models import Memory, MemoryStatus, utcnow

_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_WORD = re.compile(r"[^\s\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]+")
_NON_WORD = re.compile(r"[\s\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]+")
_CJK_SPLIT = re.compile(r"[\s\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]+")


class TokenCounter(Protocol):
    def count(self, text: str) -> int:
        ...


class ApproxCounter:
    """Dependency-free estimate. Swap in a real tokenizer for exact budgets."""

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(_CJK.findall(text)) + len(_WORD.findall(text))


@dataclass(frozen=True)
class Turn:
    role: str
    content: str


@dataclass
class AssembledContext:
    text: str
    tokens: int
    included: list[Memory] = field(default_factory=list)
    dropped: list[Memory] = field(default_factory=list)
    dropped_turns: int = 0
    over_budget: bool = False

    def render(self) -> str:  # convenience alias
        return self.text


def assemble(
    query: str,
    memories: Sequence[Memory],
    *,
    turns: Sequence[Turn] = (),
    at=None,
    budget: int = 1200,
    include_history: bool = False,
    history_limit: int = 3,
    counter: TokenCounter | None = None,
    header: str | None = None,
) -> AssembledContext:
    """Build a prompt section from memories + recent turns under ``budget``.

    Ordering is fixed: the query, then the facts that hold now (most query-relevant
    first), then closed history if asked for, then the most recent turns. Items
    that do not fit are dropped and reported, never silently truncated mid-fact.
    """
    counter = counter or ApproxCounter()
    at = at or utcnow()

    now_rows = _live(memories, at)
    now_rows.sort(key=lambda m: _sort_key(query, m, counter))

    history_rows: list[Memory] = []
    if include_history:
        history_rows = _predecessors(memories, at, limit=history_limit)
        history_rows.sort(key=lambda m: m.valid_from, reverse=True)

    lines: list[str] = []
    included: list[Memory] = []
    dropped: list[Memory] = []

    if header:
        lines.append(header)

    # A reader cannot resolve "now" against a half-open interval unless the
    # context states what "now" means. Omitting this silently turns every
    # temporal question into "I don't know".
    reference = f"Reference time: {_stamp(at)}"
    lines.append(reference)

    query_line = f"Question: {query}"
    lines.append(query_line)
    spent = (
        counter.count(reference)
        + counter.count(query_line)
        + (counter.count(header) if header else 0)
    )

    section_now = f"What is true at {_stamp(at)}:"
    pending_now = list(now_rows)
    pending_hist = list(history_rows)

    if pending_now:
        lines.append(section_now)
        spent += counter.count(section_now)
        for memory in pending_now:
            line = _render(memory)
            cost = counter.count(line)
            if spent + cost > budget:
                dropped.append(memory)
                continue
            lines.append(line)
            spent += cost
            included.append(memory)

    if pending_hist:
        title = "Earlier, no longer true:"
        cost = counter.count(title)
        if spent + cost <= budget:
            lines.append(title)
            spent += cost
            for memory in pending_hist:
                line = _render(memory)
                cost = counter.count(line)
                if spent + cost > budget:
                    dropped.append(memory)
                    continue
                lines.append(line)
                spent += cost
                included.append(memory)

    dropped_turns = 0
    if turns:
        title = "Recent turns:"
        cost = counter.count(title)
        if spent + cost <= budget:
            lines.append(title)
            spent += cost
            kept: list[str] = []
            for turn in reversed(turns):  # newest first, so newest survive a cut
                line = f"{turn.role}: {turn.content}"
                cost = counter.count(line)
                if spent + cost > budget:
                    dropped_turns += 1
                    continue
                kept.append(line)
                spent += cost
            lines.extend(list(reversed(kept)))

    if not included and not turns:
        # A header is decoration, not content: an empty result must still say so.
        lines.append("(no relevant memories)")

    text = "\n".join(lines)
    return AssembledContext(
        text=text,
        tokens=spent,
        included=included,
        dropped=dropped,
        dropped_turns=dropped_turns,
        over_budget=spent > budget,
    )


# -- selection -----------------------------------------------------------


def _live(memories: Iterable[Memory], at) -> list[Memory]:
    return [m for m in memories if m.status is not MemoryStatus.ARCHIVED and m.covers(at)]


def _predecessors(memories: Iterable[Memory], at, *, limit: int) -> list[Memory]:
    """The most recent closed fact per slot: useful contrast, clearly marked."""
    closed = [
        m for m in memories
        if m.status is not MemoryStatus.ARCHIVED
        and m.valid_to is not None
        and m.valid_to <= at
    ]
    best: dict[str, Memory] = {}
    for memory in closed:
        current = best.get(memory.slot)
        if current is None or memory.valid_from > current.valid_from:
            best[memory.slot] = memory
    return list(best.values())[:limit]


def _tokens_of(text: str) -> set[str]:
    words = set(_NON_WORD.sub(" ", text.lower()).split())
    words.update(_CJK_SPLIT.sub(" ", text).split())
    return {w for w in words if w}


def _sort_key(query: str, memory: Memory, counter: TokenCounter):
    """Most query-relevant first, then stable by slot so output is reproducible."""
    query_tokens = _tokens_of(query)
    memory_tokens = _tokens_of(f"{memory.slot} {memory.value} {' '.join(memory.entities)}")
    overlap = len(query_tokens & memory_tokens)
    return (-overlap, -memory.confidence, memory.slot)


# -- rendering -----------------------------------------------------------


def _stamp(at) -> str:
    return at.date().isoformat() if hasattr(at, "date") else str(at)


def _render(memory: Memory) -> str:
    """One line per fact, with the interval that makes it unambiguous."""
    start = _stamp(memory.valid_from)
    if memory.valid_to is None:
        return f"- {memory.predicate}: {memory.value} (since {start})"
    end = _stamp(memory.valid_to)
    return f"- {memory.predicate}: {memory.value} ({start} to {end})"
