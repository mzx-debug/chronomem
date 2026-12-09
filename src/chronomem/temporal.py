"""Resolve *when* a question is about.

A temporal memory is only useful if the question can be pinned to an instant.
"Where do I live?" means now; "where did I live in August 2023?" means a specific
month; "where was I before I moved to Shanghai?" needs the stored history to
answer.

Same split as everywhere else in the project: the model may interpret the
language, but this module owns the arithmetic. A model that proposes "3012-03-01"
is ignored, not trusted.

The rule-based resolver is deliberately conservative — it reports a low
confidence when it finds nothing — so ``LLMResolver`` can skip the model
entirely for the cases that are already unambiguous.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol, Sequence

from .llm import ChatModel, LLMError
from .models import Memory

__all__ = [
    "TemporalReference",
    "ReferenceResolver",
    "RuleBasedResolver",
    "LLMResolver",
    "resolve_reference",
]

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}

CJK_MONTHS = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
    "九": 9, "十": 10, "十一": 11, "十二": 12,
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "10": 10, "11": 11, "12": 12,
}

# A representative instant inside a period: the reader only needs one point that
# the interval must cover, and the middle of the period is the least surprising
# choice when the speaker did not name a day.
_YEAR_MIDPOINT_MONTH = 7


@dataclass(frozen=True)
class TemporalReference:
    at: datetime
    confidence: float
    basis: str

    def __str__(self) -> str:
        return f"{self.at.date()} ({self.basis}, {self.confidence:.2f})"


class ReferenceResolver(Protocol):
    def resolve(
        self,
        question: str,
        *,
        now: datetime,
        anchors: Sequence[Memory] = (),
    ) -> TemporalReference:
        ...


def _mid_month(year: int, month: int) -> datetime:
    day = calendar.monthrange(year, month)[1] // 2
    return datetime(year, month, max(day, 1), tzinfo=timezone.utc)


def _mid_year(year: int) -> datetime:
    return _mid_month(year, _YEAR_MIDPOINT_MONTH)


class RuleBasedResolver:
    """Patterns first, arithmetic second. No model involved."""

    # Order matters: the most specific pattern that matches wins.
    _ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
    _ISO_MONTH = re.compile(r"\b(\d{4})-(\d{2})\b")
    _CN_MONTH = re.compile(r"(\d{4})\s*年\s*([0-9一二三四五六七八九十]+)\s*月")
    _CN_YEAR = re.compile(r"(\d{4})\s*年")
    _NAMED_MONTH = re.compile(
        r"\b(january|february|march|april|may|june|july|august|september|october"
        r"|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\b"
        r"\s*(?:of\s*)?(\d{4})",
        re.IGNORECASE,
    )
    _NAMED_YEAR = re.compile(r"\b(?:in|during|of|year)\s+(\d{4})\b", re.IGNORECASE)
    _AGO = re.compile(r"\b(\d+|" + "|".join(NUMBER_WORDS) + r")\s+(year|month)s?\s+ago\b",
                      re.IGNORECASE)
    _LAST_YEAR = re.compile(r"\b(?:last|previous)\s+year\b", re.IGNORECASE)
    _NEXT_YEAR = re.compile(r"\bnext\s+year\b", re.IGNORECASE)
    _LAST_MONTH = re.compile(r"\b(?:last|previous)\s+month\b", re.IGNORECASE)
    _NEXT_MONTH = re.compile(r"\bnext\s+month\b", re.IGNORECASE)
    _NOW = re.compile(
        r"\b(?:now|currently|right now|today|at the moment|these days|still)\b",
        re.IGNORECASE,
    )
    _BEFORE = re.compile(
        r"(?:before|prior to)\s+(?:i\s+)?(?:moved to|joined|started at|left|got to)?\s*(?:the\s+)?(\w+)",
        re.IGNORECASE,
    )
    _AFTER = re.compile(
        r"(?:after|since)\s+(?:i\s+)?(?:moved to|joined|started at|left|got to)?\s*(?:the\s+)?(\w+)",
        re.IGNORECASE,
    )

    def __init__(self) -> None:
        self.last_basis = ""

    def resolve(
        self,
        question: str,
        *,
        now: datetime,
        anchors: Sequence[Memory] = (),
    ) -> TemporalReference:
        text = question.strip()

        for pattern, build in (
            (self._ISO_DATE, self._from_iso_date),
            (self._CN_MONTH, self._from_cn_month),
            (self._ISO_MONTH, self._from_iso_month),
            (self._NAMED_MONTH, self._from_named_month),
            (self._CN_YEAR, self._from_cn_year),
            (self._NAMED_YEAR, self._from_named_year),
        ):
            match = pattern.search(text)
            if match:
                built = build(match)
                if built is not None:
                    self.last_basis = pattern.pattern[:24]
                    return TemporalReference(built, 0.95, "explicit date")

        ago = self._AGO.search(text)
        if ago:
            raw, unit = ago.group(1).lower(), ago.group(2).lower()
            amount = int(raw) if raw.isdigit() else NUMBER_WORDS.get(raw)
            if amount is not None:
                # Calendar arithmetic, not 30-day approximations: "three months
                # ago" from March is December, whatever the month lengths are.
                shifted = (
                    self._shift_years(now, -amount)
                    if unit == "year"
                    else self._shift_months(now, -amount)
                )
                return TemporalReference(shifted, 0.8, f"{amount} {unit}(s) ago")

        if self._LAST_YEAR.search(text):
            return TemporalReference(self._shift_years(now, -1), 0.8, "last year")
        if self._NEXT_YEAR.search(text):
            return TemporalReference(self._shift_years(now, 1), 0.8, "next year")
        if self._LAST_MONTH.search(text):
            return TemporalReference(self._shift_months(now, -1), 0.8, "last month")
        if self._NEXT_MONTH.search(text):
            return TemporalReference(self._shift_months(now, 1), 0.8, "next month")

        # Chinese relative words are unambiguous enough to handle directly.
        for word, months in (("前年", -24), ("去年", -12), ("今年", 0), ("明年", 12)):
            if word in text:
                return TemporalReference(self._shift_months(now, months), 0.8, word)
        if "上个月" in text:
            return TemporalReference(self._shift_months(now, -1), 0.8, "上个月")
        if "下个月" in text:
            return TemporalReference(self._shift_months(now, 1), 0.8, "下个月")

        anchored = self._from_anchor(text, anchors)
        if anchored is not None:
            return anchored

        if self._NOW.search(text):
            return TemporalReference(now, 0.9, "now")

        return TemporalReference(now, 0.3, "no time reference, assuming now")

    # -- builders ------------------------------------------------------

    def _from_iso_date(self, match: re.Match) -> datetime | None:
        try:
            return datetime(int(match[1]), int(match[2]), int(match[3]), tzinfo=timezone.utc)
        except ValueError:
            return None

    def _from_iso_month(self, match: re.Match) -> datetime | None:
        year, month = int(match[1]), int(match[2])
        if not 1 <= month <= 12:
            return None
        return _mid_month(year, month)

    def _from_cn_month(self, match: re.Match) -> datetime | None:
        year = int(match[1])
        month = CJK_MONTHS.get(match[2].strip())
        if month is None:
            return None
        return _mid_month(year, month)

    def _from_cn_year(self, match: re.Match) -> datetime | None:
        return _mid_year(int(match[1]))

    def _from_named_month(self, match: re.Match) -> datetime | None:
        month = MONTHS.get(match[1].lower())
        if month is None:
            return None
        return _mid_month(int(match[2]), month)

    def _from_named_year(self, match: re.Match) -> datetime | None:
        return _mid_year(int(match[1]))

    def _from_anchor(self, text: str, anchors: Sequence[Memory]) -> TemporalReference | None:
        """'before I moved to Shanghai' needs the history to mean anything."""
        for pattern, direction in ((self._BEFORE, -1), (self._AFTER, 1)):
            match = pattern.search(text)
            if not match:
                continue
            target = match.group(1).lower()
            hit = next(
                (m for m in anchors if target in m.value.lower() or target in m.slot.lower()),
                None,
            )
            if hit is None:
                continue
            if direction < 0:
                return TemporalReference(
                    hit.valid_from - timedelta(days=1), 0.7, f"before {hit.value}"
                )
            if hit.valid_to is not None:
                return TemporalReference(hit.valid_to, 0.7, f"after {hit.value} ended")
            return TemporalReference(
                hit.valid_from + timedelta(days=1), 0.7, f"after {hit.value} began"
            )
        return None

    @staticmethod
    def _shift_years(at: datetime, years: int) -> datetime:
        try:
            return at.replace(year=at.year + years)
        except ValueError:  # 29 February
            return at.replace(year=at.year + years, day=28)

    @staticmethod
    def _shift_months(at: datetime, months: int) -> datetime:
        index = at.year * 12 + (at.month - 1) + months
        year, month = divmod(index, 12)
        day = min(at.day, calendar.monthrange(year, month + 1)[1])
        return at.replace(year=year, month=month + 1, day=day)


SYSTEM_PROMPT = """You resolve when a question about a user is asking about.

Today is %s.

You will be given the user's known history with dates, then a question. Decide
which single instant the question concerns.

Rules:
- "now", "currently", "these days" -> today.
- An explicit date, month or year -> the middle of that period, unless a day is named.
- "before/after <event>" -> just before/after that event in the history below.
- No time reference at all -> today.
- Never use knowledge outside the question and the history.

Reply with JSON only, no prose and no code fences:
{"at": "YYYY-MM-DDTHH:MM:SSZ", "confidence": 0.0-1.0, "basis": "<short reason>"}"""

_MIN_YEAR = 1900
_MAX_AHEAD_YEARS = 50


class LLMResolver:
    """Model interpretation with arithmetic guardrails.

    Short-circuits before touching the network when the question already contains
    a date the rules can read: paying a model to parse "in August 2023" would be
    wasteful and is also less reliable than a regex.
    """

    def __init__(
        self,
        model: ChatModel,
        *,
        fallback: ReferenceResolver | None = None,
        short_circuit_at: float = 0.9,
        retries: int = 1,
    ) -> None:
        self.model = model
        self.fallback = fallback or RuleBasedResolver()
        self.short_circuit_at = short_circuit_at
        self.retries = retries
        self.last_error: str | None = None

    def resolve(
        self,
        question: str,
        *,
        now: datetime,
        anchors: Sequence[Memory] = (),
    ) -> TemporalReference:
        fast = self.fallback.resolve(question, now=now, anchors=anchors)
        if fast.confidence >= self.short_circuit_at:
            return fast

        user = self._render(question, now=now, anchors=anchors)
        for attempt in range(self.retries + 1):
            try:
                raw = self.model.complete(system=SYSTEM_PROMPT % now.date().isoformat(), user=user)
                reference = self._parse(raw, now=now)
                if reference is not None:
                    self.last_error = None
                    return reference
                self.last_error = "model returned an unusable date"
            except LLMError as exc:
                self.last_error = str(exc)
            except Exception as exc:  # pragma: no cover - defensive
                self.last_error = f"unexpected failure: {exc}"
        return fast

    def _render(self, question: str, *, now: datetime, anchors: Sequence[Memory]) -> str:
        lines = [f"History (value, from, until):"]
        if anchors:
            for memory in anchors:
                end = memory.valid_to.date().isoformat() if memory.valid_to else "open"
                lines.append(
                    f"- {memory.predicate}: {memory.value}, "
                    f"{memory.valid_from.date().isoformat()}, {end}"
                )
        else:
            lines.append("- (no history yet)")
        lines.append("")
        lines.append(f"Question: {question}")
        return "\n".join(lines)

    def _parse(self, raw: str, *, now: datetime) -> TemporalReference | None:
        import json

        text = raw.strip()
        if text.count("```") >= 2:
            text = text.split("```", 2)[1]
        text = text.lstrip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None

        raw_at = payload.get("at")
        if not isinstance(raw_at, str):
            return None
        try:
            at = datetime.fromisoformat(raw_at.replace("Z", "+00:00"))
        except ValueError:
            return None
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)

        # The guardrail: a hallucinated century is a bug, not an answer.
        if at.year < _MIN_YEAR or at.year > now.year + _MAX_AHEAD_YEARS:
            return None

        try:
            confidence = float(payload.get("confidence", 0.6))
        except (TypeError, ValueError):
            confidence = 0.6
        confidence = min(1.0, max(0.0, confidence))
        basis = str(payload.get("basis") or "model")
        return TemporalReference(at, confidence, f"model: {basis}"[:60])


def resolve_reference(
    question: str,
    *,
    now: datetime,
    resolver: ReferenceResolver | None = None,
    anchors: Sequence[Memory] = (),
) -> TemporalReference:
    """Convenience entry point. Rules by default; pass ``LLMResolver`` for fallback."""
    return (resolver or RuleBasedResolver()).resolve(question, now=now, anchors=anchors)
