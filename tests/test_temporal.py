"""Tests for temporal reference resolution.

The resolver decides *when* a question is about, which is the difference between
a question a temporal store can answer and one it cannot. The cases are pinned
individually because each pattern is a real phrasing from a transcript.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from chronomem.llm import LLMError
from chronomem.models import Memory, SourceRef
from chronomem.temporal import LLMResolver, RuleBasedResolver, resolve_reference

NOW = datetime(2024, 3, 1, tzinfo=timezone.utc)


def memory(value: str, *, start: datetime, end: datetime | None = None, predicate="residence"):
    return Memory(
        slot=f"user::{predicate}",
        subject="user",
        predicate=predicate,
        value=value,
        valid_from=start,
        valid_to=end,
        source=SourceRef(session_id="s", turn_id="t"),
    )


def at(question: str, anchors=()) -> datetime:
    return resolve_reference(question, now=NOW, anchors=anchors).at


# -- explicit dates ------------------------------------------------------


def test_iso_date_is_read_exactly():
    assert at("What happened on 2023-08-15?") == datetime(2023, 8, 15, tzinfo=timezone.utc)


def test_month_and_year_resolve_to_the_middle_of_the_month():
    assert at("Where did I live in August 2023?").month == 8
    assert at("Where did I live in August 2023?").year == 2023


def test_named_month_without_a_preposition():
    assert at("My address in March 2023?").month == 3


def test_month_name_does_not_swallow_unrelated_words():
    ref = resolve_reference("Do I like May?", now=NOW)
    assert ref.confidence < 0.9, "a month name with no year must not be treated as a date"


def test_bare_year_needs_a_preposition():
    assert at("Where did I live in 2023?").year == 2023
    ref = resolve_reference("Is 2023 a prime number?", now=NOW)
    assert ref.at == NOW, "a loose number is not a date reference"
    assert ref.confidence < 0.5


def test_iso_month_precision():
    assert at("as of 2024-07").year == 2024
    assert at("as of 2024-07").month == 7


# -- Chinese -------------------------------------------------------------


def test_chinese_year_and_month():
    assert at("我2023年8月住在哪里？") == datetime(2023, 8, 15, tzinfo=timezone.utc)


def test_chinese_relative_words():
    assert at("我去年住在哪") == NOW.replace(year=2023)
    assert at("我前年住在哪") == NOW.replace(year=2022)


# -- relative ------------------------------------------------------------


def test_now_phrasings():
    for question in ("Where do I live now?", "Where do I currently live?",
                     "Where am I these days?"):
        assert at(question) == NOW


def test_last_and_next_year():
    assert at("Where did I live last year?").year == 2023
    assert at("Where will I live next year?").year == 2025


def test_quantity_ago_with_words_and_digits():
    assert at("Where did I live two years ago?").year == 2022
    assert at("Where did I live 3 months ago?") == datetime(2023, 12, 1, tzinfo=timezone.utc)


# -- anchors -------------------------------------------------------------


def test_before_a_named_event_uses_the_stored_start():
    anchors = [memory("Shanghai", start=datetime(2024, 1, 5, tzinfo=timezone.utc))]
    resolved = at("Where did I live before I moved to Shanghai?", anchors)
    assert resolved < datetime(2024, 1, 5, tzinfo=timezone.utc)
    assert resolved >= datetime(2024, 1, 4, tzinfo=timezone.utc)


def test_after_a_named_event_that_ended():
    anchors = [
        memory("Acme", start=datetime(2023, 1, 1, tzinfo=timezone.utc),
               end=datetime(2023, 12, 1, tzinfo=timezone.utc), predicate="employer")
    ]
    resolved = at("Who did I work for after I left Acme?", anchors)
    assert resolved == datetime(2023, 12, 1, tzinfo=timezone.utc)


def test_unknown_anchor_falls_back_to_now():
    ref = resolve_reference("Where did I live before I moved to Atlantis?", now=NOW)
    assert ref.at == NOW
    assert ref.confidence <= 0.3 or ref.basis.startswith("no time reference")


# -- policy --------------------------------------------------------------


def test_no_time_reference_defaults_to_now_with_low_confidence():
    ref = resolve_reference("What is my favourite editor?", now=NOW)
    assert ref.at == NOW
    assert ref.confidence < 0.5


def test_resolution_is_deterministic():
    assert at("Where did I live in August 2023?") == at("Where did I live in August 2023?")


# -- model path ----------------------------------------------------------


class ScriptedChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def complete(self, *, system, user, json_mode=None):
        self.calls += 1
        if not self.replies:
            raise LLMError("no scripted replies left")
        return self.replies.pop(0)


def test_explicit_date_short_circuits_the_model():
    chat = ScriptedChat(['{"at": "2024-01-01T00:00:00Z", "confidence": 0.9}'])
    resolver = LLMResolver(chat)
    reference = resolver.resolve("Where did I live in August 2023?", now=NOW)
    assert reference.at.month == 8
    assert chat.calls == 0, "a regex already answered this; do not spend a call"


def test_model_answer_is_used_when_rules_are_unconfident():
    chat = ScriptedChat(['{"at": "2022-05-01T00:00:00Z", "confidence": 0.8, "basis": "vague"}'])
    reference = LLMResolver(chat).resolve("Which place was that?", now=NOW)
    assert reference.at.year == 2022
    assert "model" in reference.basis


def test_hallucinated_century_is_rejected():
    chat = ScriptedChat(['{"at": "3012-03-01T00:00:00Z", "confidence": 0.99}'])
    reference = LLMResolver(chat, retries=0).resolve("Which place was that?", now=NOW)
    assert reference.at == NOW
    assert reference.confidence < 0.5


def test_garbage_output_falls_back_to_rules():
    chat = ScriptedChat(["I think it was last year?"])
    reference = LLMResolver(chat, retries=0).resolve("Which place was that?", now=NOW)
    assert reference.at == NOW


def test_transport_failure_falls_back_to_rules():
    chat = ScriptedChat([])
    reference = LLMResolver(chat, retries=0).resolve("Which place was that?", now=NOW)
    assert reference.at == NOW


def test_code_fences_are_tolerated():
    chat = ScriptedChat(['```json\n{"at": "2022-05-01T00:00:00Z", "confidence": 0.7}\n```'])
    reference = LLMResolver(chat).resolve("Which place was that?", now=NOW)
    assert reference.at.year == 2022


# -- invariants ----------------------------------------------------------


def test_february_shift_does_not_crash_on_the_29th():
    resolver = RuleBasedResolver()
    leap = datetime(2024, 2, 29, tzinfo=timezone.utc)
    shifted = resolver._shift_years(leap, -1)
    assert shifted == datetime(2023, 2, 28, tzinfo=timezone.utc)


def test_month_shift_handles_short_months():
    resolver = RuleBasedResolver()
    reference = resolver._shift_months(datetime(2024, 3, 31, tzinfo=timezone.utc), -1)
    assert reference.month == 2
    assert reference.day <= 29
