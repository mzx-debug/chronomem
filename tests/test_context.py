"""Tests for the context assembler.

The assembler is the only component that decides what a model actually reads, so
its guarantees are asserted as properties rather than as string snapshots:
never over budget (unless the mandatory parts alone exceed it), never a
superseded fact by default, always the newest turns.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from chronomem import ApproxCounter, InMemoryStore, MemoryWriter, RuleBasedJudge, assemble
from chronomem.context import Turn
from chronomem.models import CandidateFact, SourceRef

T = datetime(2023, 6, 1, tzinfo=timezone.utc)
NOW = datetime(2024, 3, 1, tzinfo=timezone.utc)


def fact(value: str, *, start=T, end=None, predicate: str = "residence"):
    return CandidateFact(
        subject="user",
        predicate=predicate,
        value=value,
        valid_from=start,
        valid_to=end,
        confidence=0.9,
        source=SourceRef(session_id="s", turn_id=f"t-{value}-{start.isoformat()}"),
    )


@pytest.fixture()
def store() -> InMemoryStore:
    s = InMemoryStore()
    w = MemoryWriter(s, RuleBasedJudge())
    w.write(fact("Guangzhou", start=T))
    w.write(fact("Beijing", start=T + timedelta(days=120)))
    w.write(fact("Shanghai", start=T + timedelta(days=200)))
    w.write(fact("Acme", start=T, predicate="employer"))
    return s


# -- the precision guarantee ----------------------------------------------


def test_assembled_context_contains_no_superseded_fact(store):
    context = assemble("Where do I live?", store.all(), at=NOW)

    residences = [m.value for m in context.included if m.predicate == "residence"]
    assert residences == ["Shanghai"], "only the fact that holds now may reach the reader"
    assert "Guangzhou" not in context.text
    assert "Beijing" not in context.text
    # A different slot that is still current belongs in the context too.
    assert [m.value for m in context.included if m.predicate == "employer"] == ["Acme"]


def test_history_is_opt_in_and_labelled(store):
    context = assemble(
        "Where did I live before?", store.all(), at=NOW, include_history=True
    )
    assert "Beijing" in context.text
    assert "Earlier, no longer true:" in context.text
    assert "to 2023" in context.text, "a closed fact must show its closed interval"


def test_history_is_limited_to_one_predecessor_per_slot(store):
    context = assemble("history please", store.all(), at=NOW, include_history=True)
    historic = [m.value for m in context.included if m.value != "Shanghai"]
    assert set(historic) <= {"Beijing", "Acme"}
    assert "Guangzhou" not in historic, "only the most recent closed fact per slot"


# -- relevance and ordering ----------------------------------------------


def test_query_relevance_orders_the_facts(store):
    context = assemble("what is my employer?", store.all(), at=NOW)
    assert context.included[0].predicate == "employer"


def test_output_is_deterministic(store):
    a = assemble("Where do I live?", store.all(), at=NOW).text
    b = assemble("Where do I live?", store.all(), at=NOW).text
    assert a == b


# -- budget --------------------------------------------------------------


def test_budget_is_never_exceeded(store):
    turns = [Turn("user", f"message number {i} " + "filler " * 40) for i in range(20)]
    context = assemble(
        "Where do I live?", store.all(), turns=turns, at=NOW, budget=200
    )
    assert context.tokens <= 200
    assert not context.over_budget


def test_dropped_items_are_reported_not_silently_cut(store):
    turns = [Turn("user", "x " * 200) for _ in range(10)]
    context = assemble("Where do I live?", store.all(), turns=turns, at=NOW, budget=60)
    assert context.dropped_turns > 0
    assert context.included, "the current fact must survive a tight budget"

    for memory in context.dropped:
        assert memory.value not in context.text


def test_newest_turns_survive_a_cut(store):
    turns = [
        Turn("user", "oldest " + "y " * 60),
        Turn("assistant", "middle " + "y " * 60),
        Turn("user", "newest"),
    ]
    context = assemble("hi", store.all(), turns=turns, at=NOW, budget=45)
    assert "newest" in context.text
    assert "oldest" not in context.text
    assert context.dropped_turns == 2


def test_an_impossible_budget_is_flagged_not_hidden():
    context = assemble("a question that is itself long " + "z " * 100, [], budget=10)
    assert context.over_budget is True


def test_empty_store_says_so():
    context = assemble("anything?", [], at=NOW)
    assert "(no relevant memories)" in context.text
    assert context.included == []


# -- token counting ------------------------------------------------------


def test_approx_counter_treats_cjk_per_character():
    counter = ApproxCounter()
    assert counter.count("北京") == 2
    assert counter.count("Beijing") == 1
    assert counter.count("") == 0


def test_approx_counter_handles_mixed_text():
    counter = ApproxCounter()
    assert counter.count("我住在 Beijing") == 4


def test_injected_counter_controls_the_budget(store):
    class Everything:
        def count(self, text: str) -> int:
            return 10_000

    context = assemble("Where do I live?", store.all(), at=NOW, budget=500, counter=Everything())
    assert context.over_budget is True
    assert context.included == []
    assert len(context.dropped) >= 1


# -- rendering -----------------------------------------------------------


def test_open_interval_is_rendered_as_since(store):
    context = assemble("Where do I live?", store.all(), at=NOW)
    assert "residence: Shanghai (since " in context.text
    assert "to None" not in context.text
