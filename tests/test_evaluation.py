"""Tests for the evaluation harness itself.

A benchmark that measures the wrong thing is worse than no benchmark, so the
fixtures are validated against independently computed ground truth, and the
headline claims are pinned so a regression in the store shows up as a metric
regression rather than a silent "still looks fine".
"""

from __future__ import annotations

import pytest

from chronomem.evaluation import (
    AppendOnly,
    AppendOnlyTimestamped,
    RecencyWindow,
    TemporalStore,
    evaluate,
    scenarios,
)


def truth_at(scenario, query) -> str | None:
    """Ground truth derived from the changes, independently of the stores."""
    relevant = [
        c for c in scenario.changes
        if c.slot == query.slot and c.at <= query.at
    ]
    if not relevant:
        return None
    return max(relevant, key=lambda c: c.at).value


@pytest.mark.parametrize("scenario", scenarios(), ids=lambda s: s.name)
def test_fixtures_match_independent_ground_truth(scenario):
    """If a fixture's expected answer does not follow from its own changes, the
    benchmark is wrong by construction and every number below is meaningless."""
    for query in scenario.queries:
        assert query.expected == truth_at(scenario, query), (
            f"{scenario.name}: query {query.label!r} expects {query.expected!r} "
            f"but the changes imply {truth_at(scenario, query)!r}"
        )


def test_chronomem_answers_every_query_correctly():
    report = evaluate(TemporalStore, scenarios())
    assert report.accuracy == 1.0
    assert [c for c in report.cases if not c.correct] == []


def test_chronomem_never_shows_a_stale_fact():
    report = evaluate(TemporalStore, scenarios())
    assert report.stale_rate == 0.0


def test_naive_append_only_is_much_worse():
    report = evaluate(AppendOnly, scenarios())
    assert report.accuracy < 0.5, "ignoring timestamps must lose time-travel queries"


def test_timestamp_aware_baseline_matches_accuracy():
    """The honest finding: a careful reader over an append log answers history
    correctly. The temporal store has to justify itself elsewhere — on context
    precision — and that is what the next test pins."""
    strong = evaluate(AppendOnlyTimestamped, scenarios())
    temporal = evaluate(TemporalStore, scenarios())
    assert strong.accuracy == temporal.accuracy == 1.0


def test_temporal_store_context_is_precise_and_small():
    strong = evaluate(AppendOnlyTimestamped, scenarios())
    temporal = evaluate(TemporalStore, scenarios())

    assert strong.stale_rate > 0.6, "an append log carries every superseded value"
    assert temporal.stale_rate == 0.0
    assert temporal.avg_context < strong.avg_context / 2


def test_recency_window_cannot_time_travel():
    report = evaluate(lambda: RecencyWindow(3), scenarios())
    assert report.accuracy < 0.5


def test_restatement_does_not_create_competing_rows():
    scenario = next(s for s in scenarios() if s.name == "restatement")

    append = evaluate(AppendOnly, [scenario])
    temporal = evaluate(TemporalStore, [scenario])

    assert append.rows_stored == 4
    assert temporal.rows_stored == 3, "the repeated value must be folded, not appended"


def test_stale_metric_counts_ground_truth_mismatches():
    scenario = next(s for s in scenarios() if s.name == "late_correction")
    report = evaluate(AppendOnlyTimestamped, [scenario])

    for case in report.cases:
        assert case.stale_items <= case.context_items
    assert report.stale_rate > 0.0


def test_report_handles_zero_cases():
    report = evaluate(TemporalStore, [])
    assert report.total == 0
    assert report.accuracy == 0.0
    assert report.stale_rate == 0.0
