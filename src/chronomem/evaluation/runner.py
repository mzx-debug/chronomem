"""The benchmark runner: accuracy, stale-fact rate, context size.

Metrics are ground-truth based, not self-reported: for a given slot and instant
there is exactly one true value, so a context item is *stale* when its value
differs from that truth. A system that stuffs its context with superseded facts
scores badly even when its final answer happens to be right, because the model
downstream still has to ignore the contradiction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .scenarios import Scenario
from .strategies import (
    AppendOnly,
    AppendOnlyBounded,
    AppendOnlyTimestamped,
    RecencyWindow,
    Strategy,
    TemporalStore,
)


@dataclass
class CaseResult:
    scenario: str
    query: str
    expected: str | None
    predicted: str | None
    context_items: int
    stale_items: int

    @property
    def correct(self) -> bool:
        return self.predicted == self.expected


@dataclass
class Report:
    strategy: str
    cases: list[CaseResult] = field(default_factory=list)
    rows_stored: int = 0

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def correct(self) -> int:
        return sum(1 for c in self.cases if c.correct)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def stale_rate(self) -> float:
        items = sum(c.context_items for c in self.cases)
        stale = sum(c.stale_items for c in self.cases)
        return stale / items if items else 0.0

    @property
    def avg_context(self) -> float:
        return sum(c.context_items for c in self.cases) / self.total if self.total else 0.0


def evaluate(
    factory: Callable[[], Strategy],
    scenarios: list[Scenario],
) -> Report:
    strategy = factory()
    report = Report(strategy=strategy.name)

    for scenario in scenarios:
        for change in scenario.ordered_changes():
            strategy.ingest(change)

        for query in scenario.queries:
            context = strategy.context(query)
            predicted = strategy.answer(query)
            report.cases.append(
                CaseResult(
                    scenario=scenario.name,
                    query=query.label or f"{query.slot}@{query.at.date()}",
                    expected=query.expected,
                    predicted=predicted,
                    context_items=len(context),
                    # Every context item whose value is not the truth at that instant.
                    stale_items=sum(1 for item in context if item.value != query.expected),
                )
            )

        if isinstance(strategy, TemporalStore):
            report.rows_stored += strategy.rows_stored()
            strategy.store.reset()
        else:
            report.rows_stored += len(strategy.rows)
            strategy.rows.clear()

    return report


DEFAULT_STRATEGIES: list[tuple[str, Callable[[], Strategy]]] = [
    ("append-only", AppendOnly),
    ("append-only+time", AppendOnlyTimestamped),
    ("append-only+end", AppendOnlyBounded),
    ("recency-3", lambda: RecencyWindow(3)),
    ("chronomem", TemporalStore),
]
