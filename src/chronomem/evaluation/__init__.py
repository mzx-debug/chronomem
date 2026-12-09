"""Deterministic evaluation harness for knowledge-update memory."""

from .runner import DEFAULT_STRATEGIES, CaseResult, Report, evaluate
from .scenarios import Change, Query, Scenario, scenarios
from .strategies import (
    AppendOnly,
    AppendOnlyBounded,
    AppendOnlyTimestamped,
    RecencyWindow,
    TemporalStore,
)

__all__ = [
    "Change",
    "Query",
    "Scenario",
    "scenarios",
    "AppendOnly",
    "AppendOnlyBounded",
    "AppendOnlyTimestamped",
    "RecencyWindow",
    "TemporalStore",
    "evaluate",
    "Report",
    "CaseResult",
    "DEFAULT_STRATEGIES",
]
