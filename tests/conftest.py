"""Shared fixtures.

The ``store`` fixture is parametrised over both backends so a single test suite
proves the in-memory and Postgres implementations agree. Postgres is skipped
when ``CHRONOMEM_TEST_DSN`` is not set, so the suite stays runnable offline.
"""

from __future__ import annotations

import os

import pytest

from chronomem import InMemoryStore, MemoryWriter, RuleBasedJudge
from chronomem.pg_store import PgStore


@pytest.fixture(params=["memory", "postgres"])
def store(request):
    if request.param == "postgres":
        dsn = os.getenv("CHRONOMEM_TEST_DSN")
        if not dsn:
            pytest.skip("CHRONOMEM_TEST_DSN not set; skipping Postgres contract tests")
        pg = PgStore(dsn)
        pg.reset()
        return pg
    return InMemoryStore()


@pytest.fixture()
def writer(store) -> MemoryWriter:
    return MemoryWriter(store, RuleBasedJudge())
