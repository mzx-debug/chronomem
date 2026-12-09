"""Postgres-backed store.

Same contract as ``InMemoryStore``, but every invariant is delegated to the
schema instead of re-implemented in Python. The point of the paired contract
tests is that both backends must satisfy identical behaviour, so a divergence
between the two shows up as a test failure rather than a production surprise.

psycopg is imported lazily so the package stays usable without the extra.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from .conflict import (
    ConfirmMemory,
    InsertMemory,
    ResolutionPlan,
    ResolutionError,
    SupersedeMemory,
)
from .models import Memory, SourceRef
from .store import InvariantViolation

_INSERT_SQL = """
INSERT INTO memory (
    id, slot, subject, predicate, value, kind, status, confidence,
    valid_from, valid_to, supersedes, entities, source,
    created_at, last_confirmed_at
) VALUES (
    %(id)s, %(slot)s, %(subject)s, %(predicate)s, %(value)s,
    %(kind)s::memory_kind, %(status)s::memory_status, %(confidence)s,
    %(valid_from)s, %(valid_to)s, %(supersedes)s, %(entities)s,
    %(source)s::jsonb, %(created_at)s, %(last_confirmed_at)s
)
"""

_SELECT_COLUMNS = """
id, slot, subject, predicate, value, kind, status, confidence,
valid_from, valid_to, supersedes, entities, source, created_at, last_confirmed_at
"""


class PgStore:
    def __init__(self, dsn: str) -> None:
        try:
            import psycopg  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on install
            raise ImportError(
                "PgStore requires psycopg: pip install 'chronomem[postgres]'"
            ) from exc
        self.dsn = dsn

    # -- connection helpers ---------------------------------------------

    def _connect(self):
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(self.dsn, row_factory=dict_row)

    # -- reads ----------------------------------------------------------

    def get(self, memory_id: UUID) -> Memory | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM memory WHERE id = %s", (memory_id,)
            ).fetchone()
        return _to_memory(row) if row else None

    def all(self) -> list[Memory]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM memory ORDER BY valid_from"
            ).fetchall()
        return [_to_memory(r) for r in rows]

    def find_candidates(self, slot: str, limit: int = 5) -> list[Memory]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM memory "
                "WHERE slot = %s ORDER BY valid_from DESC LIMIT %s",
                (slot, limit),
            ).fetchall()
        return [_to_memory(r) for r in rows]

    def current(self) -> list[Memory]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM current_memory ORDER BY valid_from"
            ).fetchall()
        return [_to_memory(r) for r in rows]

    def as_of(self, at: Any) -> list[Memory]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM memory_as_of(%s) ORDER BY valid_from",
                (at,),
            ).fetchall()
        return [_to_memory(r) for r in rows]

    # -- writes ---------------------------------------------------------

    def apply(self, plan: ResolutionPlan) -> None:
        from psycopg import errors

        try:
            with self._connect() as conn:
                # One transaction: a rejected plan rolls back entirely, which is
                # the same guarantee InMemoryStore gets from its shadow copy.
                with conn.transaction():
                    for action in plan.actions:
                        if isinstance(action, InsertMemory):
                            conn.execute(_INSERT_SQL, _insert_params(action.memory))
                        elif isinstance(action, SupersedeMemory):
                            cur = conn.execute(
                                "UPDATE memory SET valid_to = LEAST(%s, valid_to), status = 'superseded' "
                                "WHERE id = %s AND status = 'active'",
                                (action.at, action.target_id),
                            )
                            if cur.rowcount == 0:
                                raise ResolutionError(
                                    f"cannot supersede {action.target_id}: "
                                    "unknown or already closed"
                                )
                        elif isinstance(action, ConfirmMemory):
                            cur = conn.execute(
                                "UPDATE memory SET confidence = %s, "
                                "last_confirmed_at = GREATEST(last_confirmed_at, %s) "
                                "WHERE id = %s",
                                (action.confidence, action.at, action.target_id),
                            )
                            if cur.rowcount == 0:
                                raise ResolutionError(f"cannot confirm unknown {action.target_id}")
                        else:  # pragma: no cover - exhaustive by construction
                            raise ResolutionError(f"unknown action {action!r}")
        except errors.ExclusionViolation as exc:
            # Translate driver errors into the store contract's own vocabulary
            # so callers never branch on "which backend am I talking to".
            raise InvariantViolation(f"overlapping assertion in slot: {_diag_text(exc)}") from exc
        except errors.CheckViolation as exc:
            raise InvariantViolation(f"temporal constraint violated: {_diag_text(exc)}") from exc
        except errors.ForeignKeyViolation as exc:
            raise ResolutionError(f"dangling supersedes reference: {_diag_text(exc)}") from exc

    def reset(self) -> None:
        """Drop all rows. Test/dev helper, not part of the MemoryStore contract."""
        with self._connect() as conn:
            conn.execute("TRUNCATE memory")


def _diag_text(exc: Exception) -> str:
    """Best-effort human-readable Postgres diagnostic across driver versions."""
    diag = getattr(exc, "diag", None)
    if diag is not None:
        for attr in ("message_detail", "message_primary"):
            value = getattr(diag, attr, None)
            if value:
                return str(value)
    return str(exc)


def _insert_params(memory: Memory) -> dict[str, Any]:
    import json

    return {
        "id": memory.id,
        "slot": memory.slot,
        "subject": memory.subject,
        "predicate": memory.predicate,
        "value": memory.value,
        "kind": str(memory.kind),
        "status": str(memory.status),
        "confidence": memory.confidence,
        "valid_from": memory.valid_from,
        "valid_to": memory.valid_to,
        "supersedes": memory.supersedes,
        "entities": memory.entities,
        "source": json.dumps(memory.source.model_dump(mode="json")),
        "created_at": memory.created_at,
        "last_confirmed_at": memory.last_confirmed_at,
    }


def _to_memory(row: dict[str, Any]) -> Memory:
    return Memory(
        id=row["id"],
        slot=row["slot"],
        subject=row["subject"],
        predicate=row["predicate"],
        value=row["value"],
        kind=row["kind"],
        status=row["status"],
        confidence=row["confidence"],
        valid_from=row["valid_from"],
        valid_to=row["valid_to"],
        supersedes=row["supersedes"],
        entities=row["entities"] or [],
        source=SourceRef(**row["source"]),
        created_at=row["created_at"],
        last_confirmed_at=row["last_confirmed_at"],
    )
