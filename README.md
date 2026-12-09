# chronomem

A cross-session memory layer for AI agents, built around **explicit temporal validity** instead of
append-only fact accumulation.

Most memory frameworks (mem0, Zep, LangMem) answer *"what do I know about the user?"*. They do not
answer *"what did I believe about the user on 2024-03-12?"*, and they cannot tell you that a stored
fact has *stopped being true*. chronomem models every memory as an interval over wall-clock time, so
staleness becomes a queryable property rather than an invisible failure mode.

## Why this exists

mem0's 2026 algorithm moved to single-pass **ADD-only** extraction: memories accumulate and nothing is
ever overwritten. That buys benchmark scores (92.5 on LoCoMo) at the cost of putting every
lifecycle problem on the caller — duplicated paraphrases, contradictory facts, unbounded growth,
and no signal about which memories are stale.

chronomem keeps the append-only shape (nothing is deleted) but adds the missing dimension: **time**.

| | mem0 (ADD-only) | chronomem |
|---|---|---|
| Contradictory facts | both stored, both retrieved | one wins, the other is closed with `valid_to` |
| Restated fact | new row | confidence bump on the existing row, no new row |
| "What did I live in 2023?" | unanswerable | `as_of(ts)` over closed intervals |
| Stale-fact exposure | grows unbounded | bounded by construction |
| Forgetting | manual delete | confidence/idle decay policy |

## Model

A memory is a row in a *slot* (the address of a single-valued attribute) covering the half-open
interval `[valid_from, valid_to)`. `valid_to IS NULL` means "still believed true" — it is not the
same as "true forever", it is "not yet closed".

```
slot: user::residence

  2023-01-01 ┌────────── Guangzhou ──────────┐ 2023-01-31
  2023-01-31 ├─────────── Beijing ───────────┤ 2023-04-01
  2023-04-01 ├─────────── Shanghai ────▶      │ (open)
```

`current()` reads the head of each slot; `as_of(t)` reads whatever covered `t`; `timeline(slot)`
returns the full audit trail.

## Write path

```
CandidateFact ──▶ slot lookup ──▶ Judge (LLM or rules) ──▶ plan_resolution ──▶ store invariants
                                        │                        │
                                        │                        └─ confirm / supersede / insert+clamp
                                        └─ duplicate | refines | contradicts | unrelated
```

The split is deliberate: **the model judges meaning, the code enforces arithmetic.** Model output can
never produce an inverted interval, a double-superseded row, or two open windows in one slot.

Resolution rules:

- **duplicate** — same slot, near-identical value → bump confidence, refresh `last_confirmed_at`,
  no new row.
- **newer contradiction/refinement** — close the incumbent at the candidate's `valid_from`, insert
  the new assertion with `supersedes` pointing at it.
- **backfill** (candidate predates the incumbent) — insert as a predecessor, clamped to the earliest
  later-starting assertion in the slot so it cannot straddle several historical windows.
- **occupied instant** — a backfill whose instant is already claimed raises, rather than silently
  rewriting history.

## Invariants

Enforced twice — in `InMemoryStore` and in Postgres — so the property is stated where a reviewer can
find it:

1. One slot holds at most one assertion per instant (`EXCLUDE USING gist` over `slot =` and
   `tstzrange(valid_from, valid_to) &&`).
2. `valid_to >= valid_from`.
3. A superseded row is immutable; only `ACTIVE` rows can be closed or confirmed.
4. Plans are applied atomically — a rejected plan leaves no partial state.

## Status

Implemented and tested: temporal model, slot normalisation with predicate folding, rule-based judge,
four-branch conflict resolution (including backfill clamping), invariant enforcement in **both** an
in-memory store and a Postgres store, temporal retrieval on both backends, forgetting policy.

The same contract suite runs against both stores — 19 tests, parametrised across backends:

```
tests/test_writer.py[memory] ........
tests/test_writer.py[postgres] ........
tests/test_pg_retrieval.py ...........  (SQL path only)
```

Both implementations raise the *same* exception types for the same violations. Postgres driver
errors (`ExclusionViolation`, `CheckViolation`) are translated into `InvariantViolation`, so no
caller has to branch on which backend it is talking to.

Postgres is not required to use the project. `schema.sql` needs only `btree_gist`, and stores
embeddings as `real[]` with a `cosine_distance()` function; `schema_pgvector.sql` is the optional
HNSW path for a server that has pgvector installed.

Not yet built — this is the roadmap, not the claim:

- [x] Postgres store on the same contract (`schema.sql`: GIST exclusion constraint, GIN tsvector)
- [ ] LLM judge with a slot-scoped prompt and structured-output verdicts
- [ ] Hybrid retrieval (vector + BM25 + slot/entity prior) on top of `current()` / `as_of()`
- [ ] Context assembler: pack prompt + recent turns + retrieved memories under a token budget
- [ ] MCP server so the layer can be attached to Cursor / Claude Code
- [ ] Evaluation on LoCoMo and LongMemEval, with ablation over each of the four resolution branches

## Evaluation plan

The benchmark table is the point of the project, so it starts empty and gets filled:

| Configuration | LoCoMo | LongMemEval | knowledge-update subset | stale-fact rate ↓ | tokens/query | p95 latency |
|---|---|---|---|---|---|---|
| ADD-only baseline | — | — | — | — | — | — |
| + temporal validity | — | — | — | — | — | — |
| + conflict detection | — | — | — | — | — | — |
| + context assembler | — | — | — | — | — | — |

## Layout

```
src/chronomem/models.py         Memory / CandidateFact, interval membership
src/chronomem/slots.py          slot addressing, predicate synonym folding
src/chronomem/conflict.py       relation -> mutation plan, four resolution branches
src/chronomem/store.py          store contract, in-memory impl, invariants, decay policy
src/chronomem/pg_store.py       Postgres impl on the same contract
src/chronomem/retrieval.py      current / as_of / timeline
src/chronomem/writer.py         orchestration, rule-based judge
src/chronomem/schema.sql        Postgres schema: GIST exclusion, GIN tsvector, cosine fn
src/chronomem/schema_pgvector.sql  optional pgvector / HNSW upgrade
```

## Run

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv -e '.[dev,postgres]'

# In-memory only
.venv/Scripts/python -m pytest

# Both backends: point at a database with schema.sql already applied
$env:CHRONOMEM_TEST_DSN = 'postgresql://user:pass@localhost:5432/chronomem_test'
.venv/Scripts/python -m pytest
```

Applying the schema:

```bash
psql -d chronomem_test -v ON_ERROR_STOP=1 -f src/chronomem/schema.sql
```

Contract tests run against Postgres only when `CHRONOMEM_TEST_DSN` is set, so the suite still works
offline. Each test truncates the table first, so always point it at a throwaway database.
