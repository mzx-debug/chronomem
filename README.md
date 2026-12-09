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
four-branch conflict resolution (including backfill clamping), in-memory store with invariant
enforcement, temporal retrieval, forgetting policy.

```
tests/test_writer.py .......... 9 passed
```

Not yet built — this is the roadmap, not the claim:

- [ ] Postgres store on the same contract (`schema.sql` with `pgvector`, GIN tsvector, GIST exclusion)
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
src/chronomem/models.py      Memory / CandidateFact, interval membership
src/chronomem/slots.py       slot addressing, predicate synonym folding
src/chronomem/conflict.py    relation -> mutation plan, four resolution branches
src/chronomem/store.py       store contract, in-memory impl, invariants, decay policy
src/chronomem/retrieval.py   current / as_of / timeline
src/chronomem/writer.py      orchestration, rule-based judge
src/chronomem/schema.sql     Postgres schema mirroring the invariants
```

## Run

```bash
uv run --with pytest --with pydantic pytest
```
