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

## Model layer

Two model-backed components, both on swap-able protocols and both testable offline.

**Extractor** (`extract.py`) turns one conversation turn into `CandidateFact`s. It is deliberately
conservative: it proposes, it never writes. If the model will not produce valid JSON after one retry,
the extractor returns an empty list — losing one turn's memories is acceptable, writing half-parsed
garbage is not.

**Judge** (`judge.py`) classifies a candidate against the assertions already in its slot: `duplicate`,
`refines`, `contradicts`, or `unrelated`.

The prompt tells the model two things it must *not* do: decide which assertion wins, and reason about
which timestamp is larger. It reports a relation and a target id; `plan_resolution` performs the
ordering. A model that misunderstands time therefore produces a worse answer, never a corrupted
store. Every returned target id is checked against the candidate set — a hallucinated id degrades to
`unrelated` instead of silently overwriting a real memory.

Failure policy is degrade, not raise: after a failed retry the judge falls back to `RuleBasedJudge`
and annotates the verdict with the reason. Writes keep flowing.

`LLMJudge`/`LLMExtractor` take any `ChatModel`; `OpenAICompatibleChat` is a dependency-free adapter
over `/chat/completions`, so OpenAI, DeepSeek, Qwen, Moonshot, vLLM, LM Studio and Ollama all work
with only a base URL change.

## Status

Implemented and tested: temporal model, slot normalisation with predicate folding, LLM extractor,
LLM judge with retry and rule-based fallback, four-branch conflict resolution (including backfill
clamping), invariant enforcement in **both** an in-memory store and a Postgres store, temporal
retrieval on both backends, forgetting policy.

62 tests. The store contract suite is parametrised across backends, so identical assertions run
against both implementations:

```
tests/test_writer.py[memory] ........      conflict resolution, invariants, backfill clamping
tests/test_writer.py[postgres] ........    the same, against real SQL constraints
tests/test_pg_retrieval.py ............    views and functions only reachable through SQL
tests/test_judge.py ...................    prompt shape, retry, hallucinated-id safety, fallback
tests/test_extract.py .................    schema validation, date handling, failure policy
```

Both implementations raise the *same* exception types for the same violations. Postgres driver
errors (`ExclusionViolation`, `CheckViolation`) are translated into `InvariantViolation`, so no
caller has to branch on which backend it is talking to.

Postgres is not required to use the project. `schema.sql` needs only `btree_gist`, and stores
embeddings as `real[]` with a `cosine_distance()` function; `schema_pgvector.sql` is the optional
HNSW path for a server that has pgvector installed.

Not yet built — this is the roadmap, not the claim:

- [x] Postgres store on the same contract (`schema.sql`: GIST exclusion constraint, GIN tsvector)
- [x] LLM judge with a slot-scoped prompt and structured-output verdicts
- [x] LLM extractor with retry and non-fatal degradation
- [x] Deterministic knowledge-update benchmark with ablation over baselines
- [ ] `valid_to` on candidate facts, so "I left Beijing in December" can be expressed
- [ ] Hybrid retrieval (vector + BM25 + slot/entity prior) on top of `current()` / `as_of()`
- [ ] Context assembler: pack prompt + recent turns + retrieved memories under a token budget
- [ ] MCP server so the layer can be attached to Cursor / Claude Code
- [ ] Evaluation on LoCoMo and LongMemEval, with ablation over each of the four resolution branches

## Evaluation

`scripts/bench.py` runs a deterministic knowledge-update suite: 4 scenarios, 16 queries, no model
call, so the numbers do not move between runs. Facts arrive in the order they were spoken, each
carrying both when it became true and when it was stated.

```
| strategy          | accuracy | stale-fact rate | avg context | rows stored |
| append-only       |   37.5%  |      67.4%      |     2.9     |     16      |
| append-only+time  |  100.0%  |      67.4%      |     2.9     |     16      |
| recency-3         |   37.5%  |      69.4%      |     2.2     |     12      |
| chronomem         |  100.0%  |       0.0%      |     0.9     |     15      |
```

The interesting result is the one that damages the obvious pitch. `append-only+time` — keep every
write, let the reader pick the newest value that predates the query — matches chronomem on accuracy.
With single-valued attributes, totally ordered facts and stated timestamps, "latest timestamp ≤
query" already answers history correctly. Temporal validity is not what buys accuracy here.

What it buys is the other two columns:

- **stale-fact rate 67% → 0%.** The append log hands the downstream model every superseded value;
  chronomem hands it exactly one fact that is true at the query instant. A model that quotes a
  contradicted memory is the failure mode this project targets.
- **context 2.9 → 0.9 items.** Precision, not recall, and it is a 3x cut in prompt tokens.

The naive baselines fail for the expected reason: `append-only` answers with the newest *write*, so
it loses every time-travel query and reports an expired plan as current. `recency-3` loses history
by construction.

Where the gap would widen — and is currently untested because the model does not support it yet —
is a *closing* statement ("I left Beijing in December"). Without `valid_to` on a candidate fact, an
append log has no way to express an open-ended fact that ends, while the store's interval already
can. That is the next lever.

The suite validates its own fixtures: `test_fixtures_match_independent_ground_truth` recomputes
every expected answer from the changes alone, so the benchmark cannot be wrong by construction.

## Evaluation plan

Still to run against public benchmarks:

| Configuration | LoCoMo | LongMemEval | knowledge-update subset | stale-fact rate ↓ | tokens/query | p95 latency |
|---|---|---|---|---|---|---|
| ADD-only baseline | — | — | — | — | — | — |
| + temporal validity | — | — | — | — | — | — |
| + conflict detection | — | — | — | — | — | — |
| + context assembler | — | — | — | — | — | — |

## Verified against a real model

`scripts/live.py` runs the same pipeline against DeepSeek (`deepseek-chat`) over four turns. Real
output after prompt tuning:

```
2023-01-01  "I live in Guangzhou but I'm moving to Beijing in June."
    -> residence=Guangzhou            insert=1 supersede=0
    -> residence=Beijing (June 1)     insert=1 supersede=1
2023-06-02  "OK, all moved. Beijing is great."
    -> residence=Beijing              insert=0 supersede=0     (restatement confirmed)
2024-01-05  "I've relocated to Shanghai for work."
    -> residence=Shanghai             insert=1 supersede=1

timeline
  2023-01-01 .. 2023-06-01  Guangzhou
  2023-06-01 .. 2024-01-05  Beijing
  2024-01-05 .. open        Shanghai

as of 2023-08-01 -> Beijing        current (2024-03-01) -> Shanghai
8 model calls, 0 judge fallbacks, 3511 tokens in / 489 out, 4 memories, 0 deletions
```

Two prompt defects that only live traffic revealed, both now fixed and pinned by tests:

1. The extractor invented a `planned residence` attribute for "moving to Beijing in June". Because
   the plan lived in its own slot, nothing ever superseded it, so a plan that expired in June 2023
   was still reported as current in March 2024 — exactly the stale fact this project exists to
   prevent. Fixed by instructing the extractor to keep the natural attribute and set `valid_from`
   to the announced date; the store's existing ordering then schedules the transition.
2. The first fix over-corrected: telling the model to emit *only* the upcoming value dropped the
   current one, so "where did I live in March 2023" stopped being answerable. The instruction now
   asks for both values with their own `valid_from`, and either ordering is safe because the
   backfill branch clamps whichever arrives second.

Regression test: `test_future_change_is_scheduled_on_the_same_attribute`.

## What it looks like

`scripts/demo.py` runs the whole pipeline offline (scripted model, no API key). Four user turns,
three relocations, one restatement:

```
2023-01-01  [t1]  I live in Guangzhou.
    -> write user::residence: 'Guangzhou' (insert=1, supersede=0)
2023-06-01  [t2]  I just moved to Beijing.
    -> write user::residence: 'Beijing'   (insert=1, supersede=1)
2024-01-01  [t3]  I'm in Shanghai now.
    -> write user::residence: 'Shanghai'  (insert=1, supersede=1)

timeline for user::residence
  2023-01-01 .. 2023-06-01  Guangzhou  confidence=0.80  (closed)
  2023-06-01 .. 2024-01-01  Beijing    confidence=0.85  (closed)
  2024-01-01 .. open        Shanghai   confidence=0.90

current state
  user::residence = 'Shanghai'

as of 2023-08-01
  user::residence = 'Beijing'

re-stating the same fact (idempotence)
    -> 0 insert(s), 0 supersede(s)
```

Four memories, zero rows deleted, and the 2023 answer is still recoverable.

## Layout

```
src/chronomem/models.py         Memory / CandidateFact, interval membership
src/chronomem/slots.py          slot addressing, predicate synonym folding
src/chronomem/conflict.py       relation -> mutation plan, four resolution branches
src/chronomem/store.py          store contract, in-memory impl, invariants, decay policy
src/chronomem/pg_store.py       Postgres impl on the same contract
src/chronomem/retrieval.py      current / as_of / timeline
src/chronomem/extract.py        turn -> CandidateFacts, validated and capped
src/chronomem/judge.py          relation classification, LLM + rule-based + fallback
src/chronomem/llm.py            dependency-free OpenAI-compatible chat adapter
src/chronomem/writer.py         orchestration: lookup -> judge -> plan -> apply
src/chronomem/schema.sql        Postgres schema: GIST exclusion, GIN tsvector, cosine fn
src/chronomem/schema_pgvector.sql  optional pgvector / HNSW upgrade
scripts/demo.py                 offline pipeline walkthrough, no API key needed
scripts/live.py                 same pipeline against a real model
scripts/bench.py                knowledge-update benchmark, deterministic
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
