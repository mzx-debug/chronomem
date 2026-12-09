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
  no new row. If the restatement also supplies an end date, the incumbent is closed there instead:
  "I live in Beijing until December" is new information.
- **newer contradiction/refinement** — close the incumbent at the candidate's `valid_from`, insert
  the new assertion with `supersedes` pointing at it.
- **backfill** (candidate predates the incumbent) — insert as a predecessor, clamped to the earliest
  later-starting assertion in the slot so it cannot straddle several historical windows.
- **stated end** — `valid_to` is honoured, but truncated at the next assertion: a claim cannot run
  past the fact that replaced it.
- **occupied instant** — a claim whose start falls inside an existing interval raises, rather than
  silently rewriting history.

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

## Resolving *when* the question is about

A temporal store answers "where did I live in August 2023" only if something turns those words into
an instant (`temporal.py`). Same division as elsewhere: the model may interpret language, the code
owns arithmetic.

```python
ref = resolve_reference("Where did I live before I moved to Shanghai?", now=today, anchors=memories)
assemble(question, memories, at=ref.at, budget=400)
```

`RuleBasedResolver` handles the phrasings that transcripts actually contain — absolute dates
(`2023-08-15`, `in August 2023`, `in 2023`, `我2023年8月`), relative ones (`now`, `last year`,
`two years ago`, `去年`, `前年`, `上个月`), and event anchors (`before I moved to Shanghai`, resolved
against stored intervals). It reports a **confidence**, and low confidence is meaningful: it means
"no time reference found, assuming now" rather than a guess dressed up as an answer.

`LLMResolver` wraps it for the vague cases ("which place was that?"). It skips the model entirely
when the rules already resolved an explicit date — paying a model to parse a regex is both wasteful
and less reliable — and validates anything the model returns: a date before 1900 or more than 50
years ahead is discarded and the rule answer is used. Retries once, then falls back, exactly like
the judge.

The gap this leaves is deliberate and documented: `before I moved` matches on the stored value, so
it works when the phrasing names a city the store knows. Pronoun-heavy references ("the place
before that") are exactly what the model path is for, and exactly where it is least reliable.

## Context assembly

Storing an interval is half the job; the other half is handing the reader something it can act on
(`context.py`).

```python
ctx = assemble("Where do I live now?", store.all(), at=when, budget=120)
print(ctx.text)
```

```
Reference time: 2024-03-01
Question: Where do I live now?
What is true at 2024-03-01:
- residence: Berlin (2024-02-01 to 2024-06-01)
```

Four decisions, each of which was a bug before it was a decision:

1. **The reference instant is part of the text.** Without it a reader cannot tell whether a
   half-open interval covers "now", and every temporal question silently collapses to "I don't
   know". This is not obvious until you watch a model fail exactly that way.
2. **Only facts that hold at that instant are included.** History is opt-in (`include_history`),
   capped at one predecessor per slot, and rendered under "Earlier, no longer true" with its closed
   interval, so a reader can never mistake it for current.
3. **The budget is enforced deterministically.** Fixed ordering — query-matched facts first, then
   by confidence, then by slot — so the same inputs always give the same prompt. Items that do not
   fit are *dropped and reported*, never cut mid-fact.
4. **Token counts are pluggable.** The default is dependency-free: CJK characters count as one
   token, other tokens as one word. Inject a real tokenizer when exact budgets matter.

Ordering by query relevance is a cheap stand-in for proper retrieval (token overlap over slot,
value and entities); it is the seam where hybrid retrieval will plug in.

## Status

Implemented and tested: temporal model, slot normalisation with predicate folding, LLM extractor,
LLM judge with retry and rule-based fallback, four-branch conflict resolution (including backfill
clamping), stated and inferred interval ends, invariant enforcement in **both** an in-memory store
and a Postgres store, temporal retrieval on both backends, temporal reference resolution (rules plus
validated model fallback), context assembly under a token budget, an MCP server over stdio with
persistence, forgetting policy.

146 tests. The store contract suite is parametrised across backends, so identical assertions run
against both implementations:

```
tests/test_writer.py[memory] ........      conflict resolution, invariants, backfill clamping
tests/test_writer.py[postgres] ........    the same, against real SQL constraints
tests/test_valid_to.py ...............    stated ends, clamping, gaps, inverted-interval guards
tests/test_temporal.py ...............    date parsing, relative phrases, anchor events, guards
tests/test_context.py ................    budget discipline, no stale facts, newest turns kept
tests/test_mcp_server.py .............    JSON-RPC, tool contracts, persistence, real pipe transport
tests/test_pg_retrieval.py ............    views and functions only reachable through SQL
tests/test_judge.py ...................    prompt shape, retry, hallucinated-id safety, fallback
tests/test_extract.py .................    schema validation, date handling, failure policy
tests/test_evaluation.py ..............    the benchmark validates its own fixtures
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
- [x] `valid_to` on candidate facts, so "I left Beijing in December" can be expressed
- [ ] Hybrid retrieval (vector + BM25 + slot/entity prior) on top of `current()` / `as_of()`
- [x] Context assembler: pack prompt + recent turns + retrieved memories under a token budget
- [x] Temporal reference resolution: question -> instant, rules + validated model fallback
- [x] MCP server so the layer can be attached to Cursor / Claude Code
- [ ] Evaluation on LoCoMo and LongMemEval, with ablation over each of the four resolution branches

## MCP server

`chronomem.mcp_server` exposes the layer as four tools over the MCP stdio transport, so Cursor,
Claude Code or any MCP client can call it directly.

```
memory_write      record an utterance (extracted by the model) or explicit facts
memory_recall     facts true at the instant the question is about, within a token budget
memory_timeline   full audit history for one attribute
memory_stats      attributes, row counts, open vs closed intervals
```

Register it with a client:

```json
{
  "mcpServers": {
    "chronomem": {
      "command": "G:/Projects/chronomem/.venv/Scripts/python.exe",
      "args": ["-m", "chronomem.mcp_server"],
      "env": {
        "CHRONOMEM_API_KEY": "...",
        "CHRONOMEM_MODEL": "deepseek-chat",
        "CHRONOMEM_BASE_URL": "https://api.deepseek.com/v1",
        "CHRONOMEM_STATE": "C:/Users/me/.chronomem/memory.json"
      }
    }
  }
}
```

No API key is required to start: without one the server still answers `memory_recall`,
`memory_timeline` and `memory_stats`, and accepts explicit `facts` in `memory_write`. Only extracting
raw text needs a model, and asking for it without one returns a message saying so rather than failing
the session.

State lives in Postgres when `CHRONOMEM_DSN` is set, otherwise in a JSON snapshot at
`CHRONOMEM_STATE` (default `~/.chronomem/memory.json`), written atomically after every accepted
write.

The transport is newline-delimited JSON-RPC 2.0 implemented here without an SDK. That keeps the
install to `pydantic` alone — the same reason `llm.py` speaks HTTP with the standard library
instead of pulling in an OpenAI client. Two protocol details that are easy to get wrong and are
pinned by tests: stdout carries protocol messages and nothing else, and a notification gets no
reply.

A real round trip over pipes, with DeepSeek extracting the facts:

```
-> initialize                      {"protocolVersion":"2024-11-05","serverInfo":{"name":"chronomem"}}
-> memory_write "I live in Guangzhou but I'm moving to Beijing in June."
   <- user::residence = 'Guangzhou' (insert=1, supersede=0)
   <- user::residence = 'Beijing'   (insert=1, supersede=1)
-> memory_write "I have relocated to Shanghai for work."
   <- user::residence = 'Shanghai'  (insert=1, supersede=1)
-> memory_timeline user::residence
   <- Guangzhou [2023-01-01 .. 2023-06-01] (closed)
   <- Beijing   [2023-06-01 .. 2024-01-05] (closed)
   <- Shanghai  [2024-01-05 .. open]
```

## Evaluation

`scripts/bench.py` runs a deterministic knowledge-update suite: 6 scenarios, 21 queries, no model
call, so the numbers do not move between runs. Facts arrive in the order they were spoken, each
carrying when it became true, when it was said, and — where the speaker gave one — when it stopped.

```
| strategy          | accuracy | stale-fact rate | avg context | rows stored |
| append-only       |   38.1%  |      66.7%      |     2.6     |     19      |
| append-only+time  |   90.5%  |      66.7%      |     2.6     |     19      |
| append-only+end   |  100.0%  |      66.7%      |     2.6     |     19      |
| recency-3         |   38.1%  |      68.2%      |     2.1     |     15      |
| chronomem         |  100.0%  |       0.0%      |     0.8     |     18      |
```

The three baselines are a ladder, and where each one breaks is the useful part.

`append-only` (38.1%) answers with the newest *write*, so it loses every time-travel query and
reports an expired plan as current. That is the shape of most "store the memory, retrieve by
similarity" products.

`append-only+time` (90.5%) keeps the timestamps the user actually stated and reads the latest one
that predates the query. This is the fair strong baseline, and it recovers almost everything — but
it cannot answer a fact that *ended*, so it fails the expired-fact scenario and reports a stale
value where the truthful answer is "I don't know".

`append-only+end` (100%) adds a column for end dates. Accuracy converges: once you can represent
``[valid_from, valid_to)``, "latest interval covering the query" is the right rule, and the store's
interval arithmetic is not doing anything extra.

So the honest claim is narrower than the obvious pitch, and more defensible:

- **Accuracy is won by the data model, not by the engine.** Any store that records ends can answer
  history. The gap between 90.5% and 100% is one column.
- **What the store adds is precision.** 66.7% → 0% of the context handed to the downstream model is
  false at the query instant, and 2.6 → 0.8 items. A memory layer whose context contains
  contradictions relies on the reader to notice them.
- **What no baseline adds is enforcement.** chronomem refuses plans that would overlap, invert an
  interval, or rewrite a closed row. `append-only+end` will happily store two contradictory open
  facts about the same instant if the caller asks. The write path still needs the LLM judge for
  meaning, but the intervals are arithmetic, and arithmetic does not negotiate.

The suite validates its own fixtures: `test_fixtures_match_independent_ground_truth` recomputes
every expected answer from the changes alone, so the benchmark cannot be wrong by construction.

## Evaluation plan

Public benchmarks, still to run. `LoCoMo` (Maharana et al., 2024) is 50+ very long conversations,
~300 turns and 9K tokens each across up to 35 sessions, with a temporal-reasoning QA category and
an adversarial category for unanswerable questions. `LongMemEval` (Wu et al., ICLR 2025) is 500
curated questions over five abilities the design map onto directly: information extraction,
multi-session reasoning, **temporal reasoning**, **knowledge updates**, and **abstention**.

| Configuration | LoCoMo | LongMemEval | knowledge-update subset | stale-fact rate ↓ | tokens/query | p95 latency |
|---|---|---|---|---|---|---|
| ADD-only baseline | — | — | — | — | — | — |
| + temporal validity | — | — | — | — | — | — |
| + conflict detection | — | — | — | — | — | — |
| + context assembler | — | — | — | — | — | — |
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
2024-02-01  "I'm in Berlin on a work stint until June, then back to Shanghai."
    -> residence=Berlin (until 06-01) insert=1 supersede=1
    -> residence=Shanghai (from 06-01) insert=1 supersede=1

timeline
  2023-01-01 .. 2023-06-01  Guangzhou
  2023-06-01 .. 2024-01-05  Beijing
  2024-01-05 .. 2024-02-01  Shanghai
  2024-02-01 .. 2024-06-01  Berlin
  2024-06-01 .. open        Shanghai

as of 2023-08-01 -> Beijing        current (2024-03-01) -> Berlin
11 model calls, 0 judge fallbacks, 5867 tokens in / 768 out, 6 memories, 0 deletions
```

Then the reader, end to end (`scripts/ask.py`). Same store, four questions about four different
instants — each instant resolved from the wording of the question, not from a hardcoded date —
answered by DeepSeek from the assembled context versus from a naive dump of every stored value:

```
question                                   resolved      expected     assembled  naive
Where do I live now?                       2024-03-01    Berlin       OK         XX
Where did I live in August 2023?           2023-08-15    Beijing      OK         XX
Where will I live in July 2024?            2024-07-15    Shanghai     OK         XX
Which city was I in during December 2021?  2021-12-15    I don't know OK         OK

assembled 4/4   naive 1/4
```

The naive dump is every value ever stored with no dates, which is what an append-only memory layer
hands a model. It abstains on all three answerable questions: with five contradictory residence
values and no intervals, there is nothing to reason from. The assembled context answers all three
and still abstains on the one that is genuinely unanswerable.

One sentence produced two bounded facts here — the stint and the return — and the model inferred
both dates from "until June, then back to Shanghai". Nothing in the pipeline special-cases that
phrasing; the extractor emitted `valid_to` and `valid_from`, the judge saw two contradicting
assertions on one slot, and the store did the arithmetic.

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
src/chronomem/temporal.py       question -> instant: rules, model fallback, guards
src/chronomem/context.py        prompt assembly: budget, precision, reference time
src/chronomem/mcp_server.py     MCP stdio server: JSON-RPC, tools, JSON persistence
src/chronomem/extract.py        turn -> CandidateFacts, validated and capped
src/chronomem/judge.py          relation classification, LLM + rule-based + fallback
src/chronomem/llm.py            dependency-free OpenAI-compatible chat adapter
src/chronomem/writer.py         orchestration: lookup -> judge -> plan -> apply
src/chronomem/schema.sql        Postgres schema: GIST exclusion, GIN tsvector, cosine fn
src/chronomem/schema_pgvector.sql  optional pgvector / HNSW upgrade
scripts/demo.py                 offline pipeline walkthrough, no API key needed
scripts/live.py                 same pipeline against a real model
scripts/ask.py                  end to end: assemble context, ask, score answers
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
