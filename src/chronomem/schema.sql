-- chronomem schema. Mirrors the invariants enforced by InMemoryStore, but at
-- the storage layer where a reviewer (and a reviewer's bug) cannot bypass them.

CREATE EXTENSION IF NOT EXISTS vector;      -- embeddings
CREATE EXTENSION IF NOT EXISTS btree_gist;  -- slot equality + range overlap in one EXCLUDE

DO $$ BEGIN
    CREATE TYPE memory_kind AS ENUM ('fact', 'preference', 'decision', 'event');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE memory_status AS ENUM ('active', 'superseded', 'retracted', 'archived');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

CREATE TABLE IF NOT EXISTS memory (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),

    -- slot addressing: same (subject, canonical predicate) => competing truths
    slot                text          NOT NULL,
    subject             text          NOT NULL,
    predicate           text          NOT NULL,
    value               text          NOT NULL,

    kind                memory_kind   NOT NULL DEFAULT 'fact',
    status              memory_status NOT NULL DEFAULT 'active',
    confidence          real          NOT NULL CHECK (confidence BETWEEN 0 AND 1),

    -- half-open validity interval; NULL valid_to == still believed true
    valid_from          timestamptz   NOT NULL,
    valid_to            timestamptz,

    -- provenance and audit
    supersedes          uuid REFERENCES memory(id) ON DELETE SET NULL,
    entities            text[]        NOT NULL DEFAULT '{}',
    source              jsonb         NOT NULL,
    embedding           vector(1536),

    created_at          timestamptz   NOT NULL DEFAULT now(),
    last_confirmed_at   timestamptz   NOT NULL DEFAULT now(),

    -- redundant but cheap: keeps tsvector consistent with value without a trigger
    tsv                 tsvector GENERATED ALWAYS AS (to_tsvector('simple', value)) STORED,

    -- invariant 2: intervals cannot be inverted
    CONSTRAINT valid_interval CHECK (valid_to IS NULL OR valid_to >= valid_from),

    -- invariant 3: a closed assertion can never be re-opened
    CONSTRAINT closed_is_immutable CHECK (
        status <> 'superseded' OR valid_to IS NOT NULL
    )
);

-- invariant 1: one slot holds at most one assertion per instant.
-- tstzrange() treats a NULL upper bound as infinity, so open intervals are
-- compared correctly by &&.
ALTER TABLE memory
    ADD CONSTRAINT memory_slot_exclusive
    EXCLUDE USING gist (
        slot WITH =,
        tstzrange(valid_from, valid_to, '[)') WITH &&
    )
    WHERE (status IN ('active', 'superseded'));

CREATE INDEX IF NOT EXISTS memory_slot_valid_from_idx ON memory (slot, valid_from DESC);
CREATE INDEX IF NOT EXISTS memory_tsv_idx              ON memory USING gin (tsv);
CREATE INDEX IF NOT EXISTS memory_entities_idx         ON memory USING gin (entities);
CREATE INDEX IF NOT EXISTS memory_open_idx             ON memory (slot) WHERE valid_to IS NULL;

-- HNSW keeps approximate search usable while history grows; cosine matches the
-- normalised embeddings chronomem stores.
CREATE INDEX IF NOT EXISTS memory_embedding_idx
    ON memory USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

-- Read path: the currently-valid head of every slot.
CREATE OR REPLACE VIEW current_memory AS
SELECT *
FROM memory
WHERE status = 'active'
  AND valid_from <= now()
  AND (valid_to IS NULL OR valid_to > now());

-- Audit path: everything believed at a given instant, including since-superseded
-- facts. Parameterised as a function so the planner can use the exclusion index.
CREATE OR REPLACE FUNCTION memory_as_of(at timestamptz)
RETURNS SETOF memory
LANGUAGE sql STABLE AS $$
    SELECT *
    FROM memory
    WHERE valid_from <= at
      AND (valid_to IS NULL OR valid_to > at);
$$;
