-- chronomem schema. Mirrors the invariants enforced by InMemoryStore, but at
-- the storage layer where neither a reviewer nor a bug can bypass them.
--
-- pgvector is NOT required. Vectors are stored as real[] with a SQL cosine
-- function, which keeps the project runnable on any Postgres >= 14. The
-- optional pgvector/HNSW path lives in schema_pgvector.sql for production.

CREATE EXTENSION IF NOT EXISTS btree_gist;  -- slot equality + range overlap in one EXCLUDE

DO $$ BEGIN
    CREATE TYPE memory_kind AS ENUM ('fact', 'preference', 'decision', 'event');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE memory_status AS ENUM ('active', 'superseded', 'retracted', 'archived');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DROP TABLE IF EXISTS memory CASCADE;

CREATE TABLE memory (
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
    embedding           real[],

    created_at          timestamptz   NOT NULL DEFAULT now(),
    last_confirmed_at   timestamptz   NOT NULL DEFAULT now(),

    tsv                 tsvector GENERATED ALWAYS AS (to_tsvector('simple', value)) STORED,

    -- invariant 2: intervals cannot be inverted
    CONSTRAINT valid_interval CHECK (valid_to IS NULL OR valid_to >= valid_from),

    -- invariant 3: a closed assertion can never be re-opened
    CONSTRAINT closed_is_immutable CHECK (status <> 'superseded' OR valid_to IS NOT NULL),

    -- invariant 1: one slot holds at most one assertion per instant.
    -- tstzrange() treats a NULL upper bound as infinity, so open intervals
    -- compare correctly under &&.
    CONSTRAINT memory_slot_exclusive EXCLUDE USING gist (
        slot WITH =,
        tstzrange(valid_from, valid_to, '[)') WITH &&
    ) WHERE (status IN ('active', 'superseded'))
);

CREATE INDEX memory_slot_valid_from_idx ON memory (slot, valid_from DESC);
CREATE INDEX memory_tsv_idx              ON memory USING gin (tsv);
CREATE INDEX memory_entities_idx         ON memory USING gin (entities);
CREATE INDEX memory_open_idx             ON memory (slot) WHERE valid_to IS NULL;

-- Read path: the currently-valid head of every slot.
CREATE OR REPLACE VIEW current_memory AS
SELECT *
FROM memory
WHERE status <> 'archived'
  AND valid_from <= now()
  AND (valid_to IS NULL OR valid_to > now());

-- Audit path: everything believed at a given instant, including since-superseded
-- facts. A function rather than a view so the exclusion index can be used.
CREATE OR REPLACE FUNCTION memory_as_of(at timestamptz)
RETURNS SETOF memory
LANGUAGE sql STABLE AS $$
    SELECT *
    FROM memory
    WHERE valid_from <= at
      AND (valid_to IS NULL OR valid_to > at);
$$;

-- Cosine distance over real[] so retrieval does not depend on pgvector.
CREATE OR REPLACE FUNCTION cosine_distance(a real[], b real[])
RETURNS double precision
LANGUAGE sql IMMUTABLE STRICT AS $$
    SELECT 1.0 - coalesce(
        sum(x::double precision * y::double precision)
            / nullif(
                sqrt(sum(x::double precision * x::double precision))
                * sqrt(sum(y::double precision * y::double precision)), 0),
        1.0)
    FROM unnest(a, b) AS t(x, y);
$$;
