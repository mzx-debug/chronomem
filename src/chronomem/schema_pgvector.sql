-- Optional production path: pgvector + HNSW. Apply AFTER schema.sql.
-- Requires the `vector` extension to be installed on the server.

CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE memory ADD COLUMN IF NOT EXISTS embedding_v vector(1536);

UPDATE memory SET embedding_v = embedding::vector WHERE embedding IS NOT NULL;

CREATE INDEX IF NOT EXISTS memory_embedding_hnsw_idx
    ON memory USING hnsw (embedding_v vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
