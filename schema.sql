CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE movies (
    id          SERIAL PRIMARY KEY,
    filename    TEXT NOT NULL UNIQUE,
    title       TEXT,
    duration    REAL,
    added_at    TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE clips (
    id                SERIAL PRIMARY KEY,
    movie_id          INTEGER REFERENCES movies(id) ON DELETE CASCADE,
    start_time        REAL NOT NULL,
    end_time          REAL NOT NULL,
    text              TEXT,
    embedding           vector(384),
    context_embedding   vector(384),
    response_embedding  vector(1536),
    confidence          REAL DEFAULT 1.0,
    last_played_at      TIMESTAMPTZ,
    UNIQUE(movie_id, start_time)
);

CREATE INDEX ON clips USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON clips USING hnsw (context_embedding vector_cosine_ops);
CREATE INDEX ON clips USING hnsw (response_embedding vector_cosine_ops);

CREATE TABLE conversations (
    id          SERIAL PRIMARY KEY,
    started_at  TIMESTAMPTZ DEFAULT now(),
    history     JSONB DEFAULT '[]'
);
