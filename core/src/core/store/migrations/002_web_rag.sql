-- Web-RAG page cache and FTS5 BM25 chunk index.

CREATE TABLE IF NOT EXISTS web_pages (
    url TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    title TEXT NOT NULL,
    published_at TEXT,
    fetched_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    content_text TEXT NOT NULL,
    word_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_web_pages_expires
    ON web_pages (expires_at);

CREATE TABLE IF NOT EXISTS web_chunks (
    id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    domain TEXT NOT NULL,
    title TEXT NOT NULL,
    heading TEXT NOT NULL DEFAULT '',
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    is_snippet INTEGER NOT NULL DEFAULT 0,
    published_at TEXT,
    fetched_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_web_chunks_url
    ON web_chunks (url);

CREATE VIRTUAL TABLE IF NOT EXISTS web_chunks_fts USING fts5(
    chunk_id UNINDEXED,
    url UNINDEXED,
    title,
    heading,
    content,
    tokenize='porter unicode61'
);
